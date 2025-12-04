import os
import json
from datetime import datetime
from dotenv import load_dotenv
import streamlit as st
from openai import OpenAI
from streamlit_mic_recorder import mic_recorder
from typing import Optional
import io

# ========== CONFIG ==========

# Make sure your API key is set in the environment:
# export OPENAI_API_KEY="sk-..."
load_dotenv()
client = OpenAI()

MODEL_CHAT = "gpt-4o-mini"
MODEL_SUMMARY = "gpt-4o-mini"
MODEL_TRANSCRIBE = "whisper-1"

PREDEFINED_QUESTIONS = [
    {"key": "name", "question": "Your name?"},
    {"key": "resident_id", "question": "Resident number or ID?"},
    {"key": "care_assistant", "question": "Your care assistant’s name?"},
    {"key": "main_needs", "question": "Your main caring needs?"},
    {"key": "gender_age", "question": "Your gender and age?"},
    {"key": "medical_conditions", "question": "Any pre-medical conditions?"},
    {"key": "other_info", "question": "Any other personal information that is important to know?"},
]


# ========== STATE & HELPERS ==========

def init_state():
    if "resident_profile" not in st.session_state:
        st.session_state.resident_profile = {}
    if "current_question_index" not in st.session_state:
        st.session_state.current_question_index = 0
    if "onboarding_complete" not in st.session_state:
        st.session_state.onboarding_complete = False
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "activities" not in st.session_state:
        st.session_state.activities = []
    if "awaiting_final_note" not in st.session_state:
        st.session_state.awaiting_final_note = False
    if "final_note" not in st.session_state:
        st.session_state.final_note = ""
    if "daily_feedback" not in st.session_state:
        st.session_state.daily_feedback = None
    if "pending_voice_text" not in st.session_state:
        st.session_state.pending_voice_text = None
    if "last_audio_bytes" not in st.session_state:
        st.session_state.last_audio_bytes = None   # to avoid re-processing same recording


def call_llm_for_chat(profile, history, user_message):
    system_prompt = f"""
You are a friendly, trauma-informed CareHome AI companion.
You are talking to a care home resident.

Here is what you know about them:
{json.dumps(profile, ensure_ascii=False, indent=2)}

Your job:
- Ask simple, empathetic questions.
- Encourage them to describe what they did today and how they felt.
- Ask gently about interactions with care assistants and activities.
- Do NOT summarise the day or give risk scores. Just be conversational.
- Keep answers short and easy to understand.
"""

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    resp = client.chat.completions.create(
        model=MODEL_CHAT,
        messages=messages,
    )
    return resp.choices[0].message.content


def call_llm_for_daily_feedback(profile, activities, final_note):
    system_prompt = """
You are an assistant that analyses daily feedback from a care home resident.

You MUST output a STRICT JSON object ONLY, no extra text.

The JSON MUST have this exact structure:

{
  "sentiment": "Positive | Neutral | Negative | Mixed",
  "tones": ["anxious", "calm", "frustrated", "lonely"],
  "intent": "Complaint | Appreciation | Request | General Feedback | Mixed",
  "category": "Staff | Facilities | Health | Activities | Food | Environment | Other",
  "risk_level_label": "Low | Medium | High | Critical",
  "risk_score": 0,
  "recommended_actions": [
     "First action in sentence form.",
     "Second action ..."
  ],
  "short_summary": "2-3 sentence human readable summary of how the day went."
}

Rules:
- risk_score: integer between 0 and 100 (0 = no risk, 100 = very high risk).
- recommended_actions: concrete actions staff can take.
"""

    payload = {
        "profile": profile,
        "activities": activities,
        "final_note_from_resident": final_note,
    }

    resp = client.chat.completions.create(
        model=MODEL_SUMMARY,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": "Here is the resident profile and today's conversation:\n"
                           + json.dumps(payload, ensure_ascii=False, indent=2)
            },
        ],
        temperature=0.2,
    )

    raw = resp.choices[0].message.content

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start != -1 and end != -1:
            try:
                data = json.loads(raw[start:end + 1])
            except Exception:
                data = None
        else:
            data = None

    return data


def handle_onboarding_answer(user_message):
    idx = st.session_state.current_question_index
    question_def = PREDEFINED_QUESTIONS[idx]
    key = question_def["key"]

    st.session_state.resident_profile[key] = user_message
    st.session_state.chat_history.append({"role": "user", "content": user_message})

    st.session_state.current_question_index += 1
    if st.session_state.current_question_index < len(PREDEFINED_QUESTIONS):
        next_q = PREDEFINED_QUESTIONS[st.session_state.current_question_index]["question"]
        st.session_state.chat_history.append({"role": "assistant", "content": next_q})
    else:
        st.session_state.onboarding_complete = True
        thanks = (
            "Thank you for sharing your details with me. "
            "Now you can tell me about your day — what you did, how you felt, "
            "and your interactions with your care assistants."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": thanks})


def handle_normal_message(user_message):
    st.session_state.chat_history.append({"role": "user", "content": user_message})
    st.session_state.activities.append(user_message)

    reply = call_llm_for_chat(
        profile=st.session_state.resident_profile,
        history=st.session_state.chat_history[:-1],
        user_message=user_message,
    )
    st.session_state.chat_history.append({"role": "assistant", "content": reply})


def handle_final_note_and_generate_feedback(user_message):
    st.session_state.chat_history.append({"role": "user", "content": user_message})
    st.session_state.final_note = user_message
    st.session_state.activities.append(user_message)

    feedback = call_llm_for_daily_feedback(
        profile=st.session_state.resident_profile,
        activities=st.session_state.activities,
        final_note=st.session_state.final_note,
    )

    st.session_state.daily_feedback = feedback
    st.session_state.awaiting_final_note = False

    if feedback and "short_summary" in feedback:
        msg = (
            "Thank you. I have generated today’s overall feedback.\n\n"
            f"{feedback['short_summary']}"
        )
        st.session_state.chat_history.append({"role": "assistant", "content": msg})
    else:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": "I am sorry, I could not generate a structured summary right now."
        })


def transcribe_audio_bytes(audio_bytes: bytes) -> Optional[str]:
    """Send raw audio bytes to Whisper and return transcript text."""
    file_like = io.BytesIO(audio_bytes)
    file_like.name = "recording.wav"
    result = client.audio.transcriptions.create(
        model=MODEL_TRANSCRIBE,
        file=file_like,
        response_format="json",
    )
    text = result.text.strip() if result and hasattr(result, "text") else None
    return text or None


# ========== MAIN UI ==========

def main():
    st.set_page_config(
        page_title="CareHome AI Daily Companion",
        page_icon="🧓",
        layout="centered",
    )
    init_state()

    st.title("CareHome AI Daily Companion 🧓🤖")
    st.caption("Onboarding questions + daily activities + instant mic + end-of-day feedback")

    # First-time question
    if (not st.session_state.onboarding_complete) and len(st.session_state.chat_history) == 0:
        first_q = PREDEFINED_QUESTIONS[0]["question"]
        st.session_state.chat_history.append({"role": "assistant", "content": first_q})

    if st.session_state.resident_profile.get("name"):
        st.write(f"👤 Resident: **{st.session_state.resident_profile['name']}**")

    # Chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    st.markdown("---")

    # End-of-day button
    cols = st.columns([2, 1])
    with cols[1]:
        if st.button("Generate today's feedback 📝"):
            if not st.session_state.onboarding_complete:
                st.warning("Please complete the initial questions before generating feedback.")
            elif st.session_state.daily_feedback is not None:
                st.info("Today's feedback has already been generated.")
            else:
                final_q = (
                    "Before I generate today’s overall feedback, "
                    "is there anything else you want to share with me?"
                )
                st.session_state.awaiting_final_note = True
                st.session_state.chat_history.append({"role": "assistant", "content": final_q})
                st.rerun()

    st.markdown("#### 💬 Input (text or mic)")

    mic_col, text_col = st.columns([1, 2])

    # --- Mic recorder (instant processing) ---
    with mic_col:
        st.write("🎙️ Hold to speak, release to send:")
        audio_dict = mic_recorder(
            start_prompt="Start recording",
            stop_prompt="Stop & send",
            key="mic_rec",
            format="wav"
        )

        # When recording stops, audio_dict contains bytes.
        # We compare with last_audio_bytes to avoid re-processing the same clip on reruns.
        if audio_dict and audio_dict.get("bytes"):
            audio_bytes = audio_dict["bytes"]
            if st.session_state.last_audio_bytes != audio_bytes:
                st.session_state.last_audio_bytes = audio_bytes
                with st.spinner("Transcribing your voice..."):
                    transcript = transcribe_audio_bytes(audio_bytes)
                if transcript:
                    st.session_state.pending_voice_text = transcript
                else:
                    st.warning("Sorry, I could not understand the recording.")

    # --- Text chat input ---
    with text_col:
        user_msg_typed = st.chat_input("You can also type here...")

    # Decide which message to use (voice has priority)
    user_message = None
    if st.session_state.pending_voice_text:
        user_message = st.session_state.pending_voice_text
        st.session_state.pending_voice_text = None
    elif user_msg_typed:
        user_message = user_msg_typed

    if user_message:
        if not st.session_state.onboarding_complete:
            handle_onboarding_answer(user_message)
        elif st.session_state.awaiting_final_note:
            handle_final_note_and_generate_feedback(user_message)
        else:
            handle_normal_message(user_message)

        st.rerun()

    # Daily feedback panel
    if st.session_state.daily_feedback:
        fb = st.session_state.daily_feedback

        st.markdown("---")
        st.subheader("📋 Today's Overall Feedback")

        sentiment = fb.get("sentiment", "Unknown")
        tones = ", ".join(fb.get("tones", [])) if isinstance(fb.get("tones"), list) else fb.get("tones", "")
        intent = fb.get("intent", "Unknown")
        category = fb.get("category", "Unknown")
        risk_label = fb.get("risk_level_label", "Unknown")
        risk_score = fb.get("risk_score", "N/A")

        st.markdown(f"**🧠 Sentiment**\n\n{sentiment}")
        st.markdown(f"**🎭 Tones**\n\n{tones}")
        st.markdown(f"**🎯 Intent**\n\n{intent}")
        st.markdown(f"**🗂 Category**\n\n{category}")
        st.markdown(f"**🚨 Risk Level**\n\n{risk_label} — score {risk_score}")

        st.markdown("**💡 Recommended Actions**")
        recs = fb.get("recommended_actions", [])
        if isinstance(recs, list) and recs:
            for r in recs:
                st.markdown(f"* {r}")
        else:
            st.write("No specific actions generated.")

        if fb.get("short_summary"):
            st.markdown("**📝 Summary**")
            st.write(fb["short_summary"])


if __name__ == "__main__":
    main()