"""
Streamlit frontend for the AI Interview Preparation Agent.

Run the backend first: uvicorn app:app --reload
Then:                   streamlit run frontend/streamlit_app.py

This file only talks HTTP to the FastAPI backend -- it holds no interview
logic itself, just session_state for which screen to show.
"""
import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="AI Interview Prep Agent", page_icon="🎤", layout="centered")

defaults = {
    "session_id": None,
    "stage": "upload",       # upload -> setup -> interview -> report
    "current_payload": None,
    "final_report": None,
}
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

st.title("🎤 AI Interview Preparation Agent")

# ---------- Stage: upload ----------
if st.session_state.stage == "upload":
    st.subheader("1. Upload your resume")
    uploaded = st.file_uploader("Resume (PDF)", type=["pdf"])
    if uploaded and st.button("Upload", type="primary"):
        resp = requests.post(
            f"{API_BASE}/upload_resume",
            files={"file": (uploaded.name, uploaded.getvalue(), "application/pdf")},
        )
        if resp.ok:
            st.session_state.session_id = resp.json()["session_id"]
            st.session_state.stage = "setup"
            st.rerun()
        else:
            try:
                st.error(resp.json().get("detail", "Upload failed."))
            except Exception:
                st.error(f"Upload failed (HTTP {resp.status_code}): {resp.text[:300]}")

# ---------- Stage: setup ----------
elif st.session_state.stage == "setup":
    st.subheader("2. Configure your interview")
    role = st.text_input("Target role", placeholder="e.g. Backend Engineer")
    difficulty = st.selectbox("Difficulty", ["Easy", "Medium", "Hard"])
    if st.button("Start Interview", type="primary", disabled=not role):
        with st.spinner("Reading your resume and generating questions..."):
            resp = requests.post(
                f"{API_BASE}/start_interview",
                data={"session_id": st.session_state.session_id, "role": role, "difficulty": difficulty},
            )
        if resp.ok:
            st.session_state.current_payload = resp.json()
            st.session_state.stage = "interview"
            st.rerun()
        else:
            try:
                st.error(resp.json().get("detail", "Could not start interview."))
            except Exception:
                st.error(f"Could not start interview (HTTP {resp.status_code}): {resp.text[:500]}")

# ---------- Stage: interview ----------
elif st.session_state.stage == "interview":
    payload = st.session_state.current_payload
    q_num, total = payload["question_number"], payload["total_questions"]
    question = payload["question"]

    st.progress(q_num / total)
    st.subheader(f"Question {q_num} of {total}")
    st.caption(f"{question['category']} · {question['difficulty']}")
    st.write(question["question"])

    # ---- Play question aloud via TTS ----
    tts_key = f"tts_audio_{q_num}"
    if tts_key not in st.session_state:
        try:
            tts_resp = requests.get(
                f"{API_BASE}/tts_question",
                params={"session_id": st.session_state.session_id},
            )
            if tts_resp.ok:
                st.session_state[tts_key] = tts_resp.content
            else:
                st.session_state[tts_key] = None
        except requests.exceptions.ConnectionError:
            st.session_state[tts_key] = None

    if st.session_state.get(tts_key):
        st.audio(st.session_state[tts_key], format="audio/mpeg")

    # NOTE: voice input is wired via /transcribe_answer which uses
    # Hugging Face Whisper. Record audio with st.audio_input(), send it
    # to the backend for transcription, and populate the text area.
    st.markdown("🎙️ Speak your answer, or type it below")
    audio = st.audio_input("Record answer", key=f"audio_{q_num}")

    transcript_key = f"transcript_{q_num}"
    if audio is not None and transcript_key not in st.session_state:
        with st.spinner("Transcribing..."):
            resp = requests.post(
                f"{API_BASE}/transcribe_answer",
                files={"file": ("answer.wav", audio.getvalue(), "audio/wav")},
            )
        if resp.ok:
            st.session_state[transcript_key] = resp.json()["text"]
        else:
            try:
                st.error(resp.json().get("detail", "Transcription failed."))
            except Exception:
                st.error(f"Transcription failed (HTTP {resp.status_code}): {resp.text[:300]}")
            st.session_state[transcript_key] = ""

    answer_text = st.text_area(
        "Your answer (edit if needed)",
        value=st.session_state.get(transcript_key, ""),
        height=150,
        key=f"answer_{q_num}",
    )

    if st.button("Submit Answer", type="primary", disabled=not answer_text.strip()):
        with st.spinner("Evaluating your answer..."):
            resp = requests.post(
                f"{API_BASE}/submit_answer",
                data={"session_id": st.session_state.session_id, "answer": answer_text.strip()},
            )
        if resp.ok:
            data = resp.json()
            if data["status"] == "complete":
                st.session_state.final_report = data["final_report"]
                st.session_state.stage = "report"
            else:
                st.session_state.current_payload = data
            st.rerun()
        else:
            try:
                st.error(resp.json().get("detail", "Could not submit answer."))
            except Exception:
                st.error(f"Could not submit answer (HTTP {resp.status_code}): {resp.text[:300]}")

# ---------- Stage: report ----------
elif st.session_state.stage == "report":
    report = st.session_state.final_report
    st.subheader("📊 Interview Readiness Report")

    col1, col2, col3 = st.columns(3)
    col1.metric("Average Score", f"{report['average_score']}/10")
    col2.metric("Readiness", f"{report['interview_readiness_score']}/100")
    col3.metric("Questions", report["questions_asked"])

    st.markdown("**Strong Areas**")
    st.write(", ".join(report["strong_areas"]) or "—")
    st.markdown("**Weak Areas**")
    st.write(", ".join(report["weak_areas"]) or "—")
    st.markdown("**Recommended Topics**")
    for topic in report["learning_recommendations"]:
        st.write(f"- {topic}")

    pdf_resp = requests.get(f"{API_BASE}/final_report/pdf", params={"session_id": st.session_state.session_id})
    if pdf_resp.ok:
        st.download_button("Download PDF Report", pdf_resp.content, file_name="interview_report.pdf")

    if st.button("Start New Interview"):
        for key in defaults:
            st.session_state[key] = defaults[key]
        st.rerun()

# ---------- Sidebar: session history ----------
with st.sidebar:
    st.subheader("Past Interviews")
    try:
        history = requests.get(f"{API_BASE}/sessions").json()
        for h in history:
            st.caption(
                f"{h['role']} ({h['difficulty']}) — "
                f"{h['readiness_score']}/100 — {h['created_at'][:10]}"
            )
    except requests.exceptions.ConnectionError:
        st.caption("Backend not running.")
