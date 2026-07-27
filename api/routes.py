"""
FastAPI routes for the AI Interview Preparation Agent.

Each interview "session" maps 1:1 to a LangGraph thread_id. The graph's
MemorySaver checkpointer keeps the paused state between requests, so
/submit_answer can resume exactly where /start_interview (or the previous
/submit_answer) left off.
"""
import uuid
from io import BytesIO
from typing import Dict
from utils.voice import transcribe_audio, text_to_speech
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command

from graph.workflow import interview_graph
from utils.pdf_parser import extract_resume_text
from utils.report_pdf import build_report_pdf
from db.database import init_db, save_session, list_sessions, get_session_report

router = APIRouter()
init_db()

# session_id -> extracted resume text, held only between /upload_resume and
# /start_interview. After that, the graph's checkpointer owns all state for
# that thread_id, so nothing else needs to live in this dict.
_pending_resumes: Dict[str, str] = {}


def _thread_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def _extract_interrupt(result: dict):
    """When a graph run pauses on interrupt(), invoke()'s return dict
    contains a "__interrupt__" key with a list of Interrupt objects."""
    interrupts = result.get("__interrupt__")
    if interrupts:
        return interrupts[0].value
    return None


@router.post("/upload_resume")
async def upload_resume(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Please upload a PDF resume.")
    file_bytes = await file.read()
    try:
        resume_text = extract_resume_text(file_bytes)
    except ValueError as e:
        raise HTTPException(400, str(e))

    session_id = str(uuid.uuid4())
    _pending_resumes[session_id] = resume_text
    return {"session_id": session_id, "preview": resume_text[:400]}


@router.post("/start_interview")
async def start_interview(
    session_id: str = Form(...),
    role: str = Form(...),
    difficulty: str = Form(...),
):
    if session_id not in _pending_resumes:
        raise HTTPException(404, "Session not found -- upload a resume first.")
    if difficulty not in ("Easy", "Medium", "Hard"):
        raise HTTPException(400, "difficulty must be Easy, Medium, or Hard.")

    initial_state = {
        "session_id": session_id,
        "resume_text": _pending_resumes.pop(session_id),
        "role": role,
        "difficulty": difficulty,
        "skills": None,
        "questions": [],
        "current_question_index": 0,
        "current_question": None,
        "user_answer": None,
        "scores": [],
        "feedback": [],
        "weak_topics": None,
        "final_report": None,
        "error": None,
    }

    result = interview_graph.invoke(initial_state, _thread_config(session_id))

    if result.get("error"):
        raise HTTPException(400, result["error"])

    payload = _extract_interrupt(result)
    if payload is None:
        raise HTTPException(500, "Failed to start interview -- check server logs and API key.")
    return payload

@router.post("/transcribe_answer")
async def transcribe_answer(file: UploadFile = File(...)):
    audio_bytes = await file.read()
    try:
        text = transcribe_audio(audio_bytes)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"text": text}


@router.post("/submit_answer")
async def submit_answer(session_id: str = Form(...), answer: str = Form(...)):
    config = _thread_config(session_id)
    snapshot = interview_graph.get_state(config)
    if not snapshot.values:
        raise HTTPException(404, "Session not found. Start an interview first.")

    result = interview_graph.invoke(Command(resume=answer), config)

    payload = _extract_interrupt(result)
    if payload is not None:
        return {"status": "in_progress", **payload}

    report = result["final_report"]
    save_session(session_id, result["role"], result["difficulty"], report)
    return {"status": "complete", "final_report": report}


@router.get("/next_question")
async def next_question(session_id: str):
    """Re-fetches the currently pending question without advancing the
    graph -- useful for refreshing the frontend without re-invoking."""
    state = interview_graph.get_state(_thread_config(session_id)).values
    if not state or not state.get("questions"):
        raise HTTPException(404, "No active interview for this session.")

    idx = state["current_question_index"]
    if idx >= len(state["questions"]):
        raise HTTPException(404, "This interview has already finished.")

    return {
        "question_number": idx + 1,
        "total_questions": len(state["questions"]),
        "question": state["questions"][idx],
    }


@router.get("/final_report")
async def final_report(session_id: str):
    state = interview_graph.get_state(_thread_config(session_id)).values
    if not state or not state.get("final_report"):
        raise HTTPException(404, "Report not ready yet.")
    return state["final_report"]


@router.get("/final_report/pdf")
async def final_report_pdf(session_id: str):
    report = get_session_report(session_id)
    if report is None:
        state = interview_graph.get_state(_thread_config(session_id)).values
        report = state.get("final_report") if state else None
    if report is None:
        raise HTTPException(404, "Report not ready yet.")

    path = f"/tmp/report_{session_id}.pdf"
    build_report_pdf(report, path)
    return FileResponse(path, filename="interview_report.pdf", media_type="application/pdf")


@router.get("/tts_question")
async def tts_question(session_id: str):
    """Convert the current pending question to speech (MP3) and return it."""
    state = interview_graph.get_state(_thread_config(session_id)).values
    if not state or not state.get("questions"):
        raise HTTPException(404, "No active interview for this session.")

    idx = state["current_question_index"]
    if idx >= len(state["questions"]):
        raise HTTPException(404, "This interview has already finished.")

    question_text = state["questions"][idx]["question"]
    try:
        audio_bytes = text_to_speech(question_text)
    except ValueError as e:
        raise HTTPException(400, str(e))

    return StreamingResponse(
        BytesIO(audio_bytes),
        media_type="audio/mpeg",
        headers={"Content-Disposition": "inline; filename=question.mp3"},
    )


@router.get("/sessions")
async def sessions():
    """Session history, backed by SQLite (not the graph checkpointer)."""
    return list_sessions()
