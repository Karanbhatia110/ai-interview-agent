"""
Node functions for the interview pipeline graph.

Each node takes the full InterviewState and returns a dict of only the
fields it updates -- LangGraph merges that into state. Nodes have no
FastAPI/Streamlit imports, which keeps them testable standalone (e.g. in a
plain script or notebook) before wiring up the API layer.
"""
import json
from langgraph.types import interrupt

from graph.state import (
    SkillProfile, QuestionSet, AnswerEvaluation, WeaknessAnalysis, FinalReportModel,
)
from utils.llm import get_llm
from utils.prompts import (
    SKILL_EXTRACTION_PROMPT,
    QUESTION_GENERATION_PROMPT,
    ANSWER_EVALUATION_PROMPT,
    WEAKNESS_ANALYSIS_PROMPT,
)


def resume_parser_node(state):
    """Node 1: Clean/normalize resume text already extracted from the PDF
    by utils/pdf_parser.py before the graph was invoked."""
    text = state.get("resume_text", "")
    cleaned = " ".join(text.split())
    if not cleaned:
        return {"error": "Resume text is empty -- upload failed or PDF had no extractable text."}
    return {"resume_text": cleaned}


def skill_extraction_node(state):
    """Node 2: Extract technical skills, tools, projects, experience level."""
    if state.get("error"):
        return {}
    llm = get_llm(temperature=0.2).with_structured_output(SkillProfile)
    result: SkillProfile = llm.invoke(
        SKILL_EXTRACTION_PROMPT.format(resume_text=state["resume_text"])
    )
    return {"skills": result.model_dump()}


def question_generation_node(state):
    """Node 3: Generate 10 questions across Technical / Scenario-based /
    Project-based / Behavioral categories, tuned to role + difficulty."""
    if state.get("error"):
        return {}
    llm = get_llm(temperature=0.6).with_structured_output(QuestionSet)
    result: QuestionSet = llm.invoke(
        QUESTION_GENERATION_PROMPT.format(
            role=state["role"],
            difficulty=state["difficulty"],
            skills=json.dumps(state["skills"]),
        )
    )
    return {
        "questions": [q.model_dump() for q in result.questions],
        "current_question_index": 0,
    }


def mock_interview_node(state):
    """Node 4: Present the current question and PAUSE the graph until an
    answer arrives via Command(resume=answer) from /submit_answer.

    Note: everything after `interrupt(...)` only runs once the graph is
    resumed -- while paused, `state["current_question"]` is NOT yet updated,
    so callers reconstruct the pending question from
    questions[current_question_index] instead (see api/routes.py).
    """
    idx = state["current_question_index"]
    current_question = state["questions"][idx]
    answer = interrupt({
        "type": "awaiting_answer",
        "question_number": idx + 1,
        "total_questions": len(state["questions"]),
        "question": current_question,
    })
    return {"current_question": current_question, "user_answer": answer}


def answer_evaluation_node(state):
    """Node 5: Score the most recent answer; append to scores/feedback and
    advance the question index."""
    llm = get_llm(temperature=0.2).with_structured_output(AnswerEvaluation)
    result: AnswerEvaluation = llm.invoke(
        ANSWER_EVALUATION_PROMPT.format(
            question=state["current_question"]["question"],
            category=state["current_question"]["category"],
            answer=state["user_answer"],
        )
    )
    eval_dict = result.model_dump()
    scores = state.get("scores", []) + [eval_dict]
    feedback = state.get("feedback", []) + [{
        "question": state["current_question"]["question"],
        "strengths": eval_dict["strengths"],
        "weaknesses": eval_dict["weaknesses"],
        "improvement_suggestions": eval_dict["improvement_suggestions"],
    }]
    return {
        "scores": scores,
        "feedback": feedback,
        "current_question_index": state["current_question_index"] + 1,
    }


def route_after_evaluation(state):
    """Node 6 (conditional edge): loop back for the next question, or
    move on to weakness analysis once all questions are answered."""
    if state["current_question_index"] < len(state["questions"]):
        return "next_question"
    return "finish"


def weakness_analysis_node(state):
    """Node 7: Look across all per-question feedback to find recurring
    weak/strong topics and recommend study areas."""
    llm = get_llm(temperature=0.3).with_structured_output(WeaknessAnalysis)
    result: WeaknessAnalysis = llm.invoke(
        WEAKNESS_ANALYSIS_PROMPT.format(feedback=json.dumps(state["feedback"]))
    )
    return {"weak_topics": result.model_dump()}


def final_report_node(state):
    """Node 8: Aggregate everything into the final interview readiness report."""
    scores = state["scores"]
    avg_score = round(sum(s["score"] for s in scores) / len(scores), 2) if scores else 0.0
    readiness = round((avg_score / 10) * 100)

    report = FinalReportModel(
        role=state["role"],
        skills_detected=state["skills"]["technical_skills"],
        questions_asked=len(state["questions"]),
        average_score=avg_score,
        strong_areas=state["weak_topics"]["strong_topics"],
        weak_areas=state["weak_topics"]["weak_topics"],
        learning_recommendations=state["weak_topics"]["recommended_topics"],
        interview_readiness_score=readiness,
    )
    return {"final_report": report.model_dump()}
