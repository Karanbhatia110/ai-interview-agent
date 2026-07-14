"""
Graph state and structured-output schemas for the AI Interview Preparation Agent.

InterviewState is what flows through every LangGraph node (must stay
checkpointer-serializable, so plain dict-like fields only -- no PDF bytes,
no live objects). The Pydantic models below are used with
`.with_structured_output(...)` when calling Gemini, so each node gets back
a validated object instead of free-form text.
"""
from typing import TypedDict, List, Dict, Optional, Literal, Any
from pydantic import BaseModel, Field

Difficulty = Literal["Easy", "Medium", "Hard"]
Category = Literal["Technical", "Scenario-based", "Project-based", "Behavioral"]


# ---------- Structured LLM outputs ----------

class SkillProfile(BaseModel):
    technical_skills: List[str] = Field(description="Programming languages, frameworks, concepts")
    tools_technologies: List[str] = Field(description="Tools, platforms, cloud services, databases")
    projects: List[str] = Field(description="Short names/descriptions of notable projects")
    experience_level: Literal["Entry", "Junior", "Mid", "Senior"]


class QuestionItem(BaseModel):
    question: str
    category: Category
    difficulty: Difficulty


class QuestionSet(BaseModel):
    """Wrapper so Gemini's structured output returns a single object
    (a bare List[QuestionItem] is not a valid top-level schema)."""
    questions: List[QuestionItem]


class AnswerEvaluation(BaseModel):
    score: int = Field(ge=1, le=10, description="Overall score for this answer")
    technical_correctness: int = Field(ge=1, le=10)
    communication_clarity: int = Field(ge=1, le=10)
    completeness: int = Field(ge=1, le=10)
    confidence: int = Field(ge=1, le=10)
    strengths: List[str]
    weaknesses: List[str]
    improvement_suggestions: List[str]


class WeaknessAnalysis(BaseModel):
    weak_topics: List[str]
    strong_topics: List[str]
    recommended_topics: List[str] = Field(description="Ordered by priority, most important first")


class FinalReportModel(BaseModel):
    role: str
    skills_detected: List[str]
    questions_asked: int
    average_score: float
    strong_areas: List[str]
    weak_areas: List[str]
    learning_recommendations: List[str]
    interview_readiness_score: int = Field(ge=0, le=100)


# ---------- Graph state ----------

class InterviewState(TypedDict):
    session_id: str
    resume_text: str
    role: str
    difficulty: Difficulty

    skills: Optional[Dict[str, Any]]

    questions: List[Dict[str, Any]]
    current_question_index: int
    current_question: Optional[Dict[str, Any]]
    user_answer: Optional[str]

    scores: List[Dict[str, Any]]
    feedback: List[Dict[str, Any]]

    weak_topics: Optional[Dict[str, Any]]
    final_report: Optional[Dict[str, Any]]

    error: Optional[str]
