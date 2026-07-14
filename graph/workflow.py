"""
Builds and compiles the LangGraph StateGraph for the interview pipeline.

Flow:
    parse_resume -> extract_skills -> generate_questions -> mock_interview
    mock_interview -> evaluate_answer
    evaluate_answer --(conditional: route_after_evaluation)--> mock_interview   [next_question]
    evaluate_answer --(conditional: route_after_evaluation)--> weakness_analysis [finish]
    weakness_analysis -> final_report -> END

`mock_interview` calls interrupt() to pause and wait for a real answer, so
the graph is compiled with a checkpointer (MemorySaver). The checkpointer
is what makes Command(resume=...) work across separate FastAPI requests for
the same thread_id (== session_id) -- without it, the graph would have no
memory of where it paused between HTTP calls.
"""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import InterviewState
from graph.nodes import (
    resume_parser_node,
    skill_extraction_node,
    question_generation_node,
    mock_interview_node,
    answer_evaluation_node,
    route_after_evaluation,
    weakness_analysis_node,
    final_report_node,
)


def build_graph():
    builder = StateGraph(InterviewState)

    builder.add_node("parse_resume", resume_parser_node)
    builder.add_node("extract_skills", skill_extraction_node)
    builder.add_node("generate_questions", question_generation_node)
    builder.add_node("mock_interview", mock_interview_node)
    builder.add_node("evaluate_answer", answer_evaluation_node)
    builder.add_node("weakness_analysis", weakness_analysis_node)
    builder.add_node("final_report", final_report_node)

    builder.add_edge(START, "parse_resume")
    builder.add_edge("parse_resume", "extract_skills")
    builder.add_edge("extract_skills", "generate_questions")
    builder.add_edge("generate_questions", "mock_interview")
    builder.add_edge("mock_interview", "evaluate_answer")

    builder.add_conditional_edges(
        "evaluate_answer",
        route_after_evaluation,
        {"next_question": "mock_interview", "finish": "weakness_analysis"},
    )

    builder.add_edge("weakness_analysis", "final_report")
    builder.add_edge("final_report", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# Single compiled graph instance shared by the whole FastAPI app.
interview_graph = build_graph()
