# AI Interview Preparation Agent

Multi-node LangGraph pipeline: upload a resume → extract skills → generate
10 role/difficulty-tuned questions → conduct a mock interview → evaluate
each answer → analyze weaknesses → produce a final readiness report.
FastAPI serves the graph over HTTP; Streamlit is the frontend; SQLite
stores completed session history; reports can be downloaded as PDF.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

cp .env.example .env
# then edit .env and paste your Google AI Studio API key
```

## Run

Two processes, in two terminals:

```bash
# Terminal 1 -- backend
uvicorn app:app --reload

# Terminal 2 -- frontend
streamlit run frontend/streamlit_app.py
```

Streamlit opens at `http://localhost:8501`, backend at `http://localhost:8000`
(interactive API docs at `http://localhost:8000/docs`).

## Folder structure

```
ai-interview-agent/
├── app.py                  # FastAPI entrypoint
├── graph/
│   ├── state.py            # InterviewState TypedDict + Pydantic schemas
│   ├── nodes.py             # All 8 node functions
│   └── workflow.py          # StateGraph wiring + conditional edges
├── api/
│   └── routes.py            # /upload_resume /start_interview /submit_answer
│                             # /next_question /final_report /sessions
├── frontend/
│   └── streamlit_app.py     # UI: upload -> setup -> interview -> report
├── utils/
│   ├── llm.py                # Gemini client (init_chat_model factory)
│   ├── prompts.py             # Prompt templates per node
│   ├── pdf_parser.py          # Resume PDF -> text
│   └── report_pdf.py          # Final report -> downloadable PDF
├── db/
│   └── database.py            # SQLite: session history
├── .env.example
└── requirements.txt
```

## How the LangGraph pieces fit together

**State** (`graph/state.py`): `InterviewState` is a `TypedDict` — the single
object passed between every node. It has to stay plain-data (dicts, lists,
strings) because the checkpointer serializes it between requests; that's
why resume PDF *bytes* are never put in state, only the extracted text.

**Nodes** (`graph/nodes.py`): each node is a plain function
`(state) -> dict`. LangGraph merges the returned dict into state rather than
replacing it, so a node only needs to return the fields it actually changed.

**Edges** (`graph/workflow.py`): `add_edge` wires a fixed A→B step.
`add_conditional_edges` is used once, after `evaluate_answer`: the
`route_after_evaluation` function inspects `current_question_index` vs.
`len(questions)` and returns either `"next_question"` (loop back to
`mock_interview`) or `"finish"` (move on to `weakness_analysis`). This is
what makes the 10-question loop possible without hardcoding 10 node calls.

**Pausing for a real answer** (`interrupt()` / `Command(resume=...)`):
`mock_interview_node` calls `interrupt(question_payload)`, which halts graph
execution entirely — the process returns control to `/start_interview` or
`/submit_answer` with the question payload, and *nothing after that line in
the node has run yet*. The graph is compiled with `MemorySaver()` as a
checkpointer specifically so it can remember exactly where it paused. When
`/submit_answer` later calls `interview_graph.invoke(Command(resume=answer), config)`
using the same `thread_id` (== `session_id`), execution resumes inside
`mock_interview_node` right after the `interrupt()` call, with `answer` as
its return value — then flows on to `evaluate_answer` per the edges above.

This is why every route passes `{"configurable": {"thread_id": session_id}}`
as `config`: it tells the checkpointer which paused conversation to resume.

## Notes

- **Voice input**: the project spec for this build used a text answer box,
  not voice — so that's what's wired up. To add voice, capture audio in
  Streamlit with `st.audio_input(...)`, transcribe it (Gemini accepts audio
  natively as multimodal input, or run a local STT model), and set the
  `answer_text` variable in `frontend/streamlit_app.py` from the transcript
  instead of the `st.text_area`. No graph or API changes needed — the graph
  only ever sees `answer` as a string.
- **MemorySaver is in-process**: session state is lost if the FastAPI
  process restarts mid-interview. For persistence across restarts, swap
  `MemorySaver()` in `graph/workflow.py` for `SqliteSaver` from
  `langgraph-checkpoint-sqlite`.
- **Retry question**: not yet wired into the UI, but the API supports it —
  call `/next_question` to re-fetch the current pending question without
  advancing the index.
