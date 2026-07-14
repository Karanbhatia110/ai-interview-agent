"""Prompt templates used by graph nodes. Kept separate from nodes.py so
prompts can be tuned without touching graph logic."""

SKILL_EXTRACTION_PROMPT = """You are an expert technical recruiter.
Read the resume text below and extract a structured skill profile.

Resume:
{resume_text}

Return:
- technical_skills: technical/programming skills actually evidenced in the resume
- tools_technologies: tools, frameworks, platforms, databases mentioned
- projects: short list of notable projects mentioned (name + one-line description)
- experience_level: one of Entry, Junior, Mid, Senior, based on years and
  seniority of roles described (not guessed from job titles alone)
"""

QUESTION_GENERATION_PROMPT = """You are an interview question designer.

Candidate target role: {role}
Interview difficulty: {difficulty}
Candidate skill profile (JSON): {skills}

Generate exactly 10 interview questions for this candidate, grounded in
their actual skills/projects wherever possible rather than generic
questions. Distribute across these categories, with at least one of each:
Technical, Scenario-based, Project-based, Behavioral.
Every question's difficulty field should be: {difficulty}.
Do not repeat the same underlying topic across questions.
"""

ANSWER_EVALUATION_PROMPT = """You are a senior technical interviewer evaluating one answer.
Be specific and constructive -- avoid generic praise or generic criticism.

Question ({category}): {question}
Candidate's answer: {answer}

Score 1-10 on each of: technical_correctness, communication_clarity,
completeness, confidence. Also give an overall `score` (1-10), 2-4
`strengths`, 2-4 `weaknesses`, and 1-3 concrete `improvement_suggestions`
the candidate could act on.
"""

WEAKNESS_ANALYSIS_PROMPT = """You are analyzing a full interview transcript's
per-question feedback to find patterns across the whole interview.

Per-question feedback (JSON): {feedback}

Identify:
- weak_topics: recurring topics/skills the candidate struggled with
- strong_topics: topics the candidate consistently handled well
- recommended_topics: 3-6 specific, concrete topics to study before a real
  interview, ordered by priority (most important first)
"""
