"""
The RAG "brain" of the agent:
  1. Pulls historic facts from ChromaDB (local knowledge).
  2. Pulls fresh snippets from DuckDuckGo (live knowledge).
  3. Merges both into a grounding context.
  4. Prompts the LLM to write a quiz, using JSON mode so parsing is reliable.

Returns structured Python objects (dataclasses), not raw text, so the UI
layer never has to worry about regex-parsing model output.
"""

import json
from dataclasses import dataclass, field
from typing import List

try:
    from groq import Groq
except ImportError as exc:
    Groq = None
    GROQ_IMPORT_ERROR = exc
else:
    GROQ_IMPORT_ERROR = None

from src.config import GROQ_API_KEY, GROQ_MODEL, DEFAULT_NUM_QUESTIONS
from src.database import query_historic_facts
from src.search import get_live_news_context


@dataclass
class QuizQuestion:
    question: str
    options: dict  # {"A": "...", "B": "...", "C": "...", "D": "..."}
    correct_answer: str  # e.g. "B"
    explanation: str


@dataclass
class QuizResult:
    sport: str
    difficulty: str
    questions: List[QuizQuestion] = field(default_factory=list)
    context_used: str = ""


class QuizGenerationError(Exception):
    """Raised when the RAG pipeline or LLM call fails in a way the UI should surface."""


def _format_llm_error(error: Exception) -> str:
    """Translate common OpenAI failures into a user-friendly explanation."""
    message = str(error).lower()
    if "insufficient_quota" in message or "quota" in message or "billing" in message:
        return (
            "OpenAI quota is exhausted or billing is not enabled for this API key. "
            "Please add credits/billing to your OpenAI account or use a different key."
        )
    return f"LLM API call failed: {error}"


def _gather_context(sport: str) -> str:
    """Steps 1 & 2: retrieve local + live context and merge them."""
    db_query = f"{sport} history cup championships rules records famous players"
    db_matches = query_historic_facts(sport=sport, query_text=db_query, n_results=3)
    db_context = "\n".join(f"- {fact}" for fact in db_matches) if db_matches else \
        "No offline historic data recorded for this sport."

    web_context = get_live_news_context(sport)

    return (
        f"=== HISTORICAL FACTS (ChromaDB) ===\n{db_context}\n\n"
        f"=== LIVE INTERNET NEWS (Web Search) ===\n{web_context}"
    )


def _build_messages(sport: str, difficulty: str, context: str, num_questions: int, avoid: List[str]):
    avoid_clause = ""
    if avoid:
        avoid_list = "\n".join(f"- {q}" for q in avoid)
        avoid_clause = (
            "\n\nDo NOT repeat or closely rephrase any of these previously used questions:\n"
            f"{avoid_list}"
        )

    system_instruction = (
        "You are an expert sports quiz creator. Write multiple-choice quizzes relying "
        "strictly on the provided CONTEXT below. Never invent facts, statistics, dates, "
        "or names that are not supported by the CONTEXT (avoid hallucination). If the "
        "CONTEXT is sparse for a topic, write questions about what IS covered rather than "
        "guessing. Respond ONLY with valid JSON matching the requested schema - no prose, "
        "no markdown code fences.\n\n"
        f"CONTEXT:\n{context}"
    )

    user_prompt = (
        f"Generate exactly {num_questions} unique multiple-choice questions about {sport}.\n"
        f"Difficulty target: {difficulty}.\n\n"
        "Return a JSON object with this exact shape:\n"
        "{\n"
        '  "questions": [\n'
        "    {\n"
        '      "question": "string",\n'
        '      "options": {"A": "string", "B": "string", "C": "string", "D": "string"},\n'
        '      "correct_answer": "A" | "B" | "C" | "D",\n'
        '      "explanation": "string, 1-2 sentences grounded in the context"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Only one option should be correct. Keep wrong options plausible, not silly."
        f"{avoid_clause}"
    )

    return [
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_prompt},
    ]


def compile_quiz_data(
    sport: str,
    difficulty: str,
    num_questions: int = DEFAULT_NUM_QUESTIONS,
    avoid_questions: List[str] = None,
) -> QuizResult:
    """
    Runs the full RAG pipeline and returns a QuizResult.
    Raises QuizGenerationError on any unrecoverable failure (bad API key,
    network issue, malformed model output after retry, etc.).
    """
    if not GROQ_API_KEY:
        raise QuizGenerationError(
            "No Groq API key found. Add GROQ_API_KEY to your .env file."
        )

    if Groq is None:
        raise QuizGenerationError(
            "The 'groq' package is not installed. Install it with 'pip install groq' and restart the app."
        ) from GROQ_IMPORT_ERROR

    context = _gather_context(sport)
    messages = _build_messages(sport, difficulty, context, num_questions, avoid_questions or [])

    client = Groq(api_key=GROQ_API_KEY)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.8,
            response_format={"type": "json_object"},
        )
        raw_content = response.choices[0].message.content
    except Exception as e:
        raise QuizGenerationError(_format_llm_error(e)) from e

    try:
        parsed = json.loads(raw_content)
        raw_questions = parsed["questions"]
        questions = [
            QuizQuestion(
                question=q["question"],
                options=q["options"],
                correct_answer=q["correct_answer"].strip().upper()[0],
                explanation=q["explanation"],
            )
            for q in raw_questions
        ]
    except (json.JSONDecodeError, KeyError, TypeError, IndexError) as e:
        raise QuizGenerationError(
            f"Model returned an unparseable response: {e}\nRaw output: {raw_content[:500]}"
        ) from e

    if not questions:
        raise QuizGenerationError("Model returned zero questions.")

    return QuizResult(sport=sport, difficulty=difficulty, questions=questions, context_used=context)
