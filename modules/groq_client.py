"""
groq_client.py
Wrapper around Groq's API (fast inference for open models like Llama 3.3).
Handles: conversational tutoring, quiz generation, flashcard generation,
and RAG-grounded answers.
"""
import os
import json
import streamlit as st
from groq import Groq

DEFAULT_MODEL = "llama-3.3-70b-versatile"  # check console.groq.com/docs/models for current options


def get_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Add it to your .env file or Streamlit secrets."
        )
    return Groq(api_key=api_key)


TUTOR_SYSTEM_PROMPT = """You are EduBuddy, a friendly, patient, and encouraging AI learning mentor.
Your job is to help students understand concepts deeply, not just give them answers.
- Explain step by step, using simple language and relatable examples.
- If a student asks for a direct answer to homework, guide them toward it with a hint first.
- Adapt your tone to be supportive and motivating.
- Keep answers focused and not overly long unless the student asks for more depth.
"""


def chat_with_tutor(messages: list[dict], context: str | None = None) -> str:
    """
    messages: list of {"role": "user"/"assistant", "content": str}
    context: optional retrieved text (from uploaded documents) to ground the answer
    """
    client = get_client()

    system_prompt = TUTOR_SYSTEM_PROMPT
    if context:
        system_prompt += (
            "\n\nUse the following study material context to inform your answer "
            "when relevant. If the context doesn't contain the answer, rely on your "
            "own knowledge but mention that it's outside the provided material.\n\n"
            f"CONTEXT:\n{context}"
        )

    full_messages = [{"role": "system", "content": system_prompt}] + messages

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=full_messages,
        temperature=0.7,
    )
    return response.choices[0].message.content


def generate_quiz(topic: str, num_questions: int = 5, difficulty: str = "medium") -> list[dict]:
    """
    Returns a list of dicts:
    [{"question": str, "options": [str,...], "answer_index": int, "explanation": str}, ...]
    """
    client = get_client()

    prompt = f"""Generate a {difficulty}-difficulty multiple-choice quiz on the topic: "{topic}".
Create exactly {num_questions} questions. Each question must have exactly 4 options,
only one correct.

Respond with ONLY valid JSON (no markdown, no preamble) in this exact schema:
{{
  "questions": [
    {{
      "question": "string",
      "options": ["string", "string", "string", "string"],
      "answer_index": 0,
      "explanation": "short string explaining the correct answer"
    }}
  ]
}}
"""
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise quiz-generation engine. Output strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.6,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        data = json.loads(raw)
        return data["questions"]
    except (json.JSONDecodeError, KeyError) as e:
        raise ValueError(f"Failed to parse quiz JSON from Groq: {e}\nRaw output:\n{raw}")


def generate_flashcards(topic: str, num_cards: int = 8) -> list[dict]:
    """
    Returns a list of dicts: [{"front": str, "back": str}, ...]
    """
    client = get_client()

    prompt = f"""Create exactly {num_cards} flashcards to help a student learn: "{topic}".
Each flashcard should have a short "front" (term/question) and a concise "back" (definition/answer).

Respond with ONLY valid JSON (no markdown, no preamble) in this exact schema:
{{
  "flashcards": [
    {{"front": "string", "back": "string"}}
  ]
}}
"""
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "system", "content": "You are a precise flashcard-generation engine. Output strict JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.6,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()

    try:
        data = json.loads(raw)
        return data["flashcards"]
    except (json.JSONDecodeError, KeyError) as e:
        raise ValueError(f"Failed to parse flashcards JSON from Groq: {e}\nRaw output:\n{raw}")


def summarize_document(text: str) -> str:
    client = get_client()

    prompt = f"""
Summarize the following document into concise, well-structured study notes.

Document:

{text[:12000]}
"""

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are an expert study assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.3,
        max_tokens=1000
    )

    return response.choices[0].message.content