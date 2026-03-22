import json
import logging
from datetime import datetime
from openai import OpenAI
from config import OPENROUTER_API_KEY, OPENROUTER_BASE_URL, LLM_MODEL, TIMEZONE

logger = logging.getLogger(__name__)

client = OpenAI(
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
)

SYSTEM_PROMPT = """You are a personal life assistant. The user sends raw, unformatted messages throughout their day.
Your job is to classify each message and extract structured data from it.

Always return ONLY valid JSON — no explanation, no markdown, no code blocks. Raw JSON only.

Categories:
- expense: money spent (extract: amount as float — IMPORTANT: expand shorthand like "30k"→30000, "1.5k"→1500, "2m"→2000000; currency as string default "TL"; expense_category as one of [food_drink, transport, shopping, health, entertainment, bills, other], merchant as string or null, date as "YYYY-MM-DD")
- task: something to do or reminder (extract: title as string, due_date as "YYYY-MM-DD" or null, priority as one of [low, medium, high])
- note: factual information or reference to remember (extract: title as string, body as string, tags as list of strings)
- idea: creative or product thought (extract: title as string, body as string, tags as list of strings)
- info: contact info, important dates, facts (extract: title as string, body as string, info_type as one of [contact, date, fact, other])
- unclear: genuinely ambiguous, cannot determine category (set needs_clarification: true, ask ONE short question)

Return format (strict):
{
  "category": "expense|task|note|idea|info|unclear",
  "confidence": <float 0.0-1.0>,
  "fields": { <category-specific fields> },
  "needs_clarification": false,
  "clarification_question": null,
  "user_reply": "<short friendly confirmation to send back to user, use relevant emoji>"
}

For user_reply:
- expense: "💸 Expense logged\\n{expense_category_readable} · {amount} {currency} · {date_readable}"
- task: "✅ Task saved\\n{title}" + " · due {due_date_readable}" if due_date exists
- note: "📝 Note saved\\nTopic: {tags joined}"
- idea: "💡 Idea captured\\n{title}"
- info: "📌 Info saved\\n{title}"
- unclear: just the clarification question"""


STRICT_PROMPT = SYSTEM_PROMPT + "\n\nCRITICAL: Return ONLY valid JSON. Nothing else."


def classify(text: str, today: str = None) -> dict:
    if today is None:
        today = datetime.now().strftime("%Y-%m-%d")

    user_message = f"Today is {today}.\n\nMessage: {text}"

    result = _call_llm(user_message, SYSTEM_PROMPT)
    if result is None:
        result = _call_llm(user_message, STRICT_PROMPT)
    if result is None:
        return _fallback(text)

    return result


def _call_llm(user_message: str, system_prompt: str) -> dict | None:
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=500,
        )
        raw = response.choices[0].message.content.strip()

        # Strip markdown code blocks if model wraps anyway
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        data = json.loads(raw)
        _validate(data)
        return data

    except (json.JSONDecodeError, KeyError, ValueError) as e:
        logger.warning(f"LLM parse error: {e}")
        return None
    except Exception as e:
        logger.error(f"LLM API error: {e}")
        return None


def _validate(data: dict):
    required = {"category", "confidence", "fields", "needs_clarification", "user_reply"}
    if not required.issubset(data.keys()):
        raise ValueError(f"Missing keys: {required - data.keys()}")
    valid_categories = {"expense", "task", "note", "idea", "info", "unclear"}
    if data["category"] not in valid_categories:
        raise ValueError(f"Invalid category: {data['category']}")


TASK_EDIT_PROMPT = """You are a task management assistant. The user may be trying to edit an existing task.

Given the user's message and a list of their open tasks, determine if they want to edit a task.

Return ONLY valid JSON:
{
  "is_edit": true/false,
  "task_id": <integer id or null>,
  "new_due_date": "<YYYY-MM-DD or null>",
  "new_title": "<new title string or null>"
}

Only set is_edit=true if you are confident the user is referring to an existing task.
If is_edit=false, set all other fields to null."""


def detect_task_edit(text: str, tasks: list[dict], today: str) -> dict | None:
    """
    Check if a message is trying to edit an existing task.
    tasks: list of {id, title, due_date}
    Returns dict with is_edit, task_id, new_due_date, new_title — or None on failure.
    """
    if not tasks:
        return {"is_edit": False, "task_id": None, "new_due_date": None, "new_title": None}

    task_list = "\n".join([
        f"ID {t['id']}: {t['title']}" + (f" (due {t['due_date']})" if t['due_date'] else "")
        for t in tasks
    ])
    user_message = f"Today is {today}.\n\nOpen tasks:\n{task_list}\n\nUser message: {text}"

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": TASK_EDIT_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.1,
            max_tokens=150,
        )
        raw = response.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        return json.loads(raw)
    except Exception as e:
        logger.warning(f"Task edit detection failed: {e}")
        return None


def parse_date(text: str, today: str) -> str | None:
    """Parse a natural language date string into YYYY-MM-DD."""
    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": f"Today is {today}. Convert the date expression to YYYY-MM-DD format. Return ONLY the date string, nothing else. If unparseable, return null."},
                {"role": "user", "content": text},
            ],
            temperature=0.1,
            max_tokens=20,
        )
        result = response.choices[0].message.content.strip().strip('"')
        if result == "null" or not result:
            return None
        datetime.strptime(result, "%Y-%m-%d")  # validate format
        return result
    except Exception as e:
        logger.warning(f"Date parse failed: {e}")
        return None


def _fallback(text: str) -> dict:
    return {
        "category": "unknown",
        "confidence": 0.0,
        "fields": {},
        "needs_clarification": False,
        "clarification_question": None,
        "user_reply": "📥 Saved! (couldn't auto-categorize — use /search to find it later)",
    }
