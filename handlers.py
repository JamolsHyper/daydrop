import re
import logging
from datetime import datetime, date, timedelta
from collections import Counter
from telegram import Update
from telegram.ext import ContextTypes
from sqlalchemy import distinct, func
from database import get_session
from models import Capture, Task, Expense, Note, Budget
import llm

logger = logging.getLogger(__name__)

pending_clarifications: dict = {}
pending_edits: dict = {}  # {user_id: capture_id}

LABEL_MAP = {
    "food_drink": "Food & Drink",
    "transport": "Transport",
    "shopping": "Shopping",
    "health": "Health",
    "entertainment": "Entertainment",
    "bills": "Bills",
    "other": "Other",
}

# Keywords that suggest the user wants to edit an existing task
EDIT_KEYWORDS = {
    "move", "reschedule", "postpone", "push", "shift", "change",
    "update", "actually", "instead", "delay", "earlier", "later",
    "edit", "modify", "cancel", "snooze",
}


def _parse_amount(raw_text: str, llm_amount: float) -> float:
    match = re.search(r"(\d+(?:\.\d+)?)\s*([km])\b", raw_text.lower())
    if match:
        num = float(match.group(1))
        suffix = match.group(2)
        expanded = num * 1000 if suffix == "k" else num * 1_000_000
        if abs(llm_amount - num) < 0.01:
            return expanded
    return llm_amount


def _fmt(amount: float) -> str:
    if amount == int(amount):
        return f"{int(amount):,}"
    return f"{amount:,.2f}"


def _expense_reply(amount: float, currency: str, category: str, expense_date: datetime) -> str:
    label = LABEL_MAP.get(category, category.title())
    date_str = expense_date.strftime("%b %d, %Y")
    return f"💸 Expense logged\n{label} · {_fmt(amount)} {currency} · {date_str}"


def _get_budget_warning(db, user_id: int, category: str, currency: str) -> str | None:
    """Return a warning string if category spending exceeds 80% of budget."""
    budget = db.query(Budget).filter(
        Budget.telegram_user_id == user_id,
        Budget.category == category,
    ).first()
    if not budget:
        return None

    now = datetime.utcnow()
    month_start = datetime(now.year, now.month, 1)
    spent = db.query(func.sum(Expense.amount)).filter(
        Expense.telegram_user_id == user_id,
        Expense.expense_category == category,
        Expense.date >= month_start,
    ).scalar() or 0.0

    pct = spent / budget.amount if budget.amount > 0 else 0
    remaining = budget.amount - spent

    if remaining <= 0:
        return f"🚨 Over budget! Spent {_fmt(spent)} / {_fmt(budget.amount)} {budget.currency} on {LABEL_MAP.get(category, category)}"
    elif pct >= 0.8:
        return f"⚠️ {_fmt(remaining)} {budget.currency} left in {LABEL_MAP.get(category, category)} budget ({int(pct*100)}% used)"
    return None


def _check_recurring(db, user_id: int, category: str, merchant: str | None) -> str | None:
    """Return a note if this expense pattern repeats 5 times this month."""
    if not merchant:
        return None
    now = datetime.utcnow()
    month_start = datetime(now.year, now.month, 1)
    count = db.query(func.count(Expense.id)).filter(
        Expense.telegram_user_id == user_id,
        Expense.expense_category == category,
        Expense.merchant == merchant,
        Expense.date >= month_start,
    ).scalar() or 0
    if count == 5:
        avg = db.query(func.avg(Expense.amount)).filter(
            Expense.telegram_user_id == user_id,
            Expense.merchant == merchant,
            Expense.date >= month_start,
        ).scalar() or 0
        currency = db.query(Expense.currency).filter(
            Expense.telegram_user_id == user_id,
            Expense.merchant == merchant,
        ).first()
        cur = currency[0] if currency else ""
        return f"📊 You've logged {merchant} {count} times this month (avg {_fmt(avg)} {cur})"
    return None


def _has_edit_intent(text: str) -> bool:
    words = set(text.lower().split())
    return bool(words & EDIT_KEYWORDS)


# ─── Message handler ──────────────────────────────────────────────────────────

async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = update.message.text.strip()

    if user_id in pending_clarifications:
        await _handle_clarification_reply(update, context, user_id, text)
        return

    if user_id in pending_edits:
        await _handle_edit_reply(update, context, user_id, text)
        return

    today = date.today().isoformat()

    # Check for natural language task editing before normal classification
    if _has_edit_intent(text):
        db = get_session()
        try:
            open_tasks = db.query(Task).filter(
                Task.telegram_user_id == user_id, Task.status == "open"
            ).all()
            if open_tasks:
                task_dicts = [
                    {"id": t.id, "title": t.title, "due_date": t.due_date.strftime("%Y-%m-%d") if t.due_date else None}
                    for t in open_tasks
                ]
                edit_result = llm.detect_task_edit(text, task_dicts, today)
                if edit_result and edit_result.get("is_edit") and edit_result.get("task_id"):
                    task = db.query(Task).filter(
                        Task.id == edit_result["task_id"],
                        Task.telegram_user_id == user_id,
                    ).first()
                    if task:
                        changes = []
                        if edit_result.get("new_due_date"):
                            task.due_date = datetime.strptime(edit_result["new_due_date"], "%Y-%m-%d")
                            changes.append(f"due → {task.due_date.strftime('%b %d')}")
                        if edit_result.get("new_title"):
                            task.title = edit_result["new_title"]
                            changes.append(f"renamed")
                        if changes:
                            db.commit()
                            await update.message.reply_text(
                                f"✅ Updated _{task.title}_\n{' · '.join(changes)}",
                                parse_mode="Markdown"
                            )
                            return
        except Exception as e:
            logger.error(f"Task edit check failed: {e}")
        finally:
            db.close()

    result = llm.classify(text, today=today)

    db = get_session()
    try:
        capture = Capture(
            telegram_user_id=user_id,
            raw_text=text,
            category=result["category"],
            confidence=result["confidence"],
            llm_json=result,
        )
        db.add(capture)
        db.flush()

        if result["needs_clarification"]:
            pending_clarifications[user_id] = {"text": text, "capture_id": capture.id}
            db.commit()
            await update.message.reply_text(result["clarification_question"])
            return

        reply, extra_notes = _save_to_category_table(db, capture, result, user_id)
        db.commit()

        if result["confidence"] < 0.75 and result["category"] not in ("unknown", "unclear"):
            reply += f"\n\n_(low confidence — auto-categorized as {result['category']})_"

        full_reply = reply
        for note in extra_notes:
            full_reply += f"\n\n{note}"

        await update.message.reply_text(full_reply, parse_mode="Markdown")

    except Exception as e:
        db.rollback()
        logger.error(f"Error handling message: {e}")
        await update.message.reply_text("Something went wrong saving that. Try again.")
    finally:
        db.close()


async def _handle_clarification_reply(update: Update, context: ContextTypes.DEFAULT_TYPE, user_id: int, reply_text: str):
    pending = pending_clarifications.pop(user_id)
    original_text = pending["text"]
    capture_id = pending["capture_id"]

    today = date.today().isoformat()
    combined = f"{original_text}\n\nUser clarified: {reply_text}"
    result = llm.classify(combined, today=today)

    db = get_session()
    try:
        capture = db.get(Capture, capture_id)
        if capture:
            capture.category = result["category"]
            capture.confidence = result["confidence"]
            capture.llm_json = result

        reply, extra_notes = _save_to_category_table(db, capture, result, user_id)
        db.commit()
        full_reply = reply
        for note in extra_notes:
            full_reply += f"\n\n{note}"
        await update.message.reply_text(full_reply, parse_mode="Markdown")
    except Exception as e:
        db.rollback()
        logger.error(f"Error handling clarification: {e}")
        await update.message.reply_text("Something went wrong. Message was saved, check /search later.")
    finally:
        db.close()


def _save_to_category_table(db, capture: Capture, result: dict, user_id: int) -> tuple[str, list[str]]:
    """Returns (reply, list_of_extra_notes)."""
    category = result["category"]
    fields = result.get("fields", {})
    extra_notes = []

    if category == "expense":
        date_str = fields.get("date")
        expense_date = datetime.strptime(date_str, "%Y-%m-%d") if date_str else datetime.utcnow()
        raw_amount = float(fields.get("amount", 0))
        amount = _parse_amount(capture.raw_text, raw_amount)
        currency = fields.get("currency", "TL")
        exp_cat = fields.get("expense_category", "other")
        merchant = fields.get("merchant")

        db.add(Expense(
            capture_id=capture.id,
            telegram_user_id=user_id,
            amount=amount,
            currency=currency,
            expense_category=exp_cat,
            merchant=merchant,
            date=expense_date,
        ))
        db.flush()

        # Budget warning
        warning = _get_budget_warning(db, user_id, exp_cat, currency)
        if warning:
            extra_notes.append(warning)

        # Recurring detection
        recurring = _check_recurring(db, user_id, exp_cat, merchant)
        if recurring:
            extra_notes.append(recurring)

        return _expense_reply(amount, currency, exp_cat, expense_date), extra_notes

    elif category == "task":
        due_date = None
        due_str = fields.get("due_date")
        if due_str:
            try:
                due_date = datetime.strptime(due_str, "%Y-%m-%d")
            except ValueError:
                pass
        title = fields.get("title", capture.raw_text[:200])
        db.add(Task(
            capture_id=capture.id,
            telegram_user_id=user_id,
            title=title,
            due_date=due_date,
            priority=fields.get("priority", "medium"),
        ))
        due_part = f" · due {due_date.strftime('%b %d')}" if due_date else ""
        return f"✅ Task saved\n{title}{due_part}", extra_notes

    elif category in ("note", "idea", "info"):
        title = fields.get("title", "")
        tags = fields.get("tags", [])
        db.add(Note(
            capture_id=capture.id,
            telegram_user_id=user_id,
            type=category,
            title=title,
            body=fields.get("body", ""),
            tags=tags,
        ))
        icons = {"note": "📝", "idea": "💡", "info": "📌"}
        tag_str = f"\nTopic: {', '.join(tags)}" if tags else ""
        return f"{icons.get(category, '📝')} {category.title()} saved\n{title}{tag_str}", extra_notes

    return result.get("user_reply", "📥 Saved!"), extra_notes


# ─── Digest & streak ─────────────────────────────────────────────────────────

def _get_streak(db, user_id: int) -> int:
    """Count consecutive days with at least one capture ending today."""
    today = date.today()
    streak = 0
    check = today
    while True:
        day_start = datetime.combine(check, datetime.min.time())
        day_end = day_start + timedelta(days=1)
        count = db.query(func.count(Capture.id)).filter(
            Capture.telegram_user_id == user_id,
            Capture.created_at >= day_start,
            Capture.created_at < day_end,
        ).scalar() or 0
        if count == 0:
            break
        streak += 1
        check -= timedelta(days=1)
        if streak > 365:
            break
    return streak


def build_digest(user_id: int, for_date: date = None) -> str:
    if for_date is None:
        for_date = date.today()

    db = get_session()
    try:
        today_dt = datetime.combine(for_date, datetime.min.time())
        tomorrow_dt = today_dt + timedelta(days=1)
        yesterday_dt = today_dt - timedelta(days=1)

        # Open tasks
        tasks = (
            db.query(Task)
            .filter(Task.telegram_user_id == user_id, Task.status == "open")
            .order_by(Task.due_date.asc().nulls_last())
            .all()
        )

        # Yesterday's expenses
        yesterday_expenses = (
            db.query(Expense)
            .filter(
                Expense.telegram_user_id == user_id,
                Expense.date >= yesterday_dt,
                Expense.date < today_dt,
            )
            .all()
        )

        # Today's captures
        today_captures = (
            db.query(Capture)
            .filter(
                Capture.telegram_user_id == user_id,
                Capture.created_at >= today_dt,
                Capture.created_at < tomorrow_dt,
            )
            .all()
        )

        # Streak
        streak = _get_streak(db, user_id)

        lines = [f"🗓 *{for_date.strftime('%A, %b %d')}*"]

        if streak >= 3:
            lines.append(f"🔥 {streak} day streak!")

        lines.append("")

        # Tasks
        if tasks:
            lines.append(f"📋 *OPEN TASKS ({len(tasks)})*")
            for t in tasks:
                if t.due_date:
                    d = t.due_date.date()
                    if d < for_date:
                        lines.append(f"• {t.title} · ⚠️ overdue")
                    elif d == for_date:
                        lines.append(f"• {t.title} · today")
                    else:
                        lines.append(f"• {t.title} · {d.strftime('%b %d')}")
                else:
                    lines.append(f"• {t.title}")
        else:
            lines.append("📋 No open tasks ✓")

        lines.append("")

        # Yesterday's spending
        if yesterday_expenses:
            totals: dict[str, float] = {}
            currency = yesterday_expenses[0].currency
            for e in yesterday_expenses:
                cat = e.expense_category or "other"
                totals[cat] = totals.get(cat, 0) + e.amount
            lines.append("💸 *YESTERDAY*")
            for cat, total in sorted(totals.items(), key=lambda x: -x[1]):
                label = LABEL_MAP.get(cat, cat.title())
                lines.append(f"• {label}: {_fmt(total)} {currency}")
            lines.append(f"Total: *{_fmt(sum(totals.values()))} {currency}*")
        else:
            lines.append("💸 No expenses yesterday")

        # Budget status
        budgets = db.query(Budget).filter(Budget.telegram_user_id == user_id).all()
        if budgets:
            lines.append("")
            lines.append("📊 *BUDGETS*")
            now = datetime.utcnow()
            month_start = datetime(now.year, now.month, 1)
            for b in budgets:
                spent = db.query(func.sum(Expense.amount)).filter(
                    Expense.telegram_user_id == user_id,
                    Expense.expense_category == b.category,
                    Expense.date >= month_start,
                ).scalar() or 0.0
                pct = int((spent / b.amount) * 100) if b.amount > 0 else 0
                label = LABEL_MAP.get(b.category, b.category.title())
                bar = "🟥" if pct >= 100 else "🟧" if pct >= 80 else "🟩"
                lines.append(f"{bar} {label}: {_fmt(spent)} / {_fmt(b.amount)} {b.currency} ({pct}%)")

        # Today's captures (for /summary)
        if today_captures:
            lines.append("")
            by_cat: dict[str, int] = {}
            for c in today_captures:
                key = c.category or "unknown"
                by_cat[key] = by_cat.get(key, 0) + 1
            lines.append("📥 *CAPTURED TODAY*")
            cat_icons = {"expense": "💸", "task": "✅", "note": "📝", "idea": "💡", "info": "📌"}
            for cat, count in by_cat.items():
                icon = cat_icons.get(cat, "•")
                lines.append(f"{icon} {count} {cat}{'s' if count > 1 else ''}")

        return "\n".join(lines)
    finally:
        db.close()


async def send_morning_digest(context: ContextTypes.DEFAULT_TYPE):
    db = get_session()
    try:
        user_ids = [row[0] for row in db.query(distinct(Capture.telegram_user_id)).all()]
    finally:
        db.close()

    for user_id in user_ids:
        try:
            text = build_digest(user_id)
            await context.bot.send_message(chat_id=user_id, text=text, parse_mode="Markdown")
        except Exception as e:
            logger.error(f"Failed to send digest to {user_id}: {e}")


# ─── Commands ────────────────────────────────────────────────────────────────

async def cmd_tasks(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = get_session()
    try:
        tasks = (
            db.query(Task)
            .filter(Task.telegram_user_id == user_id, Task.status == "open")
            .order_by(Task.due_date.asc().nulls_last(), Task.created_at.asc())
            .all()
        )
        if not tasks:
            await update.message.reply_text("No open tasks. Send me something to do!")
            return

        today_d = date.today()
        lines = ["📋 *Open Tasks*\n"]
        for t in tasks:
            due = ""
            if t.due_date:
                d = t.due_date.date()
                if d < today_d:
                    due = f" · ⚠️ overdue ({d.strftime('%b %d')})"
                elif d == today_d:
                    due = " · today"
                else:
                    due = f" · {d.strftime('%b %d')}"
            lines.append(f"`#{t.id}` {t.title}{due}")

        lines.append("\n/done [id] · /done all · /snooze [id] [when]")
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
    finally:
        db.close()


async def cmd_done(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    args = context.args

    if not args:
        await update.message.reply_text("Usage: /done [id] or /done all")
        return

    db = get_session()
    try:
        if args[0].lower() == "all":
            tasks = db.query(Task).filter(Task.telegram_user_id == user_id, Task.status == "open").all()
            if not tasks:
                await update.message.reply_text("No open tasks to complete.")
                return
            for t in tasks:
                t.status = "done"
                t.completed_at = datetime.utcnow()
            db.commit()
            await update.message.reply_text(f"✅ Marked {len(tasks)} task{'s' if len(tasks) > 1 else ''} as done.")
            return

        if not args[0].isdigit():
            await update.message.reply_text("Usage: /done [id] or /done all")
            return

        task_id = int(args[0])
        task = db.query(Task).filter(Task.id == task_id, Task.telegram_user_id == user_id).first()
        if not task:
            await update.message.reply_text(f"Task #{task_id} not found.")
            return
        task.status = "done"
        task.completed_at = datetime.utcnow()
        db.commit()
        await update.message.reply_text(f"✅ Done: _{task.title}_", parse_mode="Markdown")
    finally:
        db.close()


async def cmd_snooze(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    args = context.args

    if len(args) < 2 or not args[0].isdigit():
        await update.message.reply_text("Usage: /snooze [id] [when]\nExample: /snooze 3 friday")
        return

    task_id = int(args[0])
    when_text = " ".join(args[1:])
    today = date.today().isoformat()

    new_date_str = llm.parse_date(when_text, today)
    if not new_date_str:
        await update.message.reply_text(f"Couldn't parse date: \"{when_text}\"\nTry: friday, tomorrow, next week, mar 28")
        return

    db = get_session()
    try:
        task = db.query(Task).filter(Task.id == task_id, Task.telegram_user_id == user_id).first()
        if not task:
            await update.message.reply_text(f"Task #{task_id} not found.")
            return
        task.due_date = datetime.strptime(new_date_str, "%Y-%m-%d")
        task.status = "open"
        db.commit()
        await update.message.reply_text(
            f"😴 Snoozed · _{task.title}_\n→ {task.due_date.strftime('%b %d, %Y')}",
            parse_mode="Markdown"
        )
    finally:
        db.close()


async def cmd_budget(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    args = context.args

    db = get_session()
    try:
        # /budget → show all budgets
        if not args:
            budgets = db.query(Budget).filter(Budget.telegram_user_id == user_id).all()
            if not budgets:
                await update.message.reply_text(
                    "No budgets set.\nUsage: /budget [category] [amount] [currency]\n"
                    "Example: /budget food 500000 uzs\n\n"
                    f"Categories: {', '.join(LABEL_MAP.keys())}"
                )
                return

            now = datetime.utcnow()
            month_start = datetime(now.year, now.month, 1)
            lines = ["📊 *Monthly Budgets*\n"]
            for b in budgets:
                spent = db.query(func.sum(Expense.amount)).filter(
                    Expense.telegram_user_id == user_id,
                    Expense.expense_category == b.category,
                    Expense.date >= month_start,
                ).scalar() or 0.0
                pct = int((spent / b.amount) * 100) if b.amount > 0 else 0
                remaining = b.amount - spent
                label = LABEL_MAP.get(b.category, b.category.title())
                bar = "🟥" if pct >= 100 else "🟧" if pct >= 80 else "🟩"
                lines.append(f"{bar} *{label}*")
                lines.append(f"   {_fmt(spent)} / {_fmt(b.amount)} {b.currency} ({pct}%)")
                if remaining > 0:
                    lines.append(f"   {_fmt(remaining)} {b.currency} remaining")
                else:
                    lines.append(f"   Over by {_fmt(abs(remaining))} {b.currency}")
            await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
            return

        # /budget [category] [amount] [currency]
        if len(args) < 2:
            await update.message.reply_text("Usage: /budget [category] [amount] [currency]\nExample: /budget food 500000 uzs")
            return

        raw_cat = args[0].lower()
        # Accept shorthand: food → food_drink
        cat_aliases = {
            "food": "food_drink", "drink": "food_drink", "transport": "transport",
            "shopping": "shopping", "health": "health", "entertainment": "entertainment",
            "bills": "bills", "other": "other",
        }
        category = cat_aliases.get(raw_cat, raw_cat)
        if category not in LABEL_MAP:
            await update.message.reply_text(
                f"Unknown category: {raw_cat}\nValid: {', '.join(cat_aliases.keys())}"
            )
            return

        raw_amount = args[1].lower().replace(",", "")
        if raw_amount.endswith("k"):
            amount = float(raw_amount[:-1]) * 1000
        elif raw_amount.endswith("m"):
            amount = float(raw_amount[:-1]) * 1_000_000
        else:
            amount = float(raw_amount)

        currency = args[2].upper() if len(args) > 2 else "UZS"

        existing = db.query(Budget).filter(
            Budget.telegram_user_id == user_id,
            Budget.category == category,
        ).first()

        if existing:
            existing.amount = amount
            existing.currency = currency
        else:
            db.add(Budget(
                telegram_user_id=user_id,
                category=category,
                amount=amount,
                currency=currency,
            ))
        db.commit()

        label = LABEL_MAP.get(category, category.title())
        await update.message.reply_text(
            f"✅ Budget set\n{label} · {_fmt(amount)} {currency}/month",
            parse_mode="Markdown"
        )
    except (ValueError, IndexError):
        await update.message.reply_text("Usage: /budget [category] [amount] [currency]\nExample: /budget food 500000 uzs")
    finally:
        db.close()


async def cmd_stats(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = get_session()
    try:
        now = datetime.utcnow()
        month_start = datetime(now.year, now.month, 1)

        total_captures = db.query(func.count(Capture.id)).filter(
            Capture.telegram_user_id == user_id,
            Capture.created_at >= month_start,
        ).scalar() or 0

        expenses = db.query(Expense).filter(
            Expense.telegram_user_id == user_id,
            Expense.date >= month_start,
        ).all()

        tasks_done = db.query(func.count(Task.id)).filter(
            Task.telegram_user_id == user_id,
            Task.status == "done",
            Task.completed_at >= month_start,
        ).scalar() or 0

        tasks_open = db.query(func.count(Task.id)).filter(
            Task.telegram_user_id == user_id,
            Task.status == "open",
        ).scalar() or 0

        tasks_overdue = db.query(func.count(Task.id)).filter(
            Task.telegram_user_id == user_id,
            Task.status == "open",
            Task.due_date < now,
        ).scalar() or 0

        streak = _get_streak(db, user_id)

        lines = [f"💡 *Your {now.strftime('%B')} so far*\n"]
        lines.append(f"📥 {total_captures} captures logged")
        lines.append(f"🔥 {streak} day streak")

        if expenses:
            currency = expenses[0].currency
            cat_totals: dict[str, float] = {}
            for e in expenses:
                cat = e.expense_category or "other"
                cat_totals[cat] = cat_totals.get(cat, 0) + e.amount

            total_spent = sum(cat_totals.values())
            top_cat = max(cat_totals, key=cat_totals.get)
            top_pct = int((cat_totals[top_cat] / total_spent) * 100) if total_spent > 0 else 0
            biggest = max(expenses, key=lambda e: e.amount)

            lines.append(f"\n💸 Total spent: *{_fmt(total_spent)} {currency}*")
            lines.append(f"📌 Top category: {LABEL_MAP.get(top_cat, top_cat)} ({top_pct}%)")
            lines.append(f"💰 Biggest expense: {_fmt(biggest.amount)} {currency}" +
                         (f" at {biggest.merchant}" if biggest.merchant else ""))

            # Busiest day of week
            day_counts = Counter(e.date.strftime("%A") for e in expenses)
            busiest = day_counts.most_common(1)[0][0] if day_counts else None
            if busiest:
                lines.append(f"📅 Busiest day: {busiest}")

        lines.append(f"\n✅ Tasks done: {tasks_done}")
        lines.append(f"📋 Open: {tasks_open}" + (f" · ⚠️ {tasks_overdue} overdue" if tasks_overdue else ""))

        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
    finally:
        db.close()


async def cmd_expenses(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = get_session()
    try:
        now = datetime.utcnow()
        expenses = (
            db.query(Expense)
            .filter(
                Expense.telegram_user_id == user_id,
                Expense.date >= datetime(now.year, now.month, 1),
            )
            .all()
        )
        if not expenses:
            await update.message.reply_text("No expenses logged this month.")
            return

        # Group by currency for multi-currency support
        by_currency: dict[str, dict[str, float]] = {}
        for e in expenses:
            cur = e.currency
            cat = e.expense_category or "other"
            by_currency.setdefault(cur, {})
            by_currency[cur][cat] = by_currency[cur].get(cat, 0) + e.amount

        lines = ["💸 *This month's expenses*\n"]
        for cur, totals in by_currency.items():
            if len(by_currency) > 1:
                lines.append(f"*— {cur} —*")
            for cat, total in sorted(totals.items(), key=lambda x: -x[1]):
                label = LABEL_MAP.get(cat, cat.title())
                lines.append(f"{label}: *{_fmt(total)} {cur}*")
            grand = sum(totals.values())
            lines.append(f"Total: *{_fmt(grand)} {cur}*")
            lines.append("")

        await update.message.reply_text("\n".join(lines).strip(), parse_mode="Markdown")
    finally:
        db.close()


async def cmd_week(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = get_session()
    try:
        today = date.today()
        week_start = datetime.combine(today - timedelta(days=today.weekday()), datetime.min.time())
        expenses = (
            db.query(Expense)
            .filter(Expense.telegram_user_id == user_id, Expense.date >= week_start)
            .all()
        )
        if not expenses:
            await update.message.reply_text("No expenses this week.")
            return

        by_currency: dict[str, dict[str, float]] = {}
        for e in expenses:
            cur = e.currency
            cat = e.expense_category or "other"
            by_currency.setdefault(cur, {})
            by_currency[cur][cat] = by_currency[cur].get(cat, 0) + e.amount

        lines = [f"💸 *This week ({week_start.strftime('%b %d')}–{today.strftime('%b %d')})*\n"]
        for cur, totals in by_currency.items():
            if len(by_currency) > 1:
                lines.append(f"*— {cur} —*")
            for cat, total in sorted(totals.items(), key=lambda x: -x[1]):
                label = LABEL_MAP.get(cat, cat.title())
                lines.append(f"{label}: *{_fmt(total)} {cur}*")
            grand = sum(totals.values())
            lines.append(f"Total: *{_fmt(grand)} {cur}*")
            lines.append("")

        await update.message.reply_text("\n".join(lines).strip(), parse_mode="Markdown")
    finally:
        db.close()


async def cmd_history(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    db = get_session()
    try:
        captures = (
            db.query(Capture)
            .filter(Capture.telegram_user_id == user_id)
            .order_by(Capture.created_at.desc())
            .limit(10)
            .all()
        )
        if not captures:
            await update.message.reply_text("Nothing captured yet. Send me anything!")
            return

        cat_icons = {"expense": "💸", "task": "✅", "note": "📝", "idea": "💡", "info": "📌", "unknown": "📥"}
        lines = ["🕘 *Last 10 captures*\n"]
        for c in captures:
            icon = cat_icons.get(c.category, "•")
            date_str = c.created_at.strftime("%b %d %H:%M")
            preview = c.raw_text[:60] + ("…" if len(c.raw_text) > 60 else "")
            lines.append(f"`#{c.id}` {icon} {preview} · _{date_str}_")

        lines.append("\n/delete [id] · /edit [id]")
        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
    finally:
        db.close()


async def cmd_delete(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    args = context.args

    if not args or not args[0].isdigit():
        await update.message.reply_text("Usage: /delete [id]\nFind IDs with /history")
        return

    capture_id = int(args[0])
    db = get_session()
    try:
        capture = db.query(Capture).filter(
            Capture.id == capture_id,
            Capture.telegram_user_id == user_id,
        ).first()
        if not capture:
            await update.message.reply_text(f"Capture #{capture_id} not found.")
            return

        if capture.category == "expense":
            db.query(Expense).filter(Expense.capture_id == capture_id).delete()
        elif capture.category == "task":
            db.query(Task).filter(Task.capture_id == capture_id).delete()
        elif capture.category in ("note", "idea", "info"):
            db.query(Note).filter(Note.capture_id == capture_id).delete()

        preview = capture.raw_text[:60]
        db.delete(capture)
        db.commit()
        await update.message.reply_text(f"🗑 Deleted: _{preview}_", parse_mode="Markdown")
    finally:
        db.close()


async def cmd_edit(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    args = context.args

    if not args or not args[0].isdigit():
        await update.message.reply_text("Usage: /edit [id]\nFind IDs with /history")
        return

    capture_id = int(args[0])
    db = get_session()
    try:
        capture = db.query(Capture).filter(
            Capture.id == capture_id,
            Capture.telegram_user_id == user_id,
        ).first()
        if not capture:
            await update.message.reply_text(f"Capture #{capture_id} not found.")
            return

        pending_edits[user_id] = capture_id
        await update.message.reply_text(
            f"✏️ Editing capture #{capture_id}:\n_{capture.raw_text}_\n\nSend the corrected version:",
            parse_mode="Markdown"
        )
    finally:
        db.close()


async def _handle_edit_reply(update: Update, context: ContextTypes.DEFAULT_TYPE, user_id: int, new_text: str):
    capture_id = pending_edits.pop(user_id)
    today = date.today().isoformat()
    result = llm.classify(new_text, today=today)

    db = get_session()
    try:
        capture = db.query(Capture).filter(
            Capture.id == capture_id,
            Capture.telegram_user_id == user_id,
        ).first()
        if not capture:
            await update.message.reply_text("Capture not found.")
            return

        if capture.category == "expense":
            db.query(Expense).filter(Expense.capture_id == capture_id).delete()
        elif capture.category == "task":
            db.query(Task).filter(Task.capture_id == capture_id).delete()
        elif capture.category in ("note", "idea", "info"):
            db.query(Note).filter(Note.capture_id == capture_id).delete()

        capture.raw_text = new_text
        capture.category = result["category"]
        capture.confidence = result["confidence"]
        capture.llm_json = result
        db.flush()

        reply, _ = _save_to_category_table(db, capture, result, user_id)
        db.commit()
        await update.message.reply_text(f"✅ Updated\n{reply}", parse_mode="Markdown")
    except Exception as e:
        db.rollback()
        logger.error(f"Edit reply error: {e}")
        await update.message.reply_text("Something went wrong. Try again.")
    finally:
        db.close()


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE):
    text = """
🤖 *DayDrop — Command Reference*

Just send any message and I'll categorize it automatically.
Expenses, tasks, notes, ideas, contacts — all handled.

─────────────────────
📋 *TASKS*
/tasks — list all open tasks
/done [id] — mark task complete
/done all — mark all tasks done
/snooze [id] [when] — reschedule

💸 *EXPENSES*
/expenses — this month by category
/week — this week by category
/budget — view monthly budgets
/budget [cat] [amount] [cur] — set a budget

📊 *INSIGHTS*
/stats — your month in numbers
/summary — today's full recap

📥 *CAPTURES*
/history — last 10 captures
/search [keyword] — search everything
/edit [id] — correct a capture
/delete [id] — delete a capture

─────────────────────
*Tips:*
• "30k uzs" and "1.5m" work for amounts
• "call dentist tomorrow" → auto-task
• "move task 3 to friday" → edits it directly
""".strip()
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    text = build_digest(user_id, for_date=date.today())
    await update.message.reply_text(text, parse_mode="Markdown")


async def cmd_search(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.effective_user.id
    if not context.args:
        await update.message.reply_text("Usage: /search {keyword}\nExample: /search figma")
        return

    keyword = " ".join(context.args).lower()
    db = get_session()
    try:
        captures = (
            db.query(Capture)
            .filter(
                Capture.telegram_user_id == user_id,
                Capture.raw_text.ilike(f"%{keyword}%"),
            )
            .order_by(Capture.created_at.desc())
            .limit(10)
            .all()
        )
        if not captures:
            await update.message.reply_text(f"Nothing found for *{keyword}*.", parse_mode="Markdown")
            return

        lines = [f"🔍 *Results for \"{keyword}\"*\n"]
        for c in captures:
            date_str = c.created_at.strftime("%b %d")
            tag = f"[{c.category}]" if c.category else ""
            lines.append(f"• {c.raw_text[:100]} {tag} · _{date_str}_")

        await update.message.reply_text("\n".join(lines), parse_mode="Markdown")
    finally:
        db.close()
