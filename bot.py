import logging
from datetime import time
from telegram.ext import ApplicationBuilder, MessageHandler, CommandHandler, filters
from config import TELEGRAM_TOKEN
from database import init_db
from handlers import (
    on_message,
    cmd_help,
    cmd_tasks,
    cmd_done,
    cmd_snooze,
    cmd_budget,
    cmd_stats,
    cmd_expenses,
    cmd_week,
    cmd_summary,
    cmd_history,
    cmd_search,
    cmd_edit,
    cmd_delete,
    send_morning_digest,
)

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# 07:30 GMT+5 = 02:30 UTC
DIGEST_TIME_UTC = time(hour=2, minute=30)


def main():
    logger.info("Initializing database...")
    init_db()

    logger.info("Starting DayDrop bot...")
    app = ApplicationBuilder().token(TELEGRAM_TOKEN).build()

    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("tasks", cmd_tasks))
    app.add_handler(CommandHandler("done", cmd_done))
    app.add_handler(CommandHandler("snooze", cmd_snooze))
    app.add_handler(CommandHandler("budget", cmd_budget))
    app.add_handler(CommandHandler("stats", cmd_stats))
    app.add_handler(CommandHandler("expenses", cmd_expenses))
    app.add_handler(CommandHandler("week", cmd_week))
    app.add_handler(CommandHandler("summary", cmd_summary))
    app.add_handler(CommandHandler("history", cmd_history))
    app.add_handler(CommandHandler("search", cmd_search))
    app.add_handler(CommandHandler("edit", cmd_edit))
    app.add_handler(CommandHandler("delete", cmd_delete))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    app.job_queue.run_daily(send_morning_digest, time=DIGEST_TIME_UTC)
    logger.info(f"Morning digest scheduled at {DIGEST_TIME_UTC} UTC (07:30 GMT+5)")

    logger.info("Bot is running. Polling for updates...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
