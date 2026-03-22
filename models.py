from datetime import datetime
from sqlalchemy import (
    Column, Integer, Float, String, Text, Boolean,
    DateTime, ForeignKey, JSON
)
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class Capture(Base):
    __tablename__ = "captures"

    id = Column(Integer, primary_key=True)
    telegram_user_id = Column(Integer, nullable=False)
    raw_text = Column(Text, nullable=False)
    category = Column(String(20))        # expense/task/note/idea/info/unclear/unknown
    confidence = Column(Float)
    llm_json = Column(JSON)
    created_at = Column(DateTime, default=datetime.utcnow)


class Task(Base):
    __tablename__ = "tasks"

    id = Column(Integer, primary_key=True)
    capture_id = Column(Integer, ForeignKey("captures.id"))
    telegram_user_id = Column(Integer, nullable=False)
    title = Column(String(500), nullable=False)
    due_date = Column(DateTime, nullable=True)
    priority = Column(String(10), default="medium")  # low/medium/high
    status = Column(String(10), default="open")       # open/done/snoozed
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)


class Expense(Base):
    __tablename__ = "expenses"

    id = Column(Integer, primary_key=True)
    capture_id = Column(Integer, ForeignKey("captures.id"))
    telegram_user_id = Column(Integer, nullable=False)
    amount = Column(Float, nullable=False)
    currency = Column(String(10), default="TL")
    expense_category = Column(String(50))  # food/transport/shopping/etc
    merchant = Column(String(200), nullable=True)
    date = Column(DateTime, default=datetime.utcnow)
    synced_to_sheets = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


class Note(Base):
    __tablename__ = "notes"

    id = Column(Integer, primary_key=True)
    capture_id = Column(Integer, ForeignKey("captures.id"))
    telegram_user_id = Column(Integer, nullable=False)
    type = Column(String(10), nullable=False)  # note/idea/info
    title = Column(String(500))
    body = Column(Text)
    tags = Column(JSON, default=list)
    created_at = Column(DateTime, default=datetime.utcnow)


class Budget(Base):
    __tablename__ = "budgets"

    id = Column(Integer, primary_key=True)
    telegram_user_id = Column(Integer, nullable=False)
    category = Column(String(50), nullable=False)  # food_drink/transport/etc
    amount = Column(Float, nullable=False)
    currency = Column(String(10), default="UZS")
    created_at = Column(DateTime, default=datetime.utcnow)
