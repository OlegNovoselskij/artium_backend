import uuid

from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, Text, Uuid, func

from app.database import Base


class ChatThread(Base):
    """A conversation of one user with the agent (app/rag/agent). Nobody else may continue or read it."""

    __tablename__ = "chat_threads"

    id = Column(Uuid, primary_key=True, default=uuid.uuid4)  # not a counter: the number is not guessable
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    # the course the questions are limited to. No foreign key on purpose: a missing course would otherwise show
    # up as a database error, and the user could find out which course numbers exist. A deleted course just
    # leaves a conversation that finds nothing.
    course_id = Column(Integer)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
    updated_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (Index("ix_chat_messages_thread", "thread_id", "id"),)  # "the last messages of a thread"

    id = Column(Integer, primary_key=True)
    thread_id = Column(Uuid, ForeignKey("chat_threads.id", ondelete="CASCADE"), nullable=False)
    role = Column(String, nullable=False)  # "student" or "assistant"
    content = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, server_default=func.now())
