import uuid

from sqlalchemy.orm import Session
from sqlalchemy.sql import func

from app.models.chat import ChatMessage, ChatThread


def get_thread(db: Session, thread_id: uuid.UUID, user_id: int) -> ChatThread | None:
    """Only the thread of this user: for anyone else it does not exist."""
    return db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).first()


def create_thread(db: Session, thread_id: uuid.UUID, user_id: int, course_id: int | None) -> None:
    db.add(ChatThread(id=thread_id, user_id=user_id, course_id=course_id))
    db.flush()  # the messages refer to it


def count_messages(db: Session, thread_id: uuid.UUID) -> int:
    return db.query(func.count(ChatMessage.id)).filter(ChatMessage.thread_id == thread_id).scalar()


def recent_messages(db: Session, thread_id: uuid.UUID, limit: int) -> list[ChatMessage]:
    """The last messages, the oldest of them first."""
    rows = db.query(ChatMessage).filter(ChatMessage.thread_id == thread_id).order_by(ChatMessage.id.desc()).limit(limit)
    return list(reversed(rows.all()))


def add_messages(db: Session, thread_id: uuid.UUID, messages: list[tuple[str, str]]) -> None:
    db.add_all(ChatMessage(thread_id=thread_id, role=role, content=content) for role, content in messages)
    db.query(ChatThread).filter(ChatThread.id == thread_id).update({"updated_at": func.now()})


def delete_thread(db: Session, thread_id: uuid.UUID, user_id: int) -> bool:
    """The messages go with it (the database cascades)."""
    deleted = db.query(ChatThread).filter(ChatThread.id == thread_id, ChatThread.user_id == user_id).delete()
    return bool(deleted)
