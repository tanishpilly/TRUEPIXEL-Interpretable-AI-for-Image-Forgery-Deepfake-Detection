"""Database session setup — SQLite locally, DATABASE_URL (e.g., Postgres) in production."""

from __future__ import annotations

import os

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from backend.config import DB_PATH

_env_url = os.getenv("DATABASE_URL", "").strip()
if _env_url.startswith("postgres://"):
    _env_url = _env_url.replace("postgres://", "postgresql://", 1)

DATABASE_URL = _env_url or f"sqlite:///{DB_PATH.as_posix()}"
_is_sqlite = DATABASE_URL.startswith("sqlite")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if _is_sqlite else {},
    pool_pre_ping=not _is_sqlite,
    future=True,
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
Base = declarative_base()


def init_db() -> None:
    from backend.database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
