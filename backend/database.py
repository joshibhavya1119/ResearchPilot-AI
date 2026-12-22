import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

logger = logging.getLogger("researchpilot.database")

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH)

SQLITE_FALLBACK_URL = "sqlite:///./researchpilot.db"
DATABASE_URL = os.getenv("DATABASE_URL")


def _create_engine_with_fallback():
    if DATABASE_URL:
        try:
            pg_engine = create_engine(DATABASE_URL, pool_pre_ping=True)
            with pg_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("Connected to primary database.")
            return pg_engine, "postgresql"
        except Exception as exc:
            logger.warning(
                "Primary DATABASE_URL unreachable (%s). Falling back to local SQLite (%s).",
                exc,
                SQLITE_FALLBACK_URL,
            )
    else:
        logger.warning(
            "DATABASE_URL is not set in %s. Falling back to local SQLite (%s).",
            ENV_PATH,
            SQLITE_FALLBACK_URL,
        )

    sqlite_engine = create_engine(
        SQLITE_FALLBACK_URL,
        connect_args={"check_same_thread": False},
    )
    return sqlite_engine, "sqlite"


engine, DB_BACKEND = _create_engine_with_fallback()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
