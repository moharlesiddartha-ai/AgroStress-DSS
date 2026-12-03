import os
from pathlib import Path
from typing import Generator
from urllib.parse import quote_plus

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BASE_DIR = Path(__file__).parent
load_dotenv(BASE_DIR / ".env")


class Base(DeclarativeBase):
    pass


def build_database_url() -> str:
    """Resolve database connection URL strictly from environment variables."""
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        if env_url.startswith("mysql://"):
            return "mysql+pymysql://" + env_url[len("mysql://"):]
        return env_url

    db_host = os.getenv("DB_HOST", "127.0.0.1").strip()
    db_port = os.getenv("DB_PORT", "3306").strip()
    db_name = os.getenv("DB_NAME", "crop_stress_db").strip()
    db_user = os.getenv("DB_USER", "").strip()
    db_password = os.getenv("DB_PASSWORD", "")

    if not db_user:
        return ""

    encoded_user = quote_plus(db_user)
    encoded_pass = quote_plus(db_password)
    return f"mysql+pymysql://{encoded_user}:{encoded_pass}@{db_host}:{db_port}/{db_name}?charset=utf8mb4"


def create_db_engine(database_url: str | None = None) -> Engine | None:
    """Create a configured SQLAlchemy engine for MySQL (or SQLite in tests)."""
    url = database_url if database_url is not None else build_database_url()
    if not url:
        return None

    connect_args: dict = {}
    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        return create_engine(url, connect_args=connect_args, future=True)

    ssl_ca = os.getenv("DB_SSL_CA", "").strip()
    ssl_required = os.getenv("DB_SSL_REQUIRED", "false").strip().lower() in {"1", "true", "yes"}
    if ssl_ca:
        connect_args["ssl"] = {"ca": ssl_ca}
    elif ssl_required:
        connect_args["ssl"] = {"ssl_mode": "REQUIRED"}

    return create_engine(
        url,
        pool_pre_ping=True,
        pool_recycle=300,
        pool_size=5,
        max_overflow=10,
        connect_args=connect_args,
        future=True,
    )


engine = create_db_engine()
SessionLocal = (
    sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
    if engine is not None
    else None
)


def configure_database(database_url: str) -> None:
    """Reconfigure engine and session factory (used for testing or dynamic setup)."""
    global engine, SessionLocal
    engine = create_db_engine(database_url)
    SessionLocal = (
        sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
        if engine is not None
        else None
    )


def init_db() -> tuple[bool, str]:
    """Ensure all SQLAlchemy tables exist in the configured database."""
    if engine is None:
        return False, "Database credentials are not configured in environment variables."
    try:
        import models  # noqa: F401
        Base.metadata.create_all(bind=engine)
        return True, "Database tables verified."
    except Exception as exc:
        return False, str(exc)


def check_db_connection() -> tuple[bool, str]:
    """Validate live connectivity to the configured database."""
    if engine is None:
        return False, "Database not configured (set DATABASE_URL or DB_USER/DB_PASSWORD)."
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True, "Connected"
    except Exception as exc:
        return False, str(exc)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a managed database session."""
    if SessionLocal is None:
        raise RuntimeError("Database is not configured. Set DATABASE_URL or DB_* environment variables.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def get_optional_db() -> Generator[Session | None, None, None]:
    """FastAPI dependency yielding a database session if configured, else None."""
    if SessionLocal is None:
        yield None
        return
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
