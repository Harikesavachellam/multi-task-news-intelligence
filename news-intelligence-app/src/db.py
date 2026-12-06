"""User activity and inference logging -- spec section 7.1.

Writes one row per inference to PostgreSQL or MySQL on AWS RDS when ``DB_URL`` is
set, and falls back to a local SQLite file otherwise. The fallback means the
logging path is exercised during development and needs no code change when the
app moves to EC2 -- only the environment variable changes.

Environment variables
---------------------
DB_URL     : SQLAlchemy URL, e.g.
             postgresql+psycopg2://user:pass@my-rds.xxxx.rds.amazonaws.com:5432/newsdb
             mysql+pymysql://user:pass@my-rds.xxxx.rds.amazonaws.com:3306/newsdb
LOG_DB_DIR : directory for the SQLite fallback file (default: current directory)

Never commit credentials. On EC2 use environment variables or AWS Secrets
Manager, and restrict the RDS security group so only the EC2 security group can
reach the database port.
"""

from __future__ import annotations

import datetime
import logging
import os
import pathlib

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    desc,
    func,
    select,
)

log = logging.getLogger(__name__)

_SQLITE_FILE = pathlib.Path(os.environ.get("LOG_DB_DIR", ".")).resolve() / "inference_logs.db"
DB_URL = os.environ.get("DB_URL") or f"sqlite:///{_SQLITE_FILE}"

metadata = MetaData()

#: One row per inference. The first block of columns is the set the project spec
#: asks for; the business columns support the use-case lens in ``business.py``.
inference_log = Table(
    "inference_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(120), nullable=False),
    Column("ts", DateTime, nullable=False),
    Column("task_type", String(32), nullable=False),
    Column("model_family", String(48), nullable=False),
    Column("model_name", String(96), nullable=False),
    Column("input_chars", Integer),
    Column("input_tokens", Integer),
    Column("predicted_label", String(64)),
    Column("confidence", Float),
    Column("entity_count", Integer),
    Column("summary_length", Integer),
    Column("latency_ms", Float),
    Column("error_flag", Boolean, nullable=False),
    Column("error_message", String(512)),
    Column("business_use_case", String(64)),
    Column("business_label", String(64)),
    Column("business_severity", String(16)),
)

_engine = None


def engine():
    """Create the engine and table on first use. Raises if the DB is unreachable."""
    global _engine
    if _engine is None:
        eng = create_engine(DB_URL, pool_pre_ping=True, future=True)
        metadata.create_all(eng)
        _engine = eng
    return _engine


def backend() -> str:
    """Backend name for the UI, e.g. 'postgresql', 'mysql' or 'sqlite'."""
    return DB_URL.split("://", 1)[0].split("+", 1)[0]


def is_remote() -> bool:
    """True when logging to a real RDS instance rather than the SQLite fallback."""
    return not DB_URL.startswith("sqlite")


def target() -> str:
    """Redacted description of the log destination, safe to show in the UI."""
    if not is_remote():
        return f"sqlite: {_SQLITE_FILE.name}"
    tail = DB_URL.rsplit("@", 1)[-1]
    return f"{backend()}: {tail}"


def health() -> tuple[bool, str]:
    """(ok, message) -- used by the sidebar status panel."""
    try:
        with engine().connect() as conn:
            conn.execute(select(func.count()).select_from(inference_log))
        return True, target()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)[:200]


def log_inference(**fields) -> None:
    """Insert one row. Logging must never break a prediction, so errors are swallowed."""
    fields.setdefault("username", "anonymous")
    fields.setdefault("error_flag", False)
    fields["ts"] = datetime.datetime.utcnow()
    if fields.get("error_message"):
        fields["error_message"] = str(fields["error_message"])[:512]
    if fields.get("predicted_label"):
        fields["predicted_label"] = str(fields["predicted_label"])[:64]
    try:
        with engine().begin() as conn:
            conn.execute(inference_log.insert().values(**fields))
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not write inference log: %s", exc)


def recent(limit: int = 25) -> list[dict]:
    """Most recent rows, newest first. Returns [] if the database is unreachable."""
    try:
        with engine().connect() as conn:
            rows = (
                conn.execute(
                    select(inference_log).order_by(desc(inference_log.c.id)).limit(limit)
                )
                .mappings()
                .all()
            )
        return [dict(row) for row in rows]
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read inference log: %s", exc)
        return []


def stats() -> dict:
    """Aggregate counters for the activity panel. Returns {} if unavailable."""
    try:
        with engine().connect() as conn:
            total = conn.execute(select(func.count()).select_from(inference_log)).scalar_one()
            errors = conn.execute(
                select(func.count())
                .select_from(inference_log)
                .where(inference_log.c.error_flag.is_(True))
            ).scalar_one()
            by_task = conn.execute(
                select(inference_log.c.task_type, func.count()).group_by(
                    inference_log.c.task_type
                )
            ).all()
            mean_latency = conn.execute(select(func.avg(inference_log.c.latency_ms))).scalar()
        return {
            "total": int(total),
            "errors": int(errors),
            "by_task": {str(k): int(v) for k, v in by_task},
            "mean_latency_ms": round(float(mean_latency), 1) if mean_latency else None,
        }
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not read inference stats: %s", exc)
        return {}
