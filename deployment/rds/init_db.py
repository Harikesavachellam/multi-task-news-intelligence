"""Create and verify the RDS inference-logging table (spec section 7.1).

Run once after the RDS instance is up, from the EC2 box -- the database is
not publicly accessible, so this cannot be run from a laptop:

    set -a; . /etc/news-intelligence.env; set +a
    python deployment/rds/init_db.py --check

Or explicitly:

    export DB_URL='postgresql+psycopg2://USER:PASS@HOST:5432/newsintel'
    python deployment/rds/init_db.py --check

The variable is DB_URL, not DATABASE_URL. That is what
news-intelligence-app/src/db.py reads, and it is the whole point of the
is_remote() check below: with the wrong name set, db.py silently resolves to
its local SQLite file and the app logs nothing to RDS while looking
perfectly healthy.

It reuses the application's own table definition rather than re-declaring
the columns. A second definition here would be a second source of truth,
and the first schema change would leave them disagreeing silently.

Credentials are read from the environment, never passed on the command
line: anything in argv is visible to every user on the box through `ps`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# The app is a sibling of this folder, not an installed package.
APP_DIR = Path(__file__).resolve().parents[2] / "news-intelligence-app"
sys.path.insert(0, str(APP_DIR))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="also run a test insert and read it back")
    args = parser.parse_args(argv)

    url = os.getenv("DB_URL")
    if not url:
        print(
            "DB_URL is not set. Example:\n"
            "  export DB_URL="
            "'postgresql+psycopg2://user:pass@host:5432/newsintel'",
            file=sys.stderr,
        )
        return 2

    # Never print the URL itself -- it carries the password.
    print(f"Connecting to {url.split('@')[-1]}")

    try:
        from src import db
    except ImportError as exc:
        print(f"Could not import the app's db module from {APP_DIR}: {exc}",
              file=sys.stderr)
        return 1

    if not db.is_remote():
        print(
            "The app resolved to its SQLite fallback, not RDS. DB_URL was "
            "set in this process but src/db.py did not pick it up -- it "
            "reads the variable at import time, so check it is exported "
            "(not just assigned) in the same shell.",
            file=sys.stderr,
        )
        return 1

    # engine() creates the table on first use via metadata.create_all, so
    # this single call both connects and provisions.
    try:
        db.engine()
    except Exception as exc:                          # noqa: BLE001
        print(f"Could not connect or create the table: {exc}", file=sys.stderr)
        return 1

    ok, message = db.health()
    if not ok:
        print(f"Health check failed: {message}", file=sys.stderr)
        return 1
    print(f"Table ready: inference_log  ({message})")

    if args.check:
        # log_inference swallows its own exceptions by design -- a logging
        # outage must never break a prediction in the app -- so the only
        # way to confirm the write landed is to read it back.
        before = len(db.recent(limit=50))
        db.log_inference(
            username="deployment-check",
            task_type="Classification",
            model_family="From-Scratch ML",
            model_name="init_db smoke test",
            input_chars=0,
            predicted_label="n/a",
            latency_ms=0,
        )
        after = db.recent(limit=50)
        if len(after) > before or (after and after[0].get("model_name")
                                   == "init_db smoke test"):
            print("Insert and read-back succeeded.")
        else:
            print("The test row did not come back. Check INSERT permissions "
                  "for this database user.", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
