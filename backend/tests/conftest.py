"""Point the app at a throwaway SQLite DB and temp folders before anything imports app.config."""

import os
import tempfile
from pathlib import Path

_tmp = Path(tempfile.mkdtemp(prefix="securesight-tests-"))
os.environ.update(
    DEBUG="true",
    REQUIRE_AUTH="true",
    JWT_SECRET="0123456789abcdef" * 4,
    DATABASE_URL=f"sqlite+aiosqlite:///{(_tmp / 'test.db').as_posix()}",
    UPLOAD_DIR=str(_tmp / "uploads"),
    OUTPUT_DIR=str(_tmp / "outputs"),
)
