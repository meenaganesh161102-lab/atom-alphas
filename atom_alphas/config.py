"""Paths and runtime configuration for ATOM Alphas (isolated from Alpha Harness)."""

import os
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path.home().joinpath(".atom-alphas").resolve()
HARNESS_DATA_DIR = Path.home().joinpath(".alpha-harness").resolve()
PRIVATE_DIR_MODE = 0o777 if os.name == "nt" else 0o700
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8010


@dataclass(frozen=True, slots=True)
class AtomSettings:
    """Isolated on-disk storage for ATOM Alphas."""

    data_dir: Path = DATA_DIR
    harness_dir: Path = HARNESS_DATA_DIR

    @property
    def sqlite_path(self) -> Path:
        return self.data_dir / "atom.db"

    @property
    def duckdb_path(self) -> Path:
        return self.data_dir / "atom.duckdb"

    @property
    def key_path(self) -> Path:
        return self.data_dir / "key"

    @property
    def log_path(self) -> Path:
        return self.data_dir / "atom.log"

    def ensure_data_dir(self) -> None:
        self.data_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
