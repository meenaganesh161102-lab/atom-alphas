"""SQLite ORM tables for ATOM Alphas tasks, trials, and verified passing Alphas."""

from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from alpha_harness.db.models import Base, utcnow


class AtomTask(Base):
    """One ATOM Alpha research task (AI Discovery, Sweep Search, or Manual Batch)."""

    __tablename__ = "atom_task"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    task_key: Mapped[str] = mapped_column(String(80), unique=True, nullable=False)
    mode: Mapped[str] = mapped_column(String(24), nullable=False, default="ai")  # ai | sweep | manual
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="RUNNING", index=True)
    region: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    delay: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    cores: Mapped[int] = mapped_column(Integer, nullable=False, default=8)
    max_simulations: Mapped[int] = mapped_column(Integer, nullable=False, default=500)
    params: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    llm_state: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    calls: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class AtomTrial(Base):
    """One candidate Atom Alpha inside an AtomTask."""

    __tablename__ = "atom_trial"
    __table_args__ = (
        UniqueConstraint("task_id", "number", name="uq_atom_trial_task_num"),
        Index("ix_atom_trial_task_state", "task_id", "state"),
        Index("ix_atom_trial_verdict", "verdict_tier"),
        Index("ix_atom_trial_sim_record", "simulation_record_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("atom_task.id", ondelete="CASCADE"), nullable=False
    )
    number: Mapped[int] = mapped_column(Integer, nullable=False)
    dataset_id: Mapped[str] = mapped_column(String(120), nullable=False)
    model_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    expression: Mapped[str] = mapped_column(Text, nullable=False)
    settings: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    # QUEUED_OFFLINE | REJECTED_OFFLINE | IN_ENGINE | COMPLETE | FAIL
    state: Mapped[str] = mapped_column(String(32), nullable=False, default="QUEUED_OFFLINE")
    # PENDING | CHECKING | PASSED | FAILED
    verdict_tier: Mapped[str] = mapped_column(String(24), nullable=False, default="PENDING")
    verdict_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_single_dataset: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    simulation_record_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    alpha_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    region: Mapped[str] = mapped_column(String(16), nullable=False)
    delay: Mapped[int] = mapped_column(Integer, nullable=False)
    universe: Mapped[str | None] = mapped_column(String(48), nullable=True)
    sharpe: Mapped[float | None] = mapped_column(Float, nullable=True)
    sharpe_2y: Mapped[float | None] = mapped_column(Float, nullable=True)
    fitness: Mapped[float | None] = mapped_column(Float, nullable=True)
    turnover: Mapped[float | None] = mapped_column(Float, nullable=True)
    returns: Mapped[float | None] = mapped_column(Float, nullable=True)
    drawdown: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_weight: Mapped[float | None] = mapped_column(Float, nullable=True)
    self_corr: Mapped[float | None] = mapped_column(Float, nullable=True)
    prod_corr: Mapped[float | None] = mapped_column(Float, nullable=True)
    checks: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    classifications: Mapped[list[Any]] = mapped_column(JSON, nullable=False, default=list)
    submitted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    polish_of: Mapped[int | None] = mapped_column(Integer, nullable=True)
    polish_done: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
