"""Super Alpha Lab: one form, one task of SuperAlphas from your own submitted Alphas."""

from typing import Literal

from fastapi import APIRouter
from pydantic import Field

from ..brain.platform import (
    MULTI_SIMULATION_SIZE,
    REGION_AGNOSTIC_REGION,
    SIMULATION_SLOTS,
    SUPER_ALPHA_MIN_SELECTION,
    SUPER_ALPHA_SLOTS,
)
from ..db.models import utcnow
from ..labs import super_alpha
from ..labs.launch import AddedTask, account_operators, add_study
from ..labs.params import SUPER_LAB, SuperParams
from ..schemas import Out
from .deps import State, refuse

router = APIRouter(prefix="/api/super-lab", tags=["super-lab"])


class Recipe(Out):
    name: str = Field(min_length=1, max_length=120)
    code: str = Field(min_length=1, max_length=8000)


class SuperTask(Out):
    region: str
    delay: int
    universe: str
    neutralization: str
    selection_limit: int = Field(default=30, ge=SUPER_ALPHA_MIN_SELECTION, le=200)
    activation: Literal["IS", "OS", "BOTH"] = "BOTH"
    cores: int = Field(default=SUPER_ALPHA_SLOTS, ge=1, le=SIMULATION_SLOTS)
    run: bool = False
    selections: list[Recipe] | None = Field(default=None, max_length=50)
    combos: list[Recipe] | None = Field(default=None, max_length=50)

    def chosen(
        self, combos: list[super_alpha.Recipe]
    ) -> tuple[list[super_alpha.Recipe], list[super_alpha.Recipe]]:
        """The selections and combos to cross, as the lab's own recipes; ``combos`` are the
        built-in ones as this account runs them."""
        picked = [
            [super_alpha.Recipe(r.name.strip(), r.code.strip()) for r in given]
            if given is not None
            else default
            for given, default in (
                (self.selections, super_alpha.selections(self.selection_limit)),
                (self.combos, combos),
            )
        ]
        return picked[0], picked[1]


class SuperPlan(Out):
    selections: list[Recipe]
    combos: list[Recipe]
    decays: list[int]
    truncation: float
    simulations: int


def _activations(choice: str) -> list[str]:
    return ["IS", "OS"] if choice == "BOTH" else [choice]


@router.post("/plan")
async def plan(body: SuperTask, state: State) -> SuperPlan:
    """What a task with these settings would run, without running anything. Lists the
    built-in selections and combos whatever was chosen, so a screen can offer them all."""
    activations = _activations(body.activation)
    combos = super_alpha.combos_for(await account_operators(state, refresh=False))
    chosen = body.chosen(combos)
    return SuperPlan(
        selections=[
            Recipe(name=r.name, code=r.code) for r in super_alpha.selections(body.selection_limit)
        ],
        combos=[Recipe(name=r.name, code=r.code) for r in combos],
        decays=list(super_alpha.DECAYS),
        truncation=super_alpha.TRUNCATION,
        simulations=len(chosen[0]) * len(chosen[1]) * len(super_alpha.DECAYS) * len(activations),
    )


@router.post("/tasks", status_code=201)
async def add_task(body: SuperTask, state: State) -> AddedTask:
    """ATOM Alphas runs Single-Dataset Regular Alphas only."""
    raise refuse(
        422,
        "super_lab_disabled",
        "ATOM Alphas supports Single-Dataset Regular Alphas only (SuperAlpha Lab is disabled).",
    )
