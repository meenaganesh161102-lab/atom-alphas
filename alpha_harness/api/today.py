"""Today: what you have, and what you are about to waste.

One endpoint behind the first screen a consultant sees: simulations left today, what the
account can do, and what is left in the assistant's budget. It also drives the onboarding
flow, which is linear on purpose — sign in, add a key, start. ``/run`` is the Dashboard's one
click: a focused run of today's simulations, now.

The true daily simulation limit reaches us only in the response headers of a simulation
POST, so the figure starts as the configured allowance minus today's runs and is replaced
by the platform's own number once the first batch comes back. ``exact`` says which one you
are looking at.
"""

from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..brain.errors import BrainError, BrainNotFound
from ..brain.filters import PLATFORM_TZ
from ..brain.platform import (
    DAILY_SIMULATIONS,
    INSTRUMENT_TYPE,
    MULTI_SIMULATION_SIZE,
    PYRAMID_MIN_ALPHAS,
    REGION_AGNOSTIC_REGION,
)
from ..catalog.pyramids import pyramid_grid
from ..catalog.queries import scope_label
from ..catalog.sync import STARTER
from ..db.models import SyncStatus, utcnow
from ..labs import atom_hunter
from ..labs.launch import (
    AddedTask,
    SearchRequest,
    account_operators,
    add_study,
    choices,
    legal_choices,
    neutralizations_for,
)
from ..labs.params import POWER_POOL_SAMPLER, PowerPoolParams
from ..llm.budget import seconds_until_reset
from ..schemas import EngineStatus, Out, SyncRunRow
from ..vault import yields
from .deps import State, refuse
from .lab_tasks import queue_tasks
from .llm import LLMBudget
from .power_pool_lab import PowerPoolRequest, _plan as plan_power_pool
from .search_lab import search_task_args
from .tools import FieldsRequest, fields_task_args

router = APIRouter(prefix="/api/today", tags=["today"])


class You(Out):
    signed_in: bool
    email: str | None
    user_id: str | None
    full_name: str | None
    permissions: list[str]
    can_run_ten_at_once: bool
    verification_url: str | None


class TodaySimulations(Out):
    limit: int
    used: int
    remaining: int
    queued: int
    unspoken: int
    exact: bool
    resets_in_seconds: int
    resets_at: str
    engine: EngineStatus
    headline: str


class Assistant(Out):
    keys: int
    enabled_keys: int
    requests_remaining_today: int
    budget: list[LLMBudget]
    resets_in_seconds: int | None
    headline: str


class CatalogReadiness(Out):
    scope: str
    synced: bool
    fields: int
    running: SyncRunRow | None
    any_synced: bool


class Today(Out):
    step: Literal["sign-in", "add-key", "ready"]
    you: You
    simulations: TodaySimulations
    assistant: Assistant
    catalog: CatalogReadiness


class BarSimulations(Out):
    remaining: int
    limit: int
    exact: bool
    queued: int


class Bar(Out):
    signed_in: bool
    full_name: str | None
    expires_in_seconds: int | None
    simulations: BarSimulations
    resets_in_seconds: int


DEFAULT_RUN = 500


class TodayRunRequest(BaseModel):
    simulations: int = Field(default=DEFAULT_RUN, ge=1)


class TodayRun(Out):
    tasks: list[AddedTask]
    simulations: int
    notes: list[str]


@router.get("")
async def today(
    state: State,
    region: str = "USA",
    delay: int = 1,
    universe: str = "TOP3000",
    instrument_type: Annotated[str, Query(alias="instrumentType")] = INSTRUMENT_TYPE,
) -> Today:
    """Everything the first screen needs, in one call."""
    session = state.auth.session
    stored_email = await state.auth.stored_email()
    keys = await state.llm.keys.list_keys()
    enabled_keys = [k for k in keys if k.enabled]

    if not session.authenticated:
        step = "sign-in"
    elif not enabled_keys:
        step = "add-key"
    else:
        step = "ready"

    return Today.model_validate(
        {
            "step": step,
            "you": await _you(state, session, stored_email),
            "simulations": await simulations_today(state),
            "assistant": await _assistant(state, keys, enabled_keys),
            "catalog": await _catalog(state, instrument_type, region, delay, universe),
        }
    )


@router.get("/bar")
async def bar(state: State) -> Bar:
    """The top bar: session time left, simulations left, and the reset countdown.

    Kept apart from ``/api/today`` because it is polled on every screen, and the key and
    catalog lookups that page needs have no business running every thirty seconds.
    """
    session = state.auth.session
    sims = await simulations_today(state)
    return Bar.model_validate(
        {
            "signedIn": session.authenticated,
            "fullName": session.full_name,
            "expiresInSeconds": session.expires_in_seconds,
            "simulations": {k: sims[k] for k in ("remaining", "limit", "exact", "queued")},
            "resetsInSeconds": sims["resetsInSeconds"],
        }
    )


@router.post("/run", status_code=201)
async def run_today(body: TodayRunRequest, state: State) -> TodayRun:
    """Run some of today's unclaimed simulations now, with nothing to choose.

    Half goes to a Fields Sampler swapping the fields of the best Top pick, which builds on
    what already held up; half to Search Lab over the pyramids not yet formulated this
    quarter, so the day does not only clone what exists. Either takes the whole run when the
    other has nothing to do. Every task is planned before any is added.
    """
    left = (await simulations_today(state))["unspoken"]
    if left < 1:
        raise refuse(409, "nothing_left", "Today's simulations are already running or queued.")
    budget = min(left, body.simulations)
    notes: list[str] = []
    if budget < body.simulations:
        notes.append(f"Only {left:,} of today's simulations are unclaimed, so {budget:,} run.")

    market = STARTER
    open_candidates: list[str] = []
    try:
        grid = await pyramid_grid(state.endpoints, state.catalog)
    except BrainError as exc:
        notes.append(f"BRAIN's pyramids could not be read, using Vault/Catalog ranking instead: {exc}")
    else:
        rows = await state.catalog.query(
            "SELECT DISTINCT dataset_id, category_id FROM data_field "
            "WHERE region = ? AND delay = ? AND dataset_id IS NOT NULL",
            [market.region, market.delay],
        )
        open_candidates = _open_datasets(grid["cells"], rows, market.region, market.delay)

    top_datasets = await atom_hunter.rank_atom_datasets(
        state.catalog,
        market.region,
        market.delay,
        open_candidates=open_candidates,
        limit=6,
    )
    if not top_datasets:
        notes.append(f"No synced {market.region} D{market.delay} dataset is downloaded yet.")

    slots = int(state.engine.slots)
    operators = await account_operators(state, refresh=False)
    neuts = await neutralizations_for(state, market.region, market.delay)
    schema = await state.metadata.cached_settings_schema()
    univs = (
        [str(u) for u in choices(legal_choices(schema, market.region, market.delay), "universe")]
        if schema
        else [market.universe]
    ) or [market.universe]
    rescues = await atom_hunter.vault_rescue_requests(
        state.catalog, operators, market.region, market.delay, univs, neuts, limit=min(40, budget)
    )

    planned: list[dict[str, Any]] = []
    runnable = await state.llm.runnable()
    if runnable and top_datasets and budget >= 2 * MULTI_SIMULATION_SIZE:
        llm_share = budget - budget // 2
        llm_req = PowerPoolRequest(
            region=market.region,
            delay=market.delay,
            universe=market.universe,
            universes=[u for u in ("TOP3000", "TOP2000", "TOP1000", "TOP500") if u in univs] or [market.universe],
            neutralizations=neuts[:6],
            dataset_ids=top_datasets[:4],
            simulations=llm_share,
            cores=max(1, slots // 2),
        )
        llm_plan = await plan_power_pool(llm_req, state)
        if not llm_plan["problems"]:
            planned.append(
                {
                    "sampler": POWER_POOL_SAMPLER,
                    "params": PowerPoolParams(
                        region=market.region,
                        delay=market.delay,
                        universe=market.universe,
                        universes=llm_plan["universes"],
                        neutralizations=llm_plan["neutralizations"],
                        dataset_ids=top_datasets[:4],
                        model=llm_plan["model"],
                        only_model=False,
                        hypothesis="",
                        favour_operators=llm_plan["favourOperators"],
                        cores=max(1, slots // 2),
                        llm={"calls": 0},
                    ),
                    "simulations": llm_share,
                    "batch_size": max(1, slots // 2) * MULTI_SIMULATION_SIZE,
                    "template_source": "# ATOM AI Lab focused hunt over top Single-Dataset candidates.",
                    "seeds": atom_hunter.rescue_trials(rescues) if rescues else None,
                }
            )
            if rescues:
                notes.append(f"Queued {len(rescues)} near-miss rescues from your Vault.")
            rescues = []

    rest = budget - sum(int(p["simulations"]) for p in planned)
    if top_datasets and rest > 0:
        search_req = SearchRequest(
            region=market.region,
            delay=market.delay,
            universe=market.universe,
            dataset_ids=top_datasets,
            neutralizations=neuts,
            decays=[0, 3, 5, 10],
            cores=max(1, slots // 2) if planned else slots,
            simulations=rest,
        )
        try:
            args = await search_task_args(search_req, state)
            if rescues:
                args["seeds"] = atom_hunter.rescue_trials(rescues)
                notes.append(f"Queued {len(rescues)} near-miss rescues from your Vault.")
            planned.append(args)
        except HTTPException as exc:
            notes.append(f"Search Lab could not run: {_why(exc)}")
    if not planned:
        raise refuse(422, "nothing_to_run", " ".join(notes))
    total = sum(int(p["simulations"]) for p in planned)
    notes.append(f"Focused on top Single-Dataset targets: {', '.join(top_datasets)}.")
    if total < budget:
        notes.append(f"{total:,} of the {budget:,} simulations asked for can run.")

    added: list[AddedTask] = []
    for args in planned:
        try:
            added.append(await add_study(state, now=utcnow(), **args))
        except Exception as exc:
            raise refuse(
                500,
                "run_incomplete",
                f"Added {len(added)} of {len(planned)} tasks and started none ({exc}). Run or "
                "remove them in Tasks.",
            ) from exc
    await queue_tasks(state, [task.id for task in added])
    return TodayRun(tasks=added, simulations=total, notes=notes)


class AtomHuntRequest(BaseModel):
    region: str = "USA"
    delay: int = 1
    universe: str = "TOP3000"
    simulations: int = Field(default=600, ge=10, le=5000)
    cores: int = Field(default=8, ge=1, le=8)


@router.post("/atom-hunt", status_code=201)
async def atom_hunt(body: AtomHuntRequest, state: State) -> TodayRun:
    """Launch a focused ATOM Single-Dataset hunt in any synced region."""
    left = (await simulations_today(state))["unspoken"]
    if left < 1:
        raise refuse(409, "nothing_left", "Today's simulations are already running or queued.")
    budget = min(left, body.simulations)
    top_datasets = await atom_hunter.rank_atom_datasets(
        state.catalog, body.region, body.delay, limit=6
    )
    if not top_datasets:
        raise refuse(
            422,
            "not_synced",
            f"No {body.region} D{body.delay} dataset is downloaded. Sync it in Data first.",
        )
    operators = await account_operators(state, refresh=False)
    neuts = await neutralizations_for(state, body.region, body.delay)
    schema = await state.metadata.cached_settings_schema()
    univs = (
        [str(u) for u in choices(legal_choices(schema, body.region, body.delay), "universe")]
        if schema
        else [body.universe]
    ) or [body.universe]
    rescues = await atom_hunter.vault_rescue_requests(
        state.catalog, operators, body.region, body.delay, univs, neuts, limit=min(40, budget)
    )
    search_req = SearchRequest(
        region=body.region,
        delay=body.delay,
        universe=body.universe if body.universe in univs else univs[0],
        dataset_ids=top_datasets,
        neutralizations=neuts,
        decays=[0, 3, 5, 10],
        cores=min(body.cores, int(state.engine.slots)),
        simulations=budget,
    )
    args = await search_task_args(search_req, state)
    if rescues:
        args["seeds"] = atom_hunter.rescue_trials(rescues)
    task = await add_study(state, now=utcnow(), **args)
    await queue_tasks(state, [task.id])
    notes = [f"Hunting top {body.region} D{body.delay} ATOM datasets: {', '.join(top_datasets)}."]
    if rescues:
        notes.append(f"Seeded {len(rescues)} near-miss rescues first.")
    return TodayRun(tasks=[task], simulations=budget, notes=notes)


def _open_datasets(
    cells: list[dict[str, Any]], rows: list[dict[str, Any]], region: str, delay: int
) -> list[str]:
    """The market's synced datasets in pyramids not yet formulated, highest multiplier first."""
    open_cells = sorted(
        (
            c
            for c in cells
            if c["region"] == region
            and c["delay"] == delay
            and c["synced"]
            and c["alphaCount"] < PYRAMID_MIN_ALPHAS
        ),
        key=lambda c: -(c["multiplier"] or 0),
    )
    rank = {c["categoryId"]: i for i, c in enumerate(open_cells)}
    held = sorted(
        (rank[r["category_id"]], str(r["dataset_id"])) for r in rows if r["category_id"] in rank
    )
    return list(dict.fromkeys(dataset for _, dataset in held))


def _why(exc: HTTPException) -> str:
    """The sentence :func:`refuse` put in an error."""
    detail: Any = exc.detail
    return (
        str(detail["message"]) if isinstance(detail, dict) and "message" in detail else str(detail)
    )


async def _catalog(
    state: State, instrument_type: str, region: str, delay: int, universe: str
) -> dict[str, Any]:
    """Whether this market has been downloaded, and how far along if it is downloading.

    Every lab that spends the allowance needs a synced scope, so the first screen can say
    so and offer the download rather than show a disabled button with no explanation.
    """
    from ..catalog.sync import serialise_run

    try:
        synced = await state.queries.synced_tuples()
    except Exception:  # noqa: BLE001
        synced = []

    match = next(
        (
            row
            for row in synced
            if row["region"] == region
            and int(row["delay"]) == delay
            and row["universe"] == universe
            and row["instrument_type"] == instrument_type
        ),
        None,
    )

    running = next(
        (r for r in await state.sync.runs(limit=10) if r.status == SyncStatus.RUNNING), None
    )

    return {
        "scope": scope_label(instrument_type, region, delay, universe),
        "synced": match is not None,
        "fields": int(match["fields"]) if match else 0,
        "running": serialise_run(running) if running else None,
        "anySynced": bool(synced),
    }


async def _you(state: State, session: Any, stored_email: str | None) -> dict[str, Any]:
    granted = list(session.permissions or [])
    full_name = session.full_name
    if not full_name and session.authenticated:
        await state.auth.get_user_profile()
        full_name = session.full_name
    if not full_name and stored_email:
        full_name = stored_email.split("@")[0].replace(".", " ").title()

    return {
        "signedIn": session.authenticated,
        "email": stored_email,
        "userId": session.user_id,
        "fullName": full_name or session.user_id,
        "permissions": granted,
        "canRunTenAtOnce": "MULTI_SIMULATION" in granted,
        "verificationUrl": session.verification_url,
    }


async def simulations_today(state: State) -> dict[str, Any]:
    allowance = DAILY_SIMULATIONS
    used = await state.tracker.used_today()
    snapshot = await state.tracker.latest_quota()

    exact = False
    limit, remaining = allowance, max(0, allowance - used)
    if snapshot is not None and snapshot.remaining is not None:
        observed = snapshot.observed_at
        if observed and _same_platform_day(observed):
            exact = True
            limit = snapshot.limit_total or allowance
            remaining = snapshot.remaining

    resets_in = seconds_until_reset(tz=PLATFORM_TZ)
    engine = await state.engine.status()
    queued = int(engine.get("queuedTotal") or 0)
    unspoken = max(0, remaining - queued)

    return {
        "limit": limit,
        "used": used if not exact else max(0, limit - remaining),
        "remaining": remaining,
        "queued": queued,
        "unspoken": unspoken,
        "exact": exact,
        "resetsInSeconds": round(resets_in),
        "resetsAt": "midnight US Eastern",
        "engine": engine,
        "headline": _headline(remaining, limit, queued),
    }


def _headline(remaining: int, limit: int, queued: int = 0) -> str:
    """The sentence at the top of the Dashboard.

    Names what is still unused while there is some, and stops nagging once the day is
    claimed. No clock in it — the reset countdown is shown on its own.
    """
    if limit <= 0:
        return "No simulations available today."
    if remaining <= 0:
        return "You have used every simulation today. Nothing was wasted."

    unspoken = max(0, remaining - queued)
    if unspoken <= 0:
        return "Every simulation left today is queued. Nothing is going to waste."

    share = unspoken / limit
    tail = f" {queued:,} more are already queued." if queued else ""
    if share > 0.9:
        return (
            f"{unspoken:,} simulations are unused today. They cannot be saved for tomorrow.{tail}"
        )
    if share > 0.5:
        return f"{unspoken:,} simulations left today.{tail}"
    return f"{unspoken:,} left of {limit:,}. Good day so far.{tail}"


def _same_platform_day(moment: datetime) -> bool:
    from datetime import UTC

    now = datetime.now(UTC).astimezone(PLATFORM_TZ)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(PLATFORM_TZ).date() == now.date()


async def _assistant(state: State, keys: list[Any], enabled: list[Any]) -> dict[str, Any]:
    """The Google AI Studio side: also a daily budget, also wasted if unused.

    Reported per key as well as in total, because the whole reason to add a second
    account is that the allowance is per account and simply doubles.
    """
    budget = []
    remaining_total = 0
    if enabled:
        status = await state.llm.keys.status(state.llm.registry)
        budget = status["budget"]
        remaining_total = sum(b["remainingToday"] for b in budget)

    return {
        "keys": len(keys),
        "enabledKeys": len(enabled),
        "requestsRemainingToday": remaining_total,
        "budget": budget,
        "resetsInSeconds": min((b["resetInSeconds"] for b in budget), default=None),
        "headline": _assistant_headline(len(enabled), len(budget), remaining_total),
    }


def _assistant_headline(enabled: int, models: int, remaining: int) -> str:
    if enabled == 0:
        return (
            "No assistant key yet. It is free, takes a minute, and it is what explains "
            "the data to you in plain English."
        )
    if models == 0:
        return (
            "The assistant has a key but no model. Set one up in LLM Integration, with the "
            "limits your provider shows you."
        )
    if remaining <= 0:
        return (
            "The assistant has used its requests for today. Each model's allowance comes back "
            "at midnight in its own reset time zone."
        )
    plural = "" if enabled == 1 else "s"
    return f"{remaining:,} assistant requests left today across {enabled} key{plural}."


if __name__ == "__main__":
    import sys

    def cell(category: str, multiplier: float, **extra: Any) -> dict[str, Any]:
        found = {"categoryId": category, "region": "USA", "delay": 1, "multiplier": multiplier}
        return found | {"alphaCount": 0, "synced": True} | extra

    cells = [
        cell("pv", 1.2),
        cell("analyst", 1.5),
        cell("news", 2.0, alphaCount=PYRAMID_MIN_ALPHAS),
        cell("model", 3.0, synced=False),
        cell("other", 2.5, region="EUR"),
    ]
    rows = [
        {"dataset_id": dataset, "category_id": category}
        for dataset, category in [
            ("pv1", "pv"),
            ("analyst4", "analyst"),
            ("news12", "news"),
            ("model16", "model"),
            ("other1", "other"),
        ]
    ]
    checks = {
        "only open, synced pyramids of the market, richest first": _open_datasets(
            cells, rows, "USA", 1
        )
        == ["analyst4", "pv1"],
        "another delay has none of them": _open_datasets(cells, rows, "USA", 0) == [],
    }
    if failed := [name for name, ok in checks.items() if not ok]:
        raise SystemExit(f"today self-check failed: {'; '.join(failed)}")
    sys.stdout.write(f"{len(checks)} cases as expected\n")
