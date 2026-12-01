"""Jobs, GPU placement, and deterministic advancement of simulated time."""

from collections import Counter, deque
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .packing import choose_launch_capacity
from .provider import NODE_TYPES, CapacityUnavailable, FakeProvider
from .reservations import NodeForecast, SlotReservation, choose_reservation, may_backfill
from .store import StateStore


JOB_GPU_COUNTS = {1, 2, 4, 8}
PRIORITY = {"high": 0, "normal": 1, "low": 2}
TERMINAL_JOBS = {"succeeded", "failed", "cancelled"}
LIVE_NODES = {"booting", "ready"}
MAX_NODES = 10
RETRY_SECONDS = 60
DEFAULT_IDLE_SECONDS = 5 * 60


class IdempotencyConflict(ValueError):
    """The client key already identifies a different submission."""


class JobStateConflict(ValueError):
    """The job cannot transition from its current state."""


@dataclass(slots=True)
class Job:
    id: str
    client_key: str
    team: str
    gpus: int
    estimated_seconds: int
    priority: str
    submitted_at: int
    actual_seconds: int | None = None
    simulated_outcome: str = "succeeded"
    status: str = "queued"
    node_id: str | None = None
    started_at: int | None = None
    due_at: int | None = None
    ended_at: int | None = None


NODE_MINIMUM_BILL_SECONDS = 10 * 60
# Snapshots from before launch-time pricing used this fixed tariff.
_LEGACY_NODE_BILLING = {"gpu-s": (1, 100), "gpu-m": (4, 450), "gpu-l": (8, 850)}


@dataclass(slots=True)
class Node:
    id: str
    node_type: str
    launched_at: int
    event_at: int
    will_fail: bool
    gpus: int
    hourly_rate_cents: int
    minimum_bill_seconds: int
    status: str = "booting"
    idle_since: int | None = None
    ended_at: int | None = None

    @classmethod
    def from_record(cls, record: dict) -> "Node":
        if "hourly_rate_cents" in record:
            return cls(**record)
        gpus, hourly_rate_cents = _LEGACY_NODE_BILLING[record["node_type"]]
        return cls(gpus=gpus, hourly_rate_cents=hourly_rate_cents, minimum_bill_seconds=600, **record)


@dataclass(slots=True)
class _State:
    now: int
    idle_seconds: int
    provider: dict
    scheduling_policy: str = "existing"
    isolate_teams: bool = False
    aging_seconds: int | None = None
    queue_sizing: bool = False
    reserved_backfill: bool = False
    node_teams: dict[str, str] = field(default_factory=dict)
    launch_attempts: int = 0
    retry_at: int | None = None
    jobs: dict[str, Job] = field(default_factory=dict)
    nodes: dict[str, Node] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: dict) -> "_State":
        return cls(
            now=record["now"],
            idle_seconds=record["idle_seconds"],
            provider=record["provider"],
            scheduling_policy=record.get("scheduling_policy", "existing"),
            isolate_teams=record.get("isolate_teams", False),
            aging_seconds=record.get("aging_seconds"),
            queue_sizing=record.get("queue_sizing", False),
            reserved_backfill=record.get("reserved_backfill", False),
            node_teams=record.get("node_teams", {}),
            launch_attempts=record["launch_attempts"],
            retry_at=record["retry_at"],
            jobs={key: Job(**job) for key, job in record["jobs"].items()},
            nodes={key: Node.from_record(node) for key, node in record["nodes"].items()},
        )


def _nonnegative_seconds(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


class Broker:
    """Serialize each mutation and persist every simulated event in its state."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        provider: FakeProvider | None = None,
        idle_seconds: int | None = None,
        start_at: int | None = None,
        isolate_teams: bool | None = None,
        aging_seconds: int | None = None,
        queue_sizing: bool | None = None,
        reserved_backfill: bool | None = None,
        scheduling_policy: str | None = None,
    ):
        initial_time = 0 if start_at is None else start_at
        idle = DEFAULT_IDLE_SECONDS if idle_seconds is None else idle_seconds
        _nonnegative_seconds(initial_time, "start_at")
        _nonnegative_seconds(idle, "idle_seconds")
        flags = {
            "isolate_teams": isolate_teams,
            "queue_sizing": queue_sizing,
            "reserved_backfill": reserved_backfill,
        }
        for name, flag in flags.items():
            if flag is not None and type(flag) is not bool:
                raise ValueError(f"{name} must be a boolean")
        if aging_seconds is not None and (type(aging_seconds) is not int or aging_seconds <= 0):
            raise ValueError("aging_seconds must be a positive integer")
        if scheduling_policy is not None and scheduling_policy not in ("existing", "balanced", "latency-first"):
            raise ValueError("scheduling_policy must be existing, balanced, or latency-first")
        initial = _State(
            initial_time, idle, asdict(provider or FakeProvider()),
            aging_seconds=aging_seconds,
            scheduling_policy=scheduling_policy or "existing",
            **{name: bool(flag) for name, flag in flags.items()},
        )
        self._store = StateStore(db_path, asdict(initial))

        state = self._read()
        self._provider = FakeProvider(**state.provider)
        if provider is not None and provider != self._provider:
            raise ValueError("Provider configuration differs from the stored configuration")
        if idle_seconds is not None and idle_seconds != state.idle_seconds:
            raise ValueError("Idle timeout differs from the stored configuration")
        for name, flag in flags.items():
            if flag is not None and flag != getattr(state, name):
                raise ValueError(f"{name} differs from the stored configuration")
        if aging_seconds is not None and aging_seconds != state.aging_seconds:
            raise ValueError("Queue aging interval differs from the stored configuration")
        if scheduling_policy is not None and scheduling_policy != state.scheduling_policy:
            raise ValueError("Scheduling policy differs from the stored configuration")

    def _read(self) -> _State:
        return _State.from_record(self._store.read())

    @contextmanager
    def _update(self) -> Iterator[_State]:
        with self._store.update() as record:
            state = _State.from_record(record)
            yield state
            record.update(asdict(state))

    @property
    def now(self) -> int:
        return self._read().now

    @property
    def idle_seconds(self) -> int:
        return self._read().idle_seconds

    @property
    def scheduling_policy(self) -> str:
        return self._read().scheduling_policy

    def submit(
        self,
        *,
        team: str,
        gpus: int,
        estimated_seconds: int,
        client_key: str,
        priority: str = "normal",
        actual_seconds: int | None = None,
        simulated_outcome: str = "succeeded",
    ) -> Job:
        """Submit a job. Actual duration and outcome are replay inputs."""
        if not isinstance(team, str) or not team.strip():
            raise ValueError("team must be a nonempty string")
        if not isinstance(client_key, str) or not client_key.strip():
            raise ValueError("client_key must be a nonempty string")
        if type(gpus) is not int or gpus not in JOB_GPU_COUNTS:
            raise ValueError("gpus must be one of 1, 2, 4, 8")
        _nonnegative_seconds(estimated_seconds, "estimated_seconds")
        if actual_seconds is not None:
            _nonnegative_seconds(actual_seconds, "actual_seconds")
        if estimated_seconds == 0 or actual_seconds == 0:
            raise ValueError("job durations must be positive")
        if not isinstance(priority, str) or priority not in PRIORITY:
            raise ValueError("priority must be low, normal, or high")
        if not isinstance(simulated_outcome, str) or simulated_outcome not in TERMINAL_JOBS:
            raise ValueError("simulated_outcome must be succeeded, failed, or cancelled")

        with self._update() as state:
            job = Job(
                id=f"j{len(state.jobs) + 1:06d}",
                client_key=client_key,
                team=team,
                gpus=gpus,
                estimated_seconds=estimated_seconds,
                priority=priority,
                submitted_at=state.now,
                actual_seconds=actual_seconds,
                simulated_outcome=simulated_outcome,
            )
            existing = next((item for item in state.jobs.values() if item.client_key == client_key), None)
            if existing:
                requested = (team, gpus, estimated_seconds, priority, actual_seconds, simulated_outcome)
                original = (
                    existing.team,
                    existing.gpus,
                    existing.estimated_seconds,
                    existing.priority,
                    existing.actual_seconds,
                    existing.simulated_outcome,
                )
                if requested != original:
                    raise IdempotencyConflict("Client key already used with different job parameters")
                return existing
            state.jobs[job.id] = job
            self._schedule(state)
            return job

    def get(self, job_id: str) -> Job:
        return self._read().jobs[job_id]

    def list_jobs(self) -> list[Job]:
        return list(self._read().jobs.values())

    def list_nodes(self) -> list[Node]:
        return list(self._read().nodes.values())

    def snapshot(self) -> tuple[int, list[Job], list[Node]]:
        """Read the clock and billable history from the same committed state."""
        state = self._read()
        return state.now, list(state.jobs.values()), list(state.nodes.values())

    def next_event_time(self) -> int | None:
        """Find the next completion, provider event, retry, or idle deadline."""
        return self._next_event(self._read())

    def list_queue(self) -> list[Job]:
        state = self._read()
        return self._ordered_queue(state, state.jobs.values(), _running_gpus_by_team(state))

    def cancel(self, job_id: str) -> Job:
        with self._update() as state:
            job = state.jobs[job_id]
            if job.status == "cancelled":
                return job
            if job.status in TERMINAL_JOBS:
                raise JobStateConflict(f"Cannot cancel a {job.status} job")
            self._finish(state, job, "cancelled")
            self._schedule(state)
            return job

    def complete(self, job_id: str, *, outcome: str = "succeeded") -> Job:
        if outcome not in ("succeeded", "failed"):
            raise ValueError("Completion outcome must be succeeded or failed")
        with self._update() as state:
            job = state.jobs[job_id]
            if job.status == outcome:
                return job
            if job.status != "running":
                raise JobStateConflict(f"Cannot complete a {job.status} job")
            self._finish(state, job, outcome)
            self._schedule(state)
            return job

    def advance_to(self, target_seconds: int) -> None:
        """Jump to each event in order, then set the clock to the target."""
        _nonnegative_seconds(target_seconds, "target_seconds")
        with self._update() as state:
            if target_seconds < state.now:
                raise ValueError("Cannot move the simulated clock backward")
            while (event_at := self._next_event(state)) is not None and event_at <= target_seconds:
                state.now = event_at
                self._process_events(state)
            state.now = target_seconds

    def _next_event(self, state: _State) -> int | None:
        events = [job.due_at for job in state.jobs.values() if job.status == "running"]
        for node in state.nodes.values():
            if node.status == "booting":
                events.append(node.event_at)
            elif node.status == "ready" and node.idle_since is not None:
                events.append(node.idle_since + state.idle_seconds + 1)
        events.append(state.retry_at)
        return min((event for event in events if event is not None), default=None)

    def _process_events(self, state: _State) -> None:
        for job in state.jobs.values():
            if job.status == "running" and job.due_at == state.now:
                self._finish(state, job, job.simulated_outcome)
        for node in state.nodes.values():
            if node.status == "booting" and node.event_at == state.now:
                if node.will_fail:
                    node.status = "failed"
                    node.ended_at = state.now
                else:
                    node.status = "ready"
                    node.idle_since = state.now
            elif (
                node.status == "ready"
                and node.idle_since is not None
                and state.now - node.idle_since > state.idle_seconds
            ):
                self._provider.terminate_node(node.id)
                node.status = "terminated"
                node.ended_at = state.now
        if state.retry_at == state.now:
            state.retry_at = None
        self._schedule(state)

    @staticmethod
    def _finish(state: _State, job: Job, outcome: str) -> None:
        job.status = outcome
        job.ended_at = state.now
        job.due_at = None
        if job.node_id is not None and not any(
            other.status == "running" and other.node_id == job.node_id
            for other in state.jobs.values()
        ):
            state.nodes[job.node_id].idle_since = state.now

    @staticmethod
    def _ordered_queue(
        state: _State, jobs: Iterable[Job], running_gpus: Counter[str]
    ) -> list[Job]:
        queued = [job for job in jobs if job.status == "queued"]
        if state.scheduling_policy == "latency-first":
            return sorted(queued, key=lambda job: (PRIORITY[job.priority], job.submitted_at, job.id))
        if state.scheduling_policy == "balanced":
            occupied = Counter()
            for job in state.jobs.values():
                if job.started_at is not None:
                    end = state.now if job.ended_at is None else job.ended_at
                    occupied[job.team] += job.gpus * (end - job.started_at)
            return sorted(
                queued,
                key=lambda job: (
                    7_200 * PRIORITY[job.priority] - (state.now - job.submitted_at),
                    occupied[job.team], job.submitted_at, job.id,
                ),
            )

        def ordering(job: Job) -> tuple[int, int, int, int, int, str]:
            priority = _effective_priority(state, job)
            if priority < PRIORITY[job.priority]:
                return (priority, 0, job.submitted_at, 0, 0, job.id)
            return (
                priority, 1, running_gpus[job.team],
                job.estimated_seconds, job.submitted_at, job.id,
            )

        return sorted(queued, key=ordering)

    @staticmethod
    def _reservation_for(state: _State, ready: dict[str, int], job: Job) -> SlotReservation | None:
        eligible = {
            node_id: gpus
            for node_id, gpus in ready.items()
            if state.nodes[node_id].gpus >= job.gpus
            and (not state.isolate_teams or state.node_teams.get(node_id) == job.team)
        }
        if not eligible:
            return None
        releases: dict[str, list[tuple[int, int]]] = {node_id: [] for node_id in eligible}
        for running in state.jobs.values():
            if running.status == "running" and running.node_id in eligible:
                # The scheduler forecasts from the estimate, never the simulation's due time.
                releases[running.node_id].append(
                    (running.started_at + running.estimated_seconds, running.gpus)
                )
        return choose_reservation(
            state.now,
            job.gpus,
            (NodeForecast(node_id, free, tuple(releases[node_id])) for node_id, free in eligible.items()),
        )

    def _schedule(self, state: _State) -> None:
        """Pack ready nodes and reserve booting capacity before launching more."""
        latency_first = state.scheduling_policy == "latency-first"
        reserve_backfill = state.reserved_backfill and not latency_first
        ready: dict[str, int] = {}
        booting: dict[str, int] = {}
        live_count = 0
        for node in state.nodes.values():
            if node.status in LIVE_NODES:
                live_count += 1
            if node.status == "ready":
                ready[node.id] = node.gpus
            elif node.status == "booting":
                # The scheduler cannot see the provider's future failure.
                booting[node.id] = node.gpus
        for job in state.jobs.values():
            if job.status == "running":
                if latency_first:
                    ready.pop(job.node_id, None)
                else:
                    ready[job.node_id] -= job.gpus

        def eligible_for_team(node_id: str, team: str) -> bool:
            return not state.isolate_teams or state.node_teams.get(node_id) == team

        def fit(free: dict[str, int], job: Job, protected: SlotReservation | None = None) -> str | None:
            if state.isolate_teams or protected is not None:
                free = {
                    node_id: gpus for node_id, gpus in free.items()
                    if eligible_for_team(node_id, job.team)
                    and may_backfill(protected, node_id=node_id, now=state.now, estimated_seconds=job.estimated_seconds)
                }
            return _best_fit(free, job.gpus)

        running_gpus = _running_gpus_by_team(state)
        pending = deque(self._ordered_queue(state, state.jobs.values(), running_gpus))
        reserved: tuple[Job, SlotReservation] | None = None
        wide_gpus = max(JOB_GPU_COUNTS)
        if reserve_backfill and (live_count == MAX_NODES or state.retry_at is not None):
            forecast_booting = booting.copy()
            wide_jobs = sorted(
                (job for job in pending if job.gpus == wide_gpus),
                key=lambda job: (_effective_priority(state, job), job.submitted_at, job.id),
            )
            for wide in wide_jobs:
                if fit(ready, wide) is None:
                    boot_node = fit(forecast_booting, wide)
                    if boot_node is not None:
                        forecast_booting[boot_node] -= wide.gpus
                        continue
                forecast = self._reservation_for(state, ready, wide)
                if forecast is not None:
                    reserved = wide, forecast
                    break

        def protected_for(job: Job) -> SlotReservation | None:
            if reserved is None:
                return None
            owner, forecast = reserved
            if (
                _effective_priority(state, job) >= _effective_priority(state, owner)
                and (job.submitted_at, job.id) > (owner.submitted_at, owner.id)
            ):
                return forecast
            return None

        may_start = True
        while pending:
            job = pending.popleft()
            protected = protected_for(job)
            node_id = fit(ready, job, protected)
            if node_id is not None:
                if latency_first and not may_start:
                    ready.pop(node_id)
                    continue
                job.status = "running"
                job.node_id = node_id
                job.started_at = state.now
                job.due_at = state.now + (job.actual_seconds or job.estimated_seconds)
                state.nodes[node_id].idle_since = None
                if latency_first:
                    ready.pop(node_id)
                else:
                    ready[node_id] -= job.gpus
                running_gpus[job.team] += job.gpus
                if reserved is not None and reserved[0] is job:
                    reserved = None
                pending = deque(self._ordered_queue(state, pending, running_gpus))
                continue

            if latency_first:
                may_start = False
            node_id = fit(booting, job)
            if node_id is not None:
                if latency_first:
                    booting.pop(node_id)
                else:
                    booting[node_id] -= job.gpus
                if reserved is not None and reserved[0] is job:
                    reserved = None
                continue

            victim = None
            if state.retry_at is None and live_count == MAX_NODES and state.isolate_teams:
                victim = min(
                    (state.nodes[node_id] for node_id in ready
                     if state.nodes[node_id].idle_since is not None
                     and state.node_teams.get(node_id) != job.team
                     and (protected is None or node_id != protected.node_id)),
                    key=lambda node: (node.idle_since, node.id),
                    default=None,
                )
            if state.retry_at is None and (live_count < MAX_NODES or victim is not None):
                request_gpus = job.gpus
                if state.queue_sizing and not latency_first:
                    request_gpus = choose_launch_capacity(
                        job.gpus,
                        (queued.gpus for queued in pending if not state.isolate_teams or queued.team == job.team),
                        (
                            free for node_id, free in (ready | booting).items()
                            if eligible_for_team(node_id, job.team)
                            and (protected is None or node_id != protected.node_id)
                        ),
                        capacities=(kind.gpus for kind in NODE_TYPES.values()),
                        live_count=live_count,
                        max_nodes=MAX_NODES,
                    )
                node = self._launch(state, request_gpus)
                if node is not None:
                    if victim is None:
                        live_count += 1
                    else:
                        # The simulator closes and opens an accepted swap at the same instant.
                        self._provider.terminate_node(victim.id)
                        victim.status = "terminated"
                        victim.ended_at = state.now
                        ready.pop(victim.id)
                    if state.isolate_teams:
                        state.node_teams[node.id] = job.team
                    if not latency_first:
                        booting[node.id] = node.gpus - job.gpus
                    if reserved is not None and reserved[0] is job:
                        reserved = None
                    continue

            if reserve_backfill and reserved is None and job.gpus == wide_gpus:
                forecast = self._reservation_for(state, ready, job)
                if forecast is not None:
                    reserved = job, forecast

    def _launch(self, state: _State, gpus: int) -> Node | None:
        node_type = min(
            (kind for kind in NODE_TYPES.values() if kind.gpus >= gpus),
            key=lambda kind: kind.gpus,
        )
        state.launch_attempts += 1
        try:
            launch = self._provider.launch_node(node_type.name, now=state.now, attempt=state.launch_attempts)
        except CapacityUnavailable:
            state.retry_at = state.now + RETRY_SECONDS
            return None
        node_id = f"n{len(state.nodes) + 1:06d}"
        node = Node(
            id=node_id,
            node_type=node_type.name,
            launched_at=state.now,
            event_at=launch.event_at,
            will_fail=launch.will_fail,
            gpus=node_type.gpus,
            hourly_rate_cents=node_type.hourly_rate_cents,
            minimum_bill_seconds=NODE_MINIMUM_BILL_SECONDS,
        )
        state.nodes[node_id] = node
        return node


def _effective_priority(state: _State, job: Job) -> int:
    priority = PRIORITY[job.priority]
    if state.aging_seconds is None:
        return priority
    return max(0, priority - (state.now - job.submitted_at) // state.aging_seconds)


def _running_gpus_by_team(state: _State) -> Counter[str]:
    running_gpus = Counter()
    for job in state.jobs.values():
        if job.status == "running":
            running_gpus[job.team] += job.gpus
    return running_gpus


def _best_fit(free_by_node: dict[str, int], gpus: int) -> str | None:
    return min(
        (node_id for node_id, free in free_by_node.items() if free >= gpus),
        key=lambda node_id: (free_by_node[node_id], node_id),
        default=None,
    )
