"""Calculate provider spend and team usage from persisted intervals."""

from collections import Counter, defaultdict
from collections.abc import Iterator
from fractions import Fraction

from .core import Broker, Job


SECONDS_PER_HOUR = 60 * 60
CENTS_PER_DOLLAR = 100


def cost_report(
    broker: Broker, *, start: int, end: int, idle_to_last_occupants: bool = False
) -> dict:
    """Report costs over the half-open interval [start, end).

    Open lifetimes accrue through the snapshot time. A closed node's
    minimum-charge top-up belongs to its final billable second. Teams pay
    for their requested share of a node while their jobs run. Shared overhead
    separates empty-node idle time from unused GPUs on active nodes. The
    optional policy allocates idle time after work to the last occupants.
    """
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("cost window must have integer seconds with 0 <= start < end")

    now, jobs, nodes = broker.snapshot()
    window_end = min(end, now)
    jobs_by_node: dict[str, list[tuple[Job, int, int]]] = defaultdict(list)
    for job in jobs:
        if job.started_at is None or job.node_id is None:
            continue
        started = job.started_at
        ended = now if job.ended_at is None else job.ended_at
        if started < ended:
            jobs_by_node[job.node_id].append((job, started, ended))

    # Multiply the hourly cents rate by seconds for exact provider sums.
    # Team allocation also needs a fraction of the node's hourly rate.
    breakdown = dict.fromkeys(("boot", "active", "idle", "minimum"), 0)
    team_gpu_seconds: dict[str, int] = defaultdict(int)
    team_rate_seconds: dict[str, Fraction] = defaultdict(Fraction)
    allocated_idle = 0
    for node in nodes:
        rate = node.hourly_rate_cents
        stopped = now if node.ended_at is None else node.ended_at
        boot_seconds = _overlap(start, window_end, node.launched_at, min(node.event_at, stopped))
        ready_seconds = _overlap(start, window_end, node.event_at, stopped)
        history = jobs_by_node.get(node.id, [])
        active_intervals = []
        for job, started, ended in history:
            started = max(start, started)
            ended = min(window_end, ended)
            if started >= ended:
                continue
            active_intervals.append((started, ended))
            gpu_seconds = (ended - started) * job.gpus
            team_gpu_seconds[job.team] += gpu_seconds
            team_rate_seconds[job.team] += Fraction(gpu_seconds * rate, node.gpus)

        active_seconds = _union_seconds(active_intervals)
        breakdown["boot"] += boot_seconds * rate
        breakdown["active"] += active_seconds * rate
        breakdown["idle"] += (ready_seconds - active_seconds) * rate
        if idle_to_last_occupants:
            for gap_start, gap_end, occupants in _idle_spans(history, stopped):
                idle_cost = _overlap(start, window_end, gap_start, gap_end) * rate
                if idle_cost:
                    allocated_idle += idle_cost
                    total_gpus = sum(occupants.values())
                    for team, gpus in occupants.items():
                        team_rate_seconds[team] += Fraction(idle_cost * gpus, total_gpus)
        if node.ended_at is not None and start <= stopped - 1 < window_end:
            top_up_seconds = max(0, node.minimum_bill_seconds - (stopped - node.launched_at))
            breakdown["minimum"] += top_up_seconds * rate

    overhead = {
        "boot": breakdown["boot"],
        "idle": breakdown["idle"] - allocated_idle,
        "unused_active_capacity": breakdown["active"] + allocated_idle - sum(team_rate_seconds.values()),
        "minimum": breakdown["minimum"],
    }
    return {
        "start": start,
        "end": end,
        "as_of": now,
        "provider_cost": _dollars(sum(breakdown.values())),
        "shared_overhead_cost": _dollars(sum(overhead.values())),
        "breakdown": {category: _dollars(cost) for category, cost in breakdown.items()},
        "shared_overhead_breakdown": {category: _dollars(cost) for category, cost in overhead.items()},
        "teams": {
            team: {
                "gpu_hours": team_gpu_seconds[team] / SECONDS_PER_HOUR,
                "cost": _dollars(team_rate_seconds[team]),
            }
            for team in sorted(team_rate_seconds)
        },
    }


def _overlap(start: int, end: int, period_start: int, period_end: int) -> int:
    return max(0, min(end, period_end) - max(start, period_start))


def _union_seconds(intervals: list[tuple[int, int]]) -> int:
    """Count each active node second once, even with concurrent jobs."""
    covered_until = 0
    total = 0
    for start, end in sorted(intervals):
        total += max(0, end - max(start, covered_until))
        covered_until = max(end, covered_until)
    return total


def _idle_spans(
    history: list[tuple[Job, int, int]], stopped: int
) -> Iterator[tuple[int, int, Counter[str]]]:
    """Find empty gaps and the GPU weights of jobs still present just before them."""
    last_end = None
    occupants: Counter[str] = Counter()
    for job, started, ended in sorted(history, key=lambda entry: entry[1]):
        if last_end is not None and started > last_end:
            yield last_end, started, occupants
        if last_end is None or ended > last_end:
            last_end = ended
            occupants = Counter({job.team: job.gpus})
        elif ended == last_end:
            occupants[job.team] += job.gpus
    if last_end is not None and last_end < stopped:
        yield last_end, stopped, occupants


def _dollars(rate_seconds: int | Fraction) -> float:
    return float(rate_seconds / (SECONDS_PER_HOUR * CENTS_PER_DOLLAR))
