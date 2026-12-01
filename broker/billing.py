"""Calculate provider spend and team usage from persisted intervals."""

from collections import defaultdict
from fractions import Fraction

from .core import Broker, Job
from .provider import NODE_TYPES


MINIMUM_NODE_SECONDS = 10 * 60
SECONDS_PER_HOUR = 60 * 60
CENTS_PER_DOLLAR = 100


def cost_report(broker: Broker, *, start: int, end: int) -> dict:
    """Report costs over the half-open interval [start, end).

    Open lifetimes accrue through the snapshot time. A closed node's
    minimum-charge top-up belongs to its final billable second. Teams pay
    for their requested share of a node while their jobs run. Shared overhead
    separates empty-node idle time from unused GPUs on active nodes.
    """
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("cost window must have integer seconds with 0 <= start < end")

    now, jobs, nodes = broker.snapshot()
    window_end = min(end, now)
    jobs_by_node: dict[str, list[tuple[Job, int, int]]] = defaultdict(list)
    for job in jobs:
        if job.started_at is None or job.node_id is None:
            continue
        started = max(start, job.started_at)
        ended = window_end if job.ended_at is None else min(window_end, job.ended_at)
        if started < ended:
            jobs_by_node[job.node_id].append((job, started, ended))

    # Multiply the hourly cents rate by seconds for exact provider sums.
    # Team allocation also needs a fraction of the node's hourly rate.
    breakdown = dict.fromkeys(("boot", "active", "idle", "minimum"), 0)
    team_gpu_seconds: dict[str, int] = defaultdict(int)
    team_rate_seconds: dict[str, Fraction] = defaultdict(Fraction)
    for node in nodes:
        kind = NODE_TYPES[node.node_type]
        stopped = now if node.ended_at is None else node.ended_at
        boot_seconds = _overlap(start, window_end, node.launched_at, min(node.event_at, stopped))
        ready_seconds = _overlap(start, window_end, node.event_at, stopped)
        active_intervals = []
        for job, started, ended in jobs_by_node.get(node.id, ()):
            active_intervals.append((started, ended))
            gpu_seconds = (ended - started) * job.gpus
            team_gpu_seconds[job.team] += gpu_seconds
            team_rate_seconds[job.team] += Fraction(gpu_seconds * kind.hourly_rate_cents, kind.gpus)

        active_seconds = _union_seconds(active_intervals)
        breakdown["boot"] += boot_seconds * kind.hourly_rate_cents
        breakdown["active"] += active_seconds * kind.hourly_rate_cents
        breakdown["idle"] += (ready_seconds - active_seconds) * kind.hourly_rate_cents
        if node.ended_at is not None and start <= stopped - 1 < window_end:
            top_up_seconds = max(0, MINIMUM_NODE_SECONDS - (stopped - node.launched_at))
            breakdown["minimum"] += top_up_seconds * kind.hourly_rate_cents

    overhead = {
        "boot": breakdown["boot"],
        "idle": breakdown["idle"],
        "unused_active_capacity": breakdown["active"] - sum(team_rate_seconds.values()),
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
            for team in sorted(team_gpu_seconds)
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


def _dollars(rate_seconds: int | Fraction) -> float:
    return float(rate_seconds / (SECONDS_PER_HOUR * CENTS_PER_DOLLAR))
