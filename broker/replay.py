"""Replay the assessment trace and compare scheduling policies."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from tempfile import TemporaryDirectory

from .billing import cost_report
from .core import DEFAULT_IDLE_SECONDS, JOB_GPU_COUNTS, PRIORITY, TERMINAL_JOBS, Broker, Job, Node
from .provider import FakeProvider


COLUMNS = {
    "submitted_at", "team", "gpus", "estimated_minutes", "actual_minutes", "priority", "outcome"
}
MAX_STALLED_SECONDS = 24 * 60 * 60
LONGER_IDLE_SECONDS = 15 * 60
UPGRADE_SEEDS = (0, 1, 2)
UPGRADE_AGING_SECONDS = 30 * 60
TEN_MINUTES_SECONDS = 10 * 60


@dataclass(frozen=True, slots=True)
class TraceRow:
    line: int
    submitted_at: int
    team: str
    gpus: int
    estimated_seconds: int
    actual_seconds: int
    priority: str
    outcome: str


@dataclass(frozen=True, slots=True)
class Trace:
    rows: list[TraceRow]
    excluded_rows: list[dict[str, int | str]]
    exact_repeats_retained: int


def _utc_seconds(value: str) -> int:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError("submitted_at must be an ISO 8601 timestamp") from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    seconds = parsed.timestamp()
    if parsed.microsecond or seconds < 0:
        raise ValueError("submitted_at must represent a whole second since 1970")
    return int(seconds)


def _integer(value: str, field: str) -> int:
    try:
        return int(value)
    except ValueError:
        raise ValueError(f"{field} must be an integer") from None


def _duration_seconds(value: str, field: str) -> int:
    minutes = _integer(value, field)
    if minutes <= 0:
        raise ValueError(f"{field} must be positive")
    return minutes * 60


def _parse_row(line: int, values: dict[str, str]) -> TraceRow:
    submitted_at = _utc_seconds(values["submitted_at"])
    gpus = _integer(values["gpus"], "gpus")
    if gpus not in JOB_GPU_COUNTS:
        raise ValueError(f"unsupported GPU request {gpus}; expected 1, 2, 4, or 8")
    team = values["team"].strip()
    if not team:
        raise ValueError("team must be nonempty")
    priority = values["priority"]
    if priority not in PRIORITY:
        raise ValueError(f"invalid priority {priority!r}")
    outcome = values["outcome"]
    if outcome not in TERMINAL_JOBS:
        raise ValueError(f"invalid outcome {outcome!r}")
    return TraceRow(
        line=line,
        submitted_at=submitted_at,
        team=team,
        gpus=gpus,
        estimated_seconds=_duration_seconds(values["estimated_minutes"], "estimated_minutes"),
        actual_seconds=_duration_seconds(values["actual_minutes"], "actual_minutes"),
        priority=priority,
        outcome=outcome,
    )


def read_trace(path: str | Path) -> Trace:
    """Normalize explicit offsets to UTC and retain repeats with distinct identities."""
    rows = []
    excluded_rows = []
    repeated = 0
    seen = set()
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if len(header) != len(COLUMNS) or set(header) != COLUMNS:
            raise ValueError("Trace CSV header does not match the expected columns")
        last_line = reader.line_num
        for cells in reader:
            line = last_line + 1
            last_line = reader.line_num
            if len(cells) != len(header):
                excluded_rows.append({"line": line, "reason": "wrong number of CSV fields"})
                continue
            try:
                record = _parse_row(line, dict(zip(header, cells)))
            except ValueError as error:
                excluded_rows.append({"line": line, "reason": str(error)})
                continue
            rows.append(record)
            contents = tuple(cells)
            if contents in seen:
                repeated += 1
            seen.add(contents)

    rows.sort(key=lambda row: (row.submitted_at, row.line))
    return Trace(rows, excluded_rows, repeated)


def _drain(broker: Broker) -> tuple[int, list[Job], list[Node]]:
    now, jobs, nodes = broker.snapshot()
    drain_started_at = now
    while (event_at := broker.next_event_time()) is not None:
        if not any(job.status == "running" for job in jobs):
            if any(job.status == "queued" for job in jobs):
                latest_completion = max(
                    (job.ended_at for job in jobs if job.ended_at is not None),
                    default=drain_started_at,
                )
                last_progress = max(latest_completion, drain_started_at)
                if event_at - last_progress > MAX_STALLED_SECONDS:
                    raise RuntimeError("Replay made no progress with jobs still queued")
        broker.advance_to(event_at)
        now, jobs, nodes = broker.snapshot()
    if any(job.status not in TERMINAL_JOBS for job in jobs):
        raise RuntimeError("Replay has unfinished jobs and no scheduled events")
    return now, jobs, nodes


def _team_waits(jobs: list[Job]) -> dict[str, dict]:
    by_team = defaultdict(list)
    for job in jobs:
        if job.started_at is None:
            raise RuntimeError(f"Replay job {job.id} ended without starting")
        by_team[job.team].append(job.started_at - job.submitted_at)
    summaries = {}
    for team, waits in sorted(by_team.items()):
        waits.sort()
        summaries[team] = {
            "jobs": len(waits),
            "wait_seconds": {
                f"p{percentile}": waits[ceil(len(waits) * percentile / 100) - 1]
                for percentile in (50, 95, 99)
            },
        }
    return summaries


def _iso_time(seconds: int) -> str:
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def replay_policy(
    rows: list[TraceRow],
    *,
    idle_seconds: int,
    provider: FakeProvider | None = None,
    isolate_teams: bool = False,
    aging_seconds: int | None = None,
    queue_sizing: bool = False,
    reserved_backfill: bool = False,
    include_upgrade_metrics: bool = False,
) -> dict:
    """Replay the validated records in a fresh temporary broker database."""
    if not rows:
        raise ValueError("Trace contains no valid jobs")
    start = rows[0].submitted_at
    settings = {}
    if isolate_teams:
        settings["isolate_teams"] = True
    if aging_seconds is not None:
        settings["aging_seconds"] = aging_seconds
    if queue_sizing:
        settings["queue_sizing"] = True
    if reserved_backfill:
        settings["reserved_backfill"] = True
    with TemporaryDirectory(prefix="gpu-broker-replay-") as directory:
        broker = Broker(
            Path(directory) / "replay.sqlite3",
            start_at=start,
            idle_seconds=idle_seconds,
            provider=provider,
            **settings,
        )
        submitted_at = start
        for row in rows:
            if row.submitted_at != submitted_at:
                broker.advance_to(row.submitted_at)
                submitted_at = row.submitted_at
            broker.submit(
                team=row.team,
                gpus=row.gpus,
                estimated_seconds=row.estimated_seconds,
                priority=row.priority,
                client_key=f"trace-row-{row.line}",
                actual_seconds=row.actual_seconds,
                simulated_outcome=row.outcome,
            )
        end, jobs, nodes = _drain(broker)
        outcomes = Counter(job.status for job in jobs)
        report = {
            "idle_seconds": idle_seconds,
            "start_utc": _iso_time(start),
            "end_utc": _iso_time(end),
            "job_outcomes": {outcome: outcomes[outcome] for outcome in sorted(TERMINAL_JOBS)},
            "node_outcomes": dict(sorted(Counter(node.status for node in nodes).items())),
            "teams": _team_waits(jobs),
            "cost": cost_report(broker, start=start, end=end),
        }
        if include_upgrade_metrics:
            report["upgrade_metrics"] = _upgrade_metrics(jobs, nodes)
        return report


def _upgrade_metrics(jobs: list[Job], nodes: list[Node]) -> dict:
    high_waits = []
    busy_gpu_seconds = 0
    within_ten_minutes = 0
    for job in jobs:
        if job.started_at is None or job.ended_at is None:
            raise RuntimeError(f"Replay job {job.id} has no recorded runtime")
        wait = job.started_at - job.submitted_at
        if job.priority == "high":
            high_waits.append(wait)
        within_ten_minutes += wait <= TEN_MINUTES_SECONDS
        busy_gpu_seconds += job.gpus * (job.ended_at - job.started_at)

    leased_gpu_seconds = 0
    for node in nodes:
        if node.ended_at is None:
            raise RuntimeError(f"Replay node {node.id} was still leased at the end")
        leased_gpu_seconds += node.gpus * (node.ended_at - node.launched_at)

    high_waits.sort()
    return {
        "high_priority_p95_seconds": high_waits[ceil(len(high_waits) * 0.95) - 1] if high_waits else None,
        "starts_within_10_minutes": within_ten_minutes,
        "busy_gpu_hours": busy_gpu_seconds / 3600,
        "leased_gpu_hours": leased_gpu_seconds / 3600,
        "gpu_utilization": busy_gpu_seconds / leased_gpu_seconds if leased_gpu_seconds else None,
    }


def compare_policies(trace: Trace) -> dict:
    if not trace.rows:
        reasons = ", ".join(
            f"line {row['line']}: {row['reason']}" for row in trace.excluded_rows
        )
        raise ValueError(f"Trace contains no valid jobs. {reasons}".rstrip())
    provider = FakeProvider()
    return {
        "input_rows": len(trace.rows) + len(trace.excluded_rows),
        "accepted_rows": len(trace.rows),
        "excluded_rows": trace.excluded_rows,
        "exact_repeats_retained": trace.exact_repeats_retained,
        "ordering": "UTC submission timestamp, then physical CSV line",
        "percentile_method": "nearest rank (one-based ceiling of p times team count)",
        "provider_seed": provider.seed,
        "policies": {
            "default_idle": replay_policy(
                trace.rows, idle_seconds=DEFAULT_IDLE_SECONDS, provider=provider
            ),
            "longer_idle": replay_policy(
                trace.rows, idle_seconds=LONGER_IDLE_SECONDS, provider=provider
            ),
        },
    }


def _comparison_run(seed: int, policy: str, report: dict) -> dict:
    return {
        "seed": seed,
        "policy": policy,
        "provider_cost": report["cost"]["provider_cost"],
        "team_p95_seconds": {
            team: summary["wait_seconds"]["p95"] for team, summary in report["teams"].items()
        },
        **report["upgrade_metrics"],
    }


def compare_upgrades(trace: Trace) -> dict:
    """Compare one policy change at a time under three paired provider seeds."""
    runs = []
    policies = (
        ("baseline", {}),
        ("isolated", {"isolate_teams": True}),
        ("aged", {"aging_seconds": UPGRADE_AGING_SECONDS}),
    )
    for seed in UPGRADE_SEEDS:
        provider = FakeProvider(seed=seed)
        for name, settings in policies:
            report = replay_policy(
                trace.rows,
                idle_seconds=DEFAULT_IDLE_SECONDS,
                provider=provider,
                include_upgrade_metrics=True,
                **settings,
            )
            runs.append(_comparison_run(seed, name, report))
    return {
        "input_rows": len(trace.rows) + len(trace.excluded_rows),
        "accepted_rows": len(trace.rows),
        "excluded_rows": trace.excluded_rows,
        "exact_repeats_retained": trace.exact_repeats_retained,
        "idle_seconds": DEFAULT_IDLE_SECONDS,
        "aging_seconds": UPGRADE_AGING_SECONDS,
        "percentile_method": "nearest rank",
        "leased_gpu_hours_include": "boot, active and idle intervals through node release",
        "runs": runs,
    }


def compare_packing(trace: Trace) -> dict:
    """Compare the two packing changes separately and together under matched seeds."""
    runs = []
    summaries = []
    policies = (
        ("default", False, False),
        ("sizing_only", True, False),
        ("backfill_only", False, True),
        ("combined", True, True),
    )
    for isolation, isolate_teams in (("shared", False), ("isolated", True)):
        for policy, queue_sizing, reserved_backfill in policies:
            passed_seeds = []
            failed_seeds = []
            untested_seeds = []
            for seed in UPGRADE_SEEDS:
                report = replay_policy(
                    trace.rows,
                    idle_seconds=DEFAULT_IDLE_SECONDS,
                    provider=FakeProvider(seed=seed),
                    isolate_teams=isolate_teams,
                    queue_sizing=queue_sizing,
                    reserved_backfill=reserved_backfill,
                    include_upgrade_metrics=True,
                )
                run = _comparison_run(seed, policy, report)
                high_p95 = run["high_priority_p95_seconds"]
                passes = None if high_p95 is None else high_p95 < TEN_MINUTES_SECONDS
                if passes is None:
                    untested_seeds.append(seed)
                elif passes:
                    passed_seeds.append(seed)
                else:
                    failed_seeds.append(seed)
                runs.append({
                    **run,
                    "isolation": isolation,
                    "queue_sizing": queue_sizing,
                    "reserved_backfill": reserved_backfill,
                    "high_priority_guardrail_pass": passes,
                })
            passed_all = None if untested_seeds else not failed_seeds
            if failed_seeds:
                passed_all = False
            summaries.append({
                "isolation": isolation,
                "policy": policy,
                "passed_all_seeds": passed_all,
                "seeds_passed": passed_seeds,
                "seeds_failed": failed_seeds,
                "seeds_not_evaluated": untested_seeds,
            })
    return {
        "input_rows": len(trace.rows) + len(trace.excluded_rows),
        "accepted_rows": len(trace.rows),
        "excluded_rows": trace.excluded_rows,
        "exact_repeats_retained": trace.exact_repeats_retained,
        "idle_seconds": DEFAULT_IDLE_SECONDS,
        "provider_seeds": list(UPGRADE_SEEDS),
        "percentile_method": "nearest rank",
        "leased_gpu_hours_include": "boot, active and idle intervals through node release",
        "high_priority_guardrail": {
            "metric": "high_priority_p95_seconds",
            "comparison": "<",
            "threshold_seconds": TEN_MINUTES_SECONDS,
        },
        "runs": runs,
        "guardrail_summary": summaries,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    comparisons = parser.add_mutually_exclusive_group()
    comparisons.add_argument(
        "--compare-upgrades", action="store_true",
        help="Compare default scheduling with team isolation and queue aging independently",
    )
    comparisons.add_argument(
        "--compare-packing", action="store_true",
        help="Compare queue-aware sizing and reserved backfill, alone and together",
    )
    arguments = parser.parse_args()
    try:
        trace = read_trace(arguments.trace)
        if arguments.compare_packing:
            report = compare_packing(trace)
        elif arguments.compare_upgrades:
            report = compare_upgrades(trace)
        else:
            report = compare_policies(trace)
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
