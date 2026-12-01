"""Replay the assessment trace and compare two idle-reaper policies."""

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
) -> dict:
    """Replay the validated records in a fresh temporary broker database."""
    if not rows:
        raise ValueError("Trace contains no valid jobs")
    start = rows[0].submitted_at
    with TemporaryDirectory(prefix="gpu-broker-replay-") as directory:
        broker = Broker(
            Path(directory) / "replay.sqlite3",
            start_at=start,
            idle_seconds=idle_seconds,
            provider=provider,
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
        return {
            "idle_seconds": idle_seconds,
            "start_utc": _iso_time(start),
            "end_utc": _iso_time(end),
            "job_outcomes": {outcome: outcomes[outcome] for outcome in sorted(TERMINAL_JOBS)},
            "node_outcomes": dict(sorted(Counter(node.status for node in nodes).items())),
            "teams": _team_waits(jobs),
            "cost": cost_report(broker, start=start, end=end),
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    arguments = parser.parse_args()
    try:
        report = compare_policies(read_trace(arguments.trace))
    except (OSError, ValueError, csv.Error, RuntimeError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
