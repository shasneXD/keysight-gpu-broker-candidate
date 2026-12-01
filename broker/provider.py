"""Deterministic compute-provider simulation."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True, slots=True)
class NodeType:
    name: str
    gpus: int
    hourly_rate_cents: int


NODE_TYPES = {
    "gpu-s": NodeType("gpu-s", 1, 100),
    "gpu-m": NodeType("gpu-m", 4, 450),
    "gpu-l": NodeType("gpu-l", 8, 850),
}


class CapacityUnavailable(RuntimeError):
    """The provider rejected the launch before provisioning a node."""


@dataclass(frozen=True, slots=True)
class Launch:
    event_at: int
    will_fail: bool


@dataclass(frozen=True, slots=True)
class FakeProvider:
    """Derive launch outcomes from configuration, time, and launch attempt.

    Capacity varies in 30-minute blocks of simulated time. Accepted launches
    boot independently and report their final outcome at the returned time.
    The broker persists the resulting node lifecycle and billing records.
    """

    seed: int = 0
    boot_delay_seconds: int | None = None
    capacity_windows: tuple[tuple[int, int], ...] = ()
    fail_launches: tuple[int, ...] = ()
    capacity_outage_probability: float = 0.025
    boot_failure_probability: float = 0.03

    def __post_init__(self) -> None:
        # JSON persistence decodes tuples as lists.
        windows = tuple((start, end) for start, end in self.capacity_windows)
        attempts = tuple(self.fail_launches)
        if any(start >= end for start, end in windows):
            raise ValueError("Capacity windows must have a start before their end")
        if any(attempt < 1 for attempt in attempts):
            raise ValueError("Launch attempts start at 1")
        if self.boot_delay_seconds is not None and not 240 <= self.boot_delay_seconds <= 480:
            raise ValueError("Boot delay must be between 240 and 480 seconds")
        if not 0 <= self.capacity_outage_probability <= 1:
            raise ValueError("Capacity outage probability must be between 0 and 1")
        if not 0 <= self.boot_failure_probability <= 1:
            raise ValueError("Boot failure probability must be between 0 and 1")
        object.__setattr__(self, "capacity_windows", windows)
        object.__setattr__(self, "fail_launches", attempts)

    def launch_node(self, node_type: str, *, now: int, attempt: int) -> Launch:
        if node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node type: {node_type}")
        if attempt < 1:
            raise ValueError("Launch attempts start at 1")

        block = now // (30 * 60)
        capacity_random = Random(f"{self.seed}:capacity:{block}")
        if (
            any(start <= now < end for start, end in self.capacity_windows)
            or capacity_random.random() < self.capacity_outage_probability
        ):
            raise CapacityUnavailable(f"Capacity unavailable for {node_type}")

        boot_random = Random(f"{self.seed}:boot:{attempt}")
        if attempt in self.fail_launches or boot_random.random() < self.boot_failure_probability:
            return Launch(event_at=now + 15 * 60, will_fail=True)
        delay = self.boot_delay_seconds
        if delay is None:
            delay = boot_random.randint(4 * 60, 8 * 60)
        return Launch(event_at=now + delay, will_fail=False)

    def terminate_node(self, node_id: str) -> None:
        """Acknowledge release. The broker records when nodes stop billing."""
