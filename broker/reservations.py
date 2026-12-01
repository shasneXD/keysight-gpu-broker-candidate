"""Estimate when a single node could fit a blocked job."""

from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NodeForecast:
    node_id: str
    free_gpus: int
    releases: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class SlotReservation:
    node_id: str
    start_at: int


def _first_capacity_at(now: int, requested_gpus: int, node: NodeForecast) -> int | None:
    free_gpus = node.free_gpus
    if free_gpus >= requested_gpus:
        return now
    for expected_release_at, released_gpus in sorted(node.releases):
        free_gpus += released_gpus
        if free_gpus >= requested_gpus:
            return max(now, expected_release_at)
    return None


def choose_reservation(
    now: int, requested_gpus: int, nodes: Iterable[NodeForecast],
) -> SlotReservation | None:
    """Reserve the earliest forecast fit, using the node ID to break ties."""
    candidates = (
        SlotReservation(node.node_id, start_at)
        for node in nodes
        if (start_at := _first_capacity_at(now, requested_gpus, node)) is not None
    )
    return min(candidates, key=lambda slot: (slot.start_at, slot.node_id), default=None)


def may_backfill(
    reservation: SlotReservation | None,
    *,
    node_id: str,
    now: int,
    estimated_seconds: int,
) -> bool:
    """Allow estimated work ending by the reservation or on another node."""
    return (
        reservation is None
        or node_id != reservation.node_id
        or now + estimated_seconds <= reservation.start_at
    )
