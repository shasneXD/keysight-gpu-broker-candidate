"""Queue-aware sizing for the remaining slots in a GPU node pool."""

from collections.abc import Iterable


def choose_launch_capacity(
    request_gpus: int,
    queued_gpus: Iterable[int],
    free_gpus: Iterable[int],
    *,
    capacities: Iterable[int],
    live_count: int,
    max_nodes: int,
) -> int:
    """Choose a node for a request that needs a launch.

    Queued sizes exclude the triggering request and are in scheduling order.
    Free sizes represent separate existing ready or booting nodes. Near the
    cap, a larger node must fit more jobs and fill at least three quarters
    of its capacity in the projection.
    """
    fitting = sorted(capacity for capacity in capacities if capacity >= request_gpus)
    if not fitting:
        raise ValueError("No node can fit the GPU request")
    smallest = fitting[0]
    if live_count < max_nodes - 2 or len(fitting) == 1:
        return smallest

    free = list(free_gpus)
    unserved = []
    for demand in queued_gpus:
        best_fit = min(
            (slot for slot, available in enumerate(free) if available >= demand),
            key=free.__getitem__,
            default=None,
        )
        if best_fit is None:
            unserved.append(demand)
        else:
            free[best_fit] -= demand

    choice = smallest
    most_jobs, _ = _project_node(smallest, request_gpus, unserved)
    for capacity in fitting[1:]:
        jobs, used = _project_node(capacity, request_gpus, unserved)
        if jobs > most_jobs and 4 * used >= 3 * capacity:
            choice = capacity
            most_jobs = jobs
    return choice


def _project_node(capacity: int, request: int, queue: list[int]) -> tuple[int, int]:
    available = capacity - request
    extra_jobs = 0
    for demand in queue:
        if demand <= available:
            available -= demand
            extra_jobs += 1
    return extra_jobs, capacity - available
