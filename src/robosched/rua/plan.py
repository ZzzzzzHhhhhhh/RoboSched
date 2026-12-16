"""Offline LIBERO-PRO planning. Never read completed episodes to build the initial schedule."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping

ORDERS = ("native", "budget", "spread")


def libero_protocol():
    try:
        from hexashell.benches.libero import protocol
    except ImportError as exc:
        raise SystemExit("Put the HexaShell 7988c6a checkout on PYTHONPATH. See docs/rua.md.") from exc
    return protocol


def manifest(lines: Iterable[str], order: str, budgets: Mapping[str, int] | None = None) -> list[str]:
    """Keep native task, seed and attempt fields. Give each task a turn before its next seed."""
    if order not in ORDERS:
        raise ValueError(f"Unknown order {order!r}")
    if budgets is None:
        protocol = libero_protocol()
        budgets = {task: protocol.official_steps(task) for task in protocol.test_tasks()}
    seen = set()
    count = Counter()
    queue = []
    for number, line in enumerate(lines, 1):
        words = line.split()
        if not words:
            continue
        if (
            len(words) not in (3, 4)
            or words[0] != "libero"
            or words[1] not in budgets
            or any(not (v.isascii() and v.isdigit() and str(int(v)) == v) for v in words[2:])
            or (len(words) == 4 and int(words[3]) < 1)
        ):
            raise ValueError(f"Invalid LIBERO-PRO episode on line {number}: {line!r}")
        task, seed = words[1:3]
        if (task, seed) in seen:
            raise ValueError(f"Duplicate task and seed would share a result name: {task} {seed}")
        seen.add((task, seed))
        wave = count[task] if order == "spread" else 0
        cost = 0 if order == "native" else budgets[task]
        queue.append(((wave, -cost), line.strip()))
        count[task] += 1
    if not queue:
        raise ValueError("The episode list is empty")
    return [line for _, line in sorted(queue, key=lambda pair: pair[0])]
