"""RoboSched: Bimodal-survival, batch-aware distributed evaluation scheduler for embodied AI."""

from __future__ import annotations

from robosched.worker import EpisodeContext, TrajectoryDigest, run_worker_loop

__version__ = "1.2.0"

__all__ = ["EpisodeContext", "TrajectoryDigest", "__version__", "run_worker_loop"]
