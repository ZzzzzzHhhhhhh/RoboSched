"""Optional worker entry point for Kit 0.13.0. Runs in the simulator interpreter.

Only the isolated LIBERO worker sees the substitution. Keep Kit's own action
queue, profiling, transforms, validation and all request/response lifecycles.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from importlib.metadata import version


def _camera_view(image):
    """Give Kit a view whose normal two-axis flip is already contiguous."""
    import numpy as np

    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
    ):
        return image
    out = np.empty(image.shape, dtype=np.uint8)
    for j in range(3):
        out[:, :, j] = image[::-1, ::-1, j]
    return out[::-1, ::-1]


@contextmanager
def worker_options(worker, *, reuse, rgb):
    """Install only for the lifetime of the child. Never replay stateful RPCs."""
    if version("roboscope-kit") != "0.13.0":
        raise RuntimeError(
            "Optional LIBERO worker acceleration requires roboscope-kit==0.13.0"
        )
    client_type = worker.PolicyClient
    queue_type = worker.PolicyActionQueue
    build = worker.build_observation
    current = ContextVar("episode_client", default=None)

    def borrow(path):
        pair = current.get()
        if pair is None or path != pair[0]:
            return client_type(path)
        return nullcontext(pair[1])

    class SessionQueue(queue_type):
        _session = None

        def _close(self):
            if self._session is not None:
                self._session.close()
                self._session = None

        def _call(self, func, *args, **kwargs):
            if self._session is None:
                raise RuntimeError("LIBERO policy request outside episode")
            token = current.set((self.socket_path, self._session))
            try:
                return func(*args, **kwargs)
            except BaseException:
                self._close()
                raise
            finally:
                current.reset(token)

        def reset(self, context):
            self._close()
            self._session = client_type(self.socket_path)
            return self._call(super().reset, context)

        def step(self, *args, **kwargs):
            return self._call(super().step, *args, **kwargs)

        def end_episode(self):
            try:
                if self._session is None:
                    # Kit can call end_episode in a finally after a failed act.
                    return super().end_episode()
                return self._call(super().end_episode)
            finally:
                self._close()

    def build_rgb(episode_id, step, observation, task_description):
        data = observation.copy()
        for name in ("agentview_image", "robot0_eye_in_hand_image"):
            data[name] = _camera_view(observation[name])
        return build(episode_id, step, data, task_description)

    try:
        if reuse:
            worker.PolicyClient = borrow
            worker.PolicyActionQueue = SessionQueue
        if rgb:
            worker.build_observation = build_rgb
        yield
    finally:
        worker.PolicyClient = client_type
        worker.PolicyActionQueue = queue_type
        worker.build_observation = build


if __name__ == "__main__":
    from roboscope_kit.runtime.benchmarks.libero import worker

    # Preserve argv for Kit's own CLI, including all video and trace options.
    mode = sys.argv.pop(1)
    if mode not in ("rgb", "session", "both"):
        raise ValueError("expected rgb, session or both")
    with worker_options(worker, reuse=mode != "rgb", rgb=mode != "session"):
        worker.main()
