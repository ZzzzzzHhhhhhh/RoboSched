"""Nonblocking POSIX pipes for a single persistent command worker."""

from __future__ import annotations

import json
import os
import selectors
import time


class WorkerTimeout(RuntimeError):
    """A timed out command must not be replayed as a crash."""


class WorkerClosed(RuntimeError):
    """Unexpected EOF may precede Popen.poll() observing a child exit."""


class WorkerIO:
    """One owner per slot. Drain stderr while writing and waiting for replies."""

    def __init__(self, proc, worker_id):
        self.proc = proc
        self.worker_id = worker_id
        self.data = bytearray()
        self.errors = bytearray()
        self.selector = selectors.DefaultSelector()
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            os.set_blocking(pipe.fileno(), False)
        for pipe in (proc.stdout, proc.stderr):
            self.selector.register(pipe, selectors.EVENT_READ)

    def close(self):
        self.selector.close()

    def _remaining(self, deadline):
        if deadline is None:
            return None
        seconds = deadline - time.monotonic()
        if seconds <= 0:
            raise WorkerTimeout(f"Persistent worker {self.worker_id} timed out")
        return seconds

    def _pump(self, deadline, pending=None):
        events = self.selector.select(self._remaining(deadline))
        sent = 0
        eof = False
        for key, _ in events:
            try:
                if key.fileobj is self.proc.stdin:
                    sent = os.write(key.fd, pending)
                    continue
                chunk = os.read(key.fd, 65536)
            except BlockingIOError:
                continue
            if key.fileobj is self.proc.stdout:
                if not chunk:
                    eof = True
                self.data.extend(chunk)
            elif chunk:
                self.errors.extend(chunk)
                del self.errors[:-4096]
            else:
                self.selector.unregister(key.fileobj)
        if eof:
            tail = self.errors.decode("utf-8", errors="replace")[-1000:]
            raise WorkerClosed(
                f"Persistent worker {self.worker_id} closed stdout (rc={self.proc.poll()}): {tail.strip()}"
            )
        return sent

    def send(self, message, deadline):
        pending = memoryview((json.dumps(message) + "\n").encode())
        self.selector.register(self.proc.stdin, selectors.EVENT_WRITE)
        try:
            while pending:
                pending = pending[self._pump(deadline, pending) :]
        finally:
            self.selector.unregister(self.proc.stdin)

    def read(self, deadline):
        while True:
            self._remaining(deadline)
            end = self.data.find(b"\n")
            if end < 0:
                self._pump(deadline)
                continue
            line = self.data[:end].strip()
            del self.data[: end + 1]
            if not line.startswith(b"{"):
                continue
            try:
                obj = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(obj, dict):
                return obj
