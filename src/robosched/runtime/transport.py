"""Transport utilities: proxy-free HTTP JSON RPC, dynamic port allocation, SSH tunnels."""

from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.request
from typing import Any


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Perform a proxy-bypassing HTTP JSON GET (payload=None) or POST request."""
    headers: dict[str, str] = {"Accept": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    else:
        req = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def find_free_port_block(
    size: int,
    *,
    start: int = 17200,
    used: set[int] | None = None,
    host: str = "127.0.0.1",
) -> int:
    """Find `size` consecutive unbound TCP ports avoiding multi-user port collisions."""
    used = used or set()
    step = max(size, 4)
    for base in range(start, 60000, step):
        if any((base + k) in used for k in range(size)):
            continue
        sockets: list[socket.socket] = []
        ok = True
        try:
            for k in range(size):
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, base + k))
                sockets.append(s)
        except OSError:
            ok = False
        finally:
            for s in sockets:
                s.close()
        if ok:
            return base
    raise RuntimeError(f"Could not allocate {size} consecutive free TCP ports from {start}")


class SSHTunnel:
    """Managed SSH reverse tunnel (`ssh -R`) bridging firewalled remote workers to Coordinator.

    When high-port LAN traffic between university/lab nodes is blocked by host firewalls,
    this exposes the local Coordinator `127.0.0.1:<local_port>` on the remote host at
    `127.0.0.1:<remote_port>` over an authenticated SSH connection.
    """

    def __init__(
        self,
        *,
        ssh_host: str,
        local_port: int,
        remote_port: int,
        connect_timeout_s: int = 8,
    ) -> None:
        self.ssh_host = ssh_host
        self.local_port = int(local_port)
        self.remote_port = int(remote_port)
        self.connect_timeout_s = int(connect_timeout_s)
        self._proc: subprocess.Popen[bytes] | None = None

    def start(self) -> str:
        cmd = [
            "ssh",
            "-N",
            "-T",
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={self.connect_timeout_s}",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3",
            "-o", "StrictHostKeyChecking=yes",
            "-R", f"127.0.0.1:{self.remote_port}:127.0.0.1:{self.local_port}",
            self.ssh_host,
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        # Brief wait to catch immediate ExitOnForwardFailure or auth errors.
        time.sleep(0.8)
        if self._proc.poll() is not None:
            err = (self._proc.stderr.read() if self._proc.stderr else b"").decode(
                "utf-8", errors="replace"
            )
            raise RuntimeError(
                f"SSH reverse tunnel to {self.ssh_host} failed (rc={self._proc.returncode}): {err.strip()}"
            )
        return f"http://127.0.0.1:{self.remote_port}"

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
