"""Transport utilities: proxy-free HTTP/1.1 Keep-Alive JSON RPC pool, dynamic ports, SSH tunnels."""

from __future__ import annotations

import http.client
import json
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import uuid
from typing import Any


class _ThreadConnBucket:
    """Per-thread HTTP/1.1 connection map that cleanly closes sockets upon thread exit."""

    def __init__(self) -> None:
        self.conns: dict[tuple[str, str, int], http.client.HTTPConnection] = {}

    def close_all(self) -> None:
        for conn in list(self.conns.values()):
            try:
                conn.close()
            except Exception:
                pass
        self.conns.clear()

    def __del__(self) -> None:
        self.close_all()


class HTTPJsonPool:
    """Thread-local HTTP/1.1 Keep-Alive JSON client pool (zero external dependencies).

    Eliminates per-RPC TCP handshakes and thread-spawn storms across 16-256 GPU nodes
    and SSH-tunneled cross-site clusters while strictly bypassing HTTP proxy env vars.
    """

    def __init__(self, *, timeout_s: float = 30.0) -> None:
        self.default_timeout_s = float(timeout_s)
        self._local = threading.local()

    def _get_map(self) -> dict[tuple[str, str, int], http.client.HTTPConnection]:
        bucket = getattr(self._local, "bucket", None)
        if bucket is None:
            bucket = _ThreadConnBucket()
            self._local.bucket = bucket
        return bucket.conns

    def _connect(
        self,
        scheme: str,
        host: str,
        port: int,
        timeout_s: float,
    ) -> http.client.HTTPConnection:
        if scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=timeout_s)
        return http.client.HTTPConnection(host, port, timeout=timeout_s)

    def request(
        self,
        url: str,
        payload: dict[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
        auth_token: str | None = None,
    ) -> dict[str, Any]:
        parsed = urllib.parse.urlsplit(url)
        scheme = (parsed.scheme or "http").lower()
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        t_out = self.default_timeout_s if timeout_s is None else float(timeout_s)
        method = "POST" if payload is not None else "GET"
        # One nonce per logical pull, unchanged on broken keep-alive retries.
        if payload is not None and path == "/pull" and "request_id" not in payload:
            payload = {**payload, "request_id": uuid.uuid4().hex}
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers: dict[str, str] = {
            "Accept": "application/json",
            "Connection": "keep-alive",
        }
        if auth_token:
            headers["Authorization"] = f"Bearer {auth_token}"
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))

        key = (scheme, host, port)
        conns = self._get_map()
        last_exc: Exception | None = None

        for attempt in range(2):
            conn = conns.get(key)
            if conn is None:
                conn = self._connect(scheme, host, port, t_out)
                conns[key] = conn
            else:
                conn.timeout = t_out
                if conn.sock is not None:
                    conn.sock.settimeout(t_out)
            try:
                conn.request(method, path, body=body, headers=headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = resp.status
                conn_hdr = (resp.getheader("Connection") or "").lower()
                if conn_hdr == "close":
                    conn.close()
                    conns.pop(key, None)
                if status >= 400:
                    raise urllib.error.HTTPError(
                        url, status, resp.reason, resp.headers, None
                    )
                return json.loads(raw.decode("utf-8"))
            except (
                http.client.RemoteDisconnected,
                http.client.BadStatusLine,
                http.client.IncompleteRead,
                http.client.CannotSendRequest,
                BrokenPipeError,
                ConnectionResetError,
            ) as exc:
                last_exc = exc
                try:
                    conn.close()
                except Exception:
                    pass
                conns.pop(key, None)
                if attempt == 0:
                    continue
                raise urllib.error.URLError(exc) from exc
            except OSError as exc:
                try:
                    conn.close()
                except Exception:
                    pass
                conns.pop(key, None)
                raise urllib.error.URLError(exc) from exc

        raise urllib.error.URLError(last_exc or RuntimeError("HTTP request failed"))

    def close_thread(self) -> None:
        bucket = getattr(self._local, "bucket", None)
        if bucket is not None:
            bucket.close_all()


_DEFAULT_POOL = HTTPJsonPool()


def close_http_pool_thread() -> None:
    """Explicitly close keep-alive HTTP sockets owned by the calling thread."""
    _DEFAULT_POOL.close_thread()


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout_s: float = 30.0,
    auth_token: str | None = None,
) -> dict[str, Any]:
    """Perform a proxy-bypassing HTTP/1.1 Keep-Alive JSON GET or POST request."""
    return _DEFAULT_POOL.request(
        url,
        payload,
        timeout_s=timeout_s,
        auth_token=auth_token,
    )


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
    """Managed SSH reverse tunnel (`ssh -R`) bridging firewalled remote workers to Coordinator."""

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
