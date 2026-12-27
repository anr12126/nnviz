"""Pure-stdlib asyncio HTTP/1.1 + WebSocket server for nnviz."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import urllib.parse
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Callable, Optional

from nnviz.server.app import NNVizApp, guess_mime, json_bytes
from nnviz.server.ws import WSHub

logger = logging.getLogger(__name__)

SERVER_VERSION = "0.1.0"

_RE_RUN_META = re.compile(r"^/api/run/([^/]+)/meta$")
_RE_RUN_STEP = re.compile(r"^/api/run/([^/]+)/step/(\d+)$")
_RE_RUN_PROBE = re.compile(r"^/api/run/([^/]+)/step/(\d+)/probe$")
_RE_RUN_EXAMPLE_CURVE = re.compile(r"^/api/run/([^/]+)/example_curve$")

CORS_HEADERS = (
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ("Access-Control-Allow-Headers", "Content-Type"),
)

STATUS_PHRASES: dict[int, str] = {
    200: "OK",
    204: "No Content",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
    501: "Not Implemented",
}


def _build_response(
    status: int,
    body: bytes = b"",
    content_type: str = "application/octet-stream",
    extra_headers: Optional[list[tuple[str, str]]] = None,
) -> bytes:
    phrase = STATUS_PHRASES.get(status, "OK")
    lines = [
        f"HTTP/1.1 {status} {phrase}",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if body or status != 204:
        lines.append(f"Content-Type: {content_type}")
    for k, v in CORS_HEADERS:
        lines.append(f"{k}: {v}")
    if extra_headers:
        for k, v in extra_headers:
            lines.append(f"{k}: {v}")
    head = "\r\n".join(lines) + "\r\n\r\n"
    return head.encode("latin-1") + body


async def _read_http_request(
    reader: asyncio.StreamReader,
) -> Optional[tuple[str, str, dict[str, str], bytes]]:
    """Read an HTTP/1.1 request line, headers, and optional body."""
    try:
        header_data = await reader.readuntil(b"\r\n\r\n")
    except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError, OSError):
        return None

    text = header_data[:-4].decode("latin-1")
    lines = text.split("\r\n")
    if not lines:
        return None

    parts = lines[0].split(" ", 2)
    if len(parts) < 2:
        return None
    method, raw_target = parts[0].upper(), parts[1]

    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()

    content_length = 0
    if "content-length" in headers:
        try:
            content_length = max(0, int(headers["content-length"]))
        except ValueError:
            content_length = 0

    body = b""
    if content_length > 0:
        if content_length > 16 * 1024 * 1024:
            return method, raw_target, headers, b""
        try:
            body = await reader.readexactly(content_length)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None

    return method, raw_target, headers, body


class NNVizServer:
    """Asyncio HTTP/1.1 + WebSocket server hosting nnviz API and web UI."""

    def __init__(
        self,
        app: NNVizApp,
        host: str = "127.0.0.1",
        port: int = 8765,
        watch_web: bool = False,
    ) -> None:
        self.app = app
        self.host = host
        self.port = port
        self.watch_web = bool(watch_web)
        self.boot_id = uuid.uuid4().hex[:10]
        self._server: Optional[asyncio.AbstractServer] = None
        self._reload_task: Optional[asyncio.Task[Any]] = None

    async def start(self) -> tuple[str, int]:
        """Bind and start listening. Returns the actual ``(host, port)``."""
        self._server = await asyncio.start_server(
            self._handle_client,
            self.host,
            self.port,
            limit=1024 * 1024,
        )
        sock = self._server.sockets[0]
        addr = sock.getsockname()
        self.host = addr[0]
        self.port = addr[1]
        return self.host, self.port

    async def stop(self) -> None:
        """Close all WebSocket clients, readers, and the listening socket."""
        if self._reload_task is not None:
            self._reload_task.cancel()
            try:
                await self._reload_task
            except asyncio.CancelledError:
                pass
            self._reload_task = None
        await self.app.ws_hub.close_all()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        self.app.close_readers()

    def _snapshot_web_mtimes(self) -> dict[Path, int]:
        mtimes: dict[Path, int] = {}
        web_dir = self.app.web_dir
        if not web_dir.is_dir():
            return mtimes
        for ext in ("*.html", "*.css", "*.js", "*.mjs"):
            for p in web_dir.rglob(ext):
                try:
                    mtimes[p] = p.stat().st_mtime_ns
                except OSError:
                    continue
        return mtimes

    async def _watch_web_files(self) -> None:
        prev = self._snapshot_web_mtimes()
        while True:
            await asyncio.sleep(0.4)
            curr = self._snapshot_web_mtimes()
            if curr != prev:
                prev = curr
                payload = b"RLOD" + json_bytes({"ts": time.time(), "boot_id": self.boot_id})
                try:
                    await self.app.ws_hub.broadcast_binary(payload)
                except Exception:
                    pass

    async def serve_forever(self) -> None:
        if self._server is None:
            await self.start()
        if self.watch_web and self._reload_task is None:
            self._reload_task = asyncio.create_task(self._watch_web_files())
        assert self._server is not None
        async with self._server:
            await self._server.serve_forever()

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await _read_http_request(reader)
            if req is None:
                return
            method, raw_target, headers, body = req

            parsed = urllib.parse.urlsplit(raw_target)
            path = parsed.path

            # WebSocket upgrade endpoint
            if path == "/ws/live" and headers.get("upgrade", "").lower() == "websocket":
                await self.app.ws_hub.handle_connection(reader, writer, headers)
                return

            if method == "OPTIONS":
                writer.write(_build_response(204, b""))
                await writer.drain()
                return

            response = self._dispatch(method, path, parsed.query, body)
            writer.write(response)
            await writer.drain()
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("HTTP handler error: %s", exc)
            try:
                err = json_bytes({"error": "internal_error", "message": str(exc)})
                writer.write(_build_response(500, err, "application/json; charset=utf-8"))
                await writer.drain()
            except Exception:
                pass
        finally:
            try:
                if not writer.is_closing():
                    writer.close()
                    await writer.wait_closed()
            except Exception:
                pass

    def _dispatch(self, method: str, path: str, query: str, body: bytes) -> bytes:
        # API routes
        if path == "/api/health":
            if method != "GET":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            payload = {
                "status": "ok",
                "version": SERVER_VERSION,
                "live_clients": self.app.ws_hub.client_count,
            }
            if self.watch_web:
                payload["boot_id"] = self.boot_id
                payload["reload"] = True
            return _build_response(200, json_bytes(payload), "application/json; charset=utf-8")

        if path == "/api/examples" or path == "/api/examples/random":
            if method != "GET":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            qs = urllib.parse.parse_qs(query or "")
            digit: Optional[int] = None
            if "digit" in qs and qs["digit"][0] not in ("", "all"):
                try:
                    d = int(qs["digit"][0])
                    if 0 <= d <= 9:
                        digit = d
                except ValueError:
                    digit = None
            count = 20
            if "count" in qs:
                try:
                    count = max(1, min(60, int(qs["count"][0])))
                except ValueError:
                    count = 20
            offset = 0
            if "offset" in qs:
                try:
                    offset = max(0, int(qs["offset"][0]))
                except ValueError:
                    offset = 0
            payload = self.app.get_examples(
                digit=digit,
                count=count,
                offset=offset,
                random_pick=(path == "/api/examples/random"),
            )
            return _build_response(200, json_bytes(payload), "application/json; charset=utf-8")

        if path == "/api/runs":
            if method != "GET":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            return _build_response(200, json_bytes(self.app.list_runs()), "application/json; charset=utf-8")

        m_meta = _RE_RUN_META.match(path)
        if m_meta:
            if method != "GET":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            run_id = urllib.parse.unquote(m_meta.group(1))
            meta = self.app.get_run_meta(run_id)
            if meta is None:
                return _build_response(
                    404,
                    json_bytes({"error": "not_found", "message": f"Run '{run_id}' not found"}),
                    "application/json; charset=utf-8",
                )
            return _build_response(200, json_bytes(meta), "application/json; charset=utf-8")

        m_step = _RE_RUN_STEP.match(path)
        if m_step:
            if method != "GET":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            run_id = urllib.parse.unquote(m_step.group(1))
            step = int(m_step.group(2))
            step_bytes = self.app.get_step_bytes(run_id, step)
            if step_bytes is None:
                return _build_response(
                    404,
                    json_bytes({"error": "not_found", "message": f"Step {step} in run '{run_id}' not found"}),
                    "application/json; charset=utf-8",
                )
            return _build_response(200, step_bytes, "application/octet-stream")

        m_curve = _RE_RUN_EXAMPLE_CURVE.match(path)
        if m_curve:
            if method != "POST":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            run_id = urllib.parse.unquote(m_curve.group(1))
            try:
                parsed_body = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return _build_response(
                    400,
                    json_bytes({"error": "bad_request", "message": f"Invalid JSON: {exc}"}),
                    "application/json; charset=utf-8",
                )
            status, payload = self.app.run_example_curve(run_id, parsed_body)
            return _build_response(status, json_bytes(payload), "application/json; charset=utf-8")

        m_probe = _RE_RUN_PROBE.match(path)
        if m_probe:
            if method != "POST":
                return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")
            run_id = urllib.parse.unquote(m_probe.group(1))
            step = int(m_probe.group(2))
            try:
                parsed_body = json.loads(body.decode("utf-8")) if body else {}
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return _build_response(
                    400,
                    json_bytes({"error": "bad_request", "message": f"Invalid JSON: {exc}"}),
                    "application/json; charset=utf-8",
                )
            status, payload = self.app.run_probe(run_id, step, parsed_body)
            return _build_response(status, json_bytes(payload), "application/json; charset=utf-8")

        # Static file serving
        if method not in ("GET", "HEAD"):
            return _build_response(405, json_bytes({"error": "method_not_allowed"}), "application/json; charset=utf-8")

        status, file_path = self.app.resolve_static_path(path)
        if status == 403:
            return _build_response(403, b"Forbidden\n", "text/plain; charset=utf-8")
        if status != 200 or file_path is None:
            return _build_response(404, b"Not Found\n", "text/plain; charset=utf-8")

        data = file_path.read_bytes() if method == "GET" else b""
        resp = _build_response(200, data, guess_mime(file_path))
        resp = resp.replace(
            b"\r\n\r\n",
            b"\r\nCache-Control: no-store, no-cache, must-revalidate\r\nPragma: no-cache\r\n\r\n",
            1,
        )
        return resp


def serve(
    path_or_dir: Optional[Path | str] = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
    web_dir: Optional[Path | str] = None,
    ws_hub: Optional[WSHub] = None,
    model_registry: Optional[dict[str, Callable[[], Any]]] = None,
    reload: bool = False,
) -> None:
    """Start the nnviz HTTP + WebSocket server (blocking)."""
    watch_web = bool(reload) or os.environ.get("NNVIZ_RELOAD_CHILD") == "1"
    paths = [path_or_dir] if path_or_dir is not None else None
    app = NNVizApp(paths=paths, web_dir=web_dir, ws_hub=ws_hub, model_registry=model_registry)
    server = NNVizServer(app, host=host, port=port, watch_web=watch_web)

    async def _run() -> None:
        bound_host, bound_port = await server.start()
        url = f"http://{bound_host}:{bound_port}/"
        print(f"nnviz v{SERVER_VERSION} serving at {url}")
        runs = app.list_runs()
        if runs:
            print(f"  Discovered {len(runs)} run(s):")
            for r in runs:
                print(f"    - {r['id']} ({r['step_count']} steps, {r['size_bytes']:,} bytes)")
        else:
            print("  No .nnviz runs found yet. Waiting for live streams or run files.")
        print("Press Ctrl+C to stop.")
        if open_browser:
            try:
                webbrowser.open(url)
            except Exception:
                pass
        try:
            await server.serve_forever()
        finally:
            await server.stop()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        print("\nStopped.")
