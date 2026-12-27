"""Tests for pure-stdlib asyncio HTTP/1.1 API, static serving, and RFC 6455 WebSocket hub.

Compatible with both ``pytest`` and stdlib ``python -m unittest``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
import sys
import tempfile
import types
import unittest
import zlib
from pathlib import Path
from typing import Optional

from nnviz.server.app import NNVizApp, normalize_mnist_28x28
from nnviz.server.http_server import NNVizServer
from nnviz.server.ws import OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, compute_accept_key


# ---------------------------------------------------------------------------
# Helpers for building a valid .nnviz v1 fixture file and raw HTTP/WS clients
# ---------------------------------------------------------------------------

def _build_step_payload(step: int, epoch: int, loss: float, raw_blob: bytes = b"\x00\x3c\x00\x40") -> bytes:
    header = {
        "step": step,
        "epoch": epoch,
        "loss": loss,
        "train_acc": 0.5 + 0.1 * step,
        "val_acc": 0.45 + 0.1 * step,
        "lr": 0.001,
        "timestamp_ms": 1000 * (step + 1),
        "dropped_frames": 0,
        "nodes": {
            "fc1": {
                "w_stats": {"min": -1.0, "max": 1.0, "mean": 0.0, "std": 0.5, "l2": 1.2, "zero_frac": 0.0},
                "blobs": {"w": {"offset": 0, "len": len(raw_blob), "dtype": "f16", "shape": [2]}},
            }
        },
    }
    meta_json = json.dumps(header).encode("utf-8")
    pad = (4 - (len(meta_json) % 4)) % 4
    meta_json += b" " * pad
    return struct.pack("<I", len(meta_json)) + meta_json + raw_blob


def _write_nnviz_fixture(path: Path) -> tuple[dict, dict[int, bytes]]:
    meta = {
        "format_version": 1,
        "run_name": "fixture_mlp",
        "model_name": "TinyMLP",
        "created_at": "2026-12-27T00:00:00Z",
        "total_params": 1234,
        "config": {"mode": "adaptive"},
        "graph": {
            "nodes": [{"id": "fc1", "name": "fc1", "op_kind": "linear", "params": 1234}],
            "edges": [],
            "tracer_mode": "fx",
            "total_params": 1234,
        },
        "classes": [str(i) for i in range(10)],
    }
    meta_bytes = json.dumps(meta).encode("utf-8")
    buf = bytearray()
    buf += b"NNVZ" + struct.pack("<HHII", 1, 0, len(meta_bytes), 0)
    buf += meta_bytes

    step_payloads: dict[int, bytes] = {}
    index_entries: list[tuple[int, int, int, int]] = []
    for step in (0, 5):
        payload = _build_step_payload(step=step, epoch=step // 5, loss=1.0 - 0.1 * step)
        step_payloads[step] = payload
        comp = zlib.compress(payload, level=1)
        offset = len(buf)
        chunk = b"STEP" + struct.pack("<IIII", step, step // 5, len(comp), len(payload)) + comp
        buf += chunk
        index_entries.append((step, step // 5, offset, len(chunk)))

    index_offset = len(buf)
    buf += b"INDX" + struct.pack("<I", len(index_entries))
    for step_idx, epoch, off, byte_len in index_entries:
        buf += struct.pack("<IIQI", step_idx, epoch, off, byte_len)
    buf += struct.pack("<Q", index_offset) + b"END!"

    path.write_bytes(bytes(buf))
    return meta, step_payloads


class _MiniReader:
    """Fallback RunReader stub used only if nnviz.storage.reader is not yet present."""

    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        assert raw[:4] == b"NNVZ"
        _, _, meta_len, _ = struct.unpack_from("<HHII", raw, 4)
        self.meta = json.loads(raw[16 : 16 + meta_len].decode("utf-8"))
        idx_off = struct.unpack_from("<Q", raw, len(raw) - 12)[0]
        assert raw[idx_off : idx_off + 4] == b"INDX"
        (count,) = struct.unpack_from("<I", raw, idx_off + 4)
        self._raw = raw
        self.index = []
        pos = idx_off + 8
        self._by_step = {}
        for _ in range(count):
            step_idx, epoch, off, byte_len = struct.unpack_from("<IIQI", raw, pos)
            pos += 20
            self.index.append((step_idx, epoch, off, byte_len))
            self._by_step[step_idx] = (epoch, off, byte_len)

    def read_step_bytes(self, step: int) -> bytes:
        _, off, _ = self._by_step[step]
        _, _, comp_len, _ = struct.unpack_from("<IIII", self._raw, off + 4)
        return zlib.decompress(self._raw[off + 20 : off + 20 + comp_len])

    def timeline(self) -> list[dict]:
        out = []
        for step_idx, epoch, _, _ in self.index:
            p = self.read_step_bytes(step_idx)
            (mlen,) = struct.unpack_from("<I", p, 0)
            hdr = json.loads(p[4 : 4 + mlen].decode("utf-8"))
            out.append({
                "step": step_idx,
                "epoch": epoch,
                "loss": hdr["loss"],
                "train_acc": hdr["train_acc"],
                "val_acc": hdr["val_acc"],
            })
        return out

    def close(self) -> None:
        pass


async def _http_request(
    host: str,
    port: int,
    method: str,
    path: str,
    headers: Optional[dict[str, str]] = None,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection(host, port)
    try:
        hdrs = {"Host": f"{host}:{port}", "Connection": "close"}
        if body:
            hdrs["Content-Length"] = str(len(body))
        if headers:
            hdrs.update(headers)
        lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in hdrs.items()]
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body)
        await writer.drain()

        head_raw = await reader.readuntil(b"\r\n\r\n")
        head_lines = head_raw[:-4].decode("latin-1").split("\r\n")
        status = int(head_lines[0].split(" ", 2)[1])
        resp_headers: dict[str, str] = {}
        for line in head_lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                resp_headers[k.strip().lower()] = v.strip()

        cl = int(resp_headers.get("content-length", "0"))
        resp_body = await reader.readexactly(cl) if cl > 0 else await reader.read()
        return status, resp_headers, resp_body
    finally:
        writer.close()
        await writer.wait_closed()


def _ws_client_frame(opcode: int, payload: bytes) -> bytes:
    mask = os.urandom(4)
    first = 0x80 | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, 0x80 | length)
    elif length < 65536:
        header = struct.pack("!BBH", first, 0x80 | 126, length)
    else:
        header = struct.pack("!BBQ", first, 0x80 | 127, length)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return header + mask + masked


async def _ws_read_server_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    b0, b1 = await reader.readexactly(2)
    opcode = b0 & 0x0F
    assert (b1 & 0x80) == 0, "Server frames must not be masked"
    length = b1 & 0x7F
    if length == 126:
        (length,) = struct.unpack("!H", await reader.readexactly(2))
    elif length == 127:
        (length,) = struct.unpack("!Q", await reader.readexactly(8))
    payload = await reader.readexactly(length) if length else b""
    return opcode, payload


def _make_static_dir(tmp_path: Path) -> Path:
    web = tmp_path / "web"
    (web / "css").mkdir(parents=True)
    (web / "js").mkdir(parents=True)
    (web / "index.html").write_text("<!doctype html><html><body>nnviz</body></html>", encoding="utf-8")
    (web / "css" / "tokens.css").write_text(":root { --paper: #F5F2EB; }", encoding="utf-8")
    (web / "js" / "main.js").write_text("export const ok = true;", encoding="utf-8")
    (web / "logo.svg").write_text("<svg xmlns='http://www.w3.org/2000/svg'></svg>", encoding="utf-8")
    (web / "data.json").write_text('{"ok": true}', encoding="utf-8")
    (tmp_path / "secret.txt").write_text("TOP_SECRET", encoding="utf-8")
    return web


class _ReaderStubContext:
    """Install a lightweight RunReader stub only when nnviz.storage.reader isn't importable."""

    def __enter__(self) -> None:
        self._installed = False
        try:
            import nnviz.storage.reader  # noqa: F401
        except ImportError:
            mod = types.ModuleType("nnviz.storage.reader")
            mod.RunReader = _MiniReader  # type: ignore[attr-defined]
            sys.modules["nnviz.storage.reader"] = mod
            self._installed = True

    def __exit__(self, *args: object) -> None:
        if self._installed:
            sys.modules.pop("nnviz.storage.reader", None)


class TestServerAndWebSocket(unittest.TestCase):
    def test_health_static_mime_cors_and_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            web = _make_static_dir(Path(d))

            async def _run() -> None:
                app = NNVizApp(paths=[], web_dir=web)
                server = NNVizServer(app, host="127.0.0.1", port=0)
                host, port = await server.start()
                try:
                    # /api/health
                    status, hdrs, body = await _http_request(host, port, "GET", "/api/health")
                    self.assertEqual(status, 200)
                    self.assertIn("application/json", hdrs["content-type"])
                    self.assertEqual(hdrs.get("access-control-allow-origin"), "*")
                    data = json.loads(body.decode("utf-8"))
                    self.assertEqual(data, {"status": "ok", "version": "0.1.0", "live_clients": 0})

                    # CORS preflight
                    status, hdrs, _ = await _http_request(host, port, "OPTIONS", "/api/runs")
                    self.assertEqual(status, 204)
                    self.assertEqual(hdrs.get("access-control-allow-origin"), "*")
                    self.assertIn("POST", hdrs.get("access-control-allow-methods", ""))

                    # Static files + MIME types
                    cases = [
                        ("/", "text/html", b"nnviz"),
                        ("/css/tokens.css", "text/css", b"--paper"),
                        ("/js/main.js", "application/javascript", b"export const ok"),
                        ("/logo.svg", "image/svg+xml", b"<svg"),
                        ("/data.json", "application/json", b'"ok"'),
                    ]
                    for path, expected_mime, snippet in cases:
                        st, h, b = await _http_request(host, port, "GET", path)
                        self.assertEqual(st, 200, f"GET {path} returned {st}")
                        self.assertIn(expected_mime, h["content-type"], f"{path}: got {h['content-type']}")
                        self.assertIn(snippet, b)

                    # Path traversal attempts
                    for bad in ("/../secret.txt", "/%2e%2e/secret.txt", "/css/../../secret.txt", "/js/..%2f..%2fsecret.txt"):
                        st, _, b = await _http_request(host, port, "GET", bad)
                        self.assertEqual(st, 403, f"Expected 403 for {bad}, got {st}")
                        self.assertNotIn(b"TOP_SECRET", b)

                    # Missing static file
                    st, _, _ = await _http_request(host, port, "GET", "/does-not-exist.js")
                    self.assertEqual(st, 404)
                finally:
                    await server.stop()

            asyncio.run(_run())

    def test_runs_meta_step_and_probe_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as d, _ReaderStubContext():
            tmp_path = Path(d)
            web = _make_static_dir(tmp_path)
            runs_dir = tmp_path / "runs"
            runs_dir.mkdir()
            run_file = runs_dir / "fixture_mlp.nnviz"
            expected_meta, expected_payloads = _write_nnviz_fixture(run_file)

            async def _run() -> None:
                app = NNVizApp(paths=[runs_dir], web_dir=web)
                server = NNVizServer(app, host="127.0.0.1", port=0)
                host, port = await server.start()
                try:
                    # GET /api/runs
                    st, _, body = await _http_request(host, port, "GET", "/api/runs")
                    self.assertEqual(st, 200)
                    runs = json.loads(body.decode("utf-8"))
                    self.assertEqual(len(runs), 1)
                    r = runs[0]
                    self.assertEqual(r["id"], "fixture_mlp")
                    self.assertEqual(r["name"], "fixture_mlp")
                    self.assertEqual(r["model_name"], "TinyMLP")
                    self.assertEqual(r["step_count"], 2)
                    self.assertEqual(r["size_bytes"], run_file.stat().st_size)
                    self.assertEqual(r["created_at"], expected_meta["created_at"])

                    # GET /api/run/{id}/meta
                    st, _, body = await _http_request(host, port, "GET", "/api/run/fixture_mlp/meta")
                    self.assertEqual(st, 200)
                    meta = json.loads(body.decode("utf-8"))
                    self.assertEqual(meta["model_name"], "TinyMLP")
                    self.assertEqual(meta["total_params"], 1234)
                    self.assertEqual(len(meta["timeline"]), 2)
                    self.assertEqual(meta["timeline"][1]["step"], 5)

                    # GET /api/run/{id}/step/{step}
                    st, hdrs, body = await _http_request(host, port, "GET", "/api/run/fixture_mlp/step/5")
                    self.assertEqual(st, 200)
                    self.assertEqual(hdrs["content-type"], "application/octet-stream")
                    self.assertEqual(body, expected_payloads[5])

                    # Missing step / missing run
                    st, _, _ = await _http_request(host, port, "GET", "/api/run/fixture_mlp/step/999")
                    self.assertEqual(st, 404)
                    st, _, _ = await _http_request(host, port, "GET", "/api/run/nope/meta")
                    self.assertEqual(st, 404)

                    # POST /api/run/{id}/step/{step}/probe without registered model builder -> clean 501
                    pixels = [[0.0] * 28 for _ in range(28)]
                    st, hdrs, body = await _http_request(
                        host,
                        port,
                        "POST",
                        "/api/run/fixture_mlp/step/5/probe",
                        headers={"Content-Type": "application/json"},
                        body=json.dumps({"pixels": pixels, "target_class": None}).encode("utf-8"),
                    )
                    self.assertEqual(st, 501)
                    self.assertIn("application/json", hdrs["content-type"])
                    err = json.loads(body.decode("utf-8"))
                    self.assertEqual(err["error"], "probe_unavailable")
                finally:
                    await server.stop()

            asyncio.run(_run())

    def test_websocket_handshake_meta_live_ping_pong_and_close(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            web = _make_static_dir(Path(d))

            async def _run() -> None:
                app = NNVizApp(paths=[], web_dir=web)
                meta_obj = {"run_name": "live_test", "model_name": "DemoNet", "total_params": 42}
                app.ws_hub.set_meta(meta_obj)
                server = NNVizServer(app, host="127.0.0.1", port=0)
                host, port = await server.start()
                try:
                    reader, writer = await asyncio.open_connection(host, port)
                    try:
                        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
                        req = (
                            "GET /ws/live HTTP/1.1\r\n"
                            f"Host: {host}:{port}\r\n"
                            "Upgrade: websocket\r\n"
                            "Connection: Upgrade\r\n"
                            f"Sec-WebSocket-Key: {ws_key}\r\n"
                            "Sec-WebSocket-Version: 13\r\n"
                            "\r\n"
                        ).encode("latin-1")
                        writer.write(req)
                        await writer.drain()

                        resp_raw = await reader.readuntil(b"\r\n\r\n")
                        resp_lines = resp_raw[:-4].decode("latin-1").split("\r\n")
                        self.assertTrue(resp_lines[0].startswith("HTTP/1.1 101"))
                        hdrs = {}
                        for line in resp_lines[1:]:
                            if ":" in line:
                                k, v = line.split(":", 1)
                                hdrs[k.strip().lower()] = v.strip()
                        self.assertEqual(hdrs["upgrade"].lower(), "websocket")
                        self.assertEqual(hdrs["sec-websocket-accept"], compute_accept_key(ws_key))

                        # Initial META frame sent on connect
                        opcode, payload = await _ws_read_server_frame(reader)
                        self.assertEqual(opcode, OP_BINARY)
                        self.assertEqual(payload[:4], b"META")
                        self.assertEqual(json.loads(payload[4:].decode("utf-8")), meta_obj)

                        # Verify live_clients count via /api/health
                        st, _, body = await _http_request(host, port, "GET", "/api/health")
                        self.assertEqual(st, 200)
                        self.assertEqual(json.loads(body.decode("utf-8"))["live_clients"], 1)

                        # Broadcast LIVE binary step payload
                        step_bytes = _build_step_payload(step=3, epoch=1, loss=0.42, raw_blob=b"\x01\x02\x03\x04")
                        sent = await app.ws_hub.broadcast_step(step_bytes)
                        self.assertEqual(sent, 1)
                        opcode, payload = await _ws_read_server_frame(reader)
                        self.assertEqual(opcode, OP_BINARY)
                        self.assertEqual(payload[:4], b"LIVE")
                        self.assertEqual(payload[4:], step_bytes)

                        # Ping -> Pong
                        writer.write(_ws_client_frame(OP_PING, b"ping-data"))
                        await writer.drain()
                        opcode, payload = await _ws_read_server_frame(reader)
                        self.assertEqual(opcode, OP_PONG)
                        self.assertEqual(payload, b"ping-data")

                        # Clean Close handshake
                        writer.write(_ws_client_frame(OP_CLOSE, struct.pack("!H", 1000)))
                        await writer.drain()
                        opcode, payload = await _ws_read_server_frame(reader)
                        self.assertEqual(opcode, OP_CLOSE)
                        self.assertEqual(payload, struct.pack("!H", 1000))
                    finally:
                        writer.close()
                        await writer.wait_closed()

                    # Allow cleanup task to run and confirm client count drops to 0
                    await asyncio.sleep(0.05)
                    self.assertEqual(app.ws_hub.client_count, 0)
                finally:
                    await server.stop()

            asyncio.run(_run())

    def test_normalize_mnist_28x28_centers_and_scales(self) -> None:
        import numpy as np

        # Blank canvas stays blank
        blank = np.zeros((28, 28), dtype=np.float32)
        out_blank = normalize_mnist_28x28(blank)
        self.assertEqual(out_blank.shape, (28, 28))
        self.assertEqual(float(out_blank.max()), 0.0)

        # Off-center small vertical stroke in top-left corner (height 8 px, width 2 px)
        stroke = np.zeros((28, 28), dtype=np.float32)
        stroke[2:10, 3:5] = 1.0
        norm = normalize_mnist_28x28(stroke)
        self.assertEqual(norm.shape, (28, 28))
        self.assertGreater(float(norm.max()), 0.5)

        ys, xs = np.where(norm > 0.05)
        height = int(ys.max() - ys.min() + 1)
        self.assertGreaterEqual(height, 19)
        self.assertLessEqual(height, 21)

        total = float(norm.sum())
        gy, gx = np.mgrid[0:28, 0:28]
        cy = float((gy * norm).sum() / total)
        cx = float((gx * norm).sum() / total)
        self.assertAlmostEqual(cy, 14.0, delta=1.5)
        self.assertAlmostEqual(cx, 14.0, delta=1.5)


if __name__ == "__main__":
    unittest.main()
