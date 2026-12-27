"""Pure-stdlib asyncio RFC 6455 WebSocket handler and broadcast hub."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import struct
from typing import Any, Mapping, Optional, Union

logger = logging.getLogger(__name__)

WS_MAGIC = "258EAFA5-E914-47DA-95AA-C5AB0DF85AB9"

OP_CONT = 0x0
OP_TEXT = 0x1
OP_BINARY = 0x2
OP_CLOSE = 0x8
OP_PING = 0x9
OP_PONG = 0xA

TAG_META = b"META"
TAG_LIVE = b"LIVE"

MAX_FRAME_SIZE = 32 * 1024 * 1024  # 32 MiB safety cap


def compute_accept_key(sec_websocket_key: str) -> str:
    """Compute the RFC 6455 Sec-WebSocket-Accept response header value."""
    raw = (sec_websocket_key.strip() + WS_MAGIC).encode("ascii")
    return base64.b64encode(hashlib.sha1(raw).digest()).decode("ascii")


def encode_frame(payload: bytes, opcode: int = OP_BINARY, fin: bool = True) -> bytes:
    """Encode an unmasked server-to-client RFC 6455 WebSocket frame."""
    first = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    if length < 126:
        header = struct.pack("!BB", first, length)
    elif length < 65536:
        header = struct.pack("!BBH", first, 126, length)
    else:
        header = struct.pack("!BBQ", first, 127, length)
    return header + payload


def unmask_bytes(data: bytes, mask: bytes) -> bytes:
    """Apply a 4-byte RFC 6455 masking key to payload bytes."""
    if not data:
        return b""
    m0, m1, m2, m3 = mask
    out = bytearray(len(data))
    for i, b in enumerate(data):
        out[i] = b ^ (m0, m1, m2, m3)[i & 3]
    return bytes(out)


async def read_frame(reader: asyncio.StreamReader) -> Optional[tuple[int, bytes]]:
    """Read a single (possibly fragmented) RFC 6455 frame from a client.

    Returns ``(opcode, payload_bytes)`` or ``None`` on EOF.
    Raises ``ValueError`` on malformed or oversized frames.
    """
    fragments: list[bytes] = []
    message_opcode: Optional[int] = None

    while True:
        try:
            head = await reader.readexactly(2)
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None

        b0, b1 = head[0], head[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F

        try:
            if length == 126:
                ext = await reader.readexactly(2)
                (length,) = struct.unpack("!H", ext)
            elif length == 127:
                ext = await reader.readexactly(8)
                (length,) = struct.unpack("!Q", ext)

            if length > MAX_FRAME_SIZE:
                raise ValueError(f"WebSocket frame too large: {length} bytes")

            mask = await reader.readexactly(4) if masked else b""
            payload = await reader.readexactly(length) if length else b""
        except (asyncio.IncompleteReadError, ConnectionError, OSError):
            return None

        if masked:
            payload = unmask_bytes(payload, mask)

        # Control frames (ping/pong/close) cannot be fragmented and may arrive
        # between fragments of a data message.
        if opcode >= 0x8:
            return opcode, payload

        if opcode != OP_CONT:
            message_opcode = opcode
            fragments = [payload]
        else:
            if message_opcode is None:
                raise ValueError("Unexpected WebSocket continuation frame")
            fragments.append(payload)

        if fin:
            return (message_opcode if message_opcode is not None else OP_BINARY), b"".join(fragments)


def _to_json_bytes(meta: Union[Mapping[str, Any], str, bytes]) -> bytes:
    if isinstance(meta, bytes):
        return meta
    if isinstance(meta, str):
        return meta.encode("utf-8")
    return json.dumps(meta, separators=(",", ":")).encode("utf-8")


class WSHub:
    """Broadcast hub managing connected RFC 6455 WebSocket clients."""

    def __init__(self) -> None:
        self._clients: set[asyncio.StreamWriter] = set()
        self._meta_bytes: Optional[bytes] = None
        self._last_step_bytes: Optional[bytes] = None

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def set_meta(self, meta: Union[Mapping[str, Any], str, bytes]) -> None:
        """Store the JSON manifest sent as ``b'META' + json`` on client connect."""
        self._meta_bytes = _to_json_bytes(meta)

    async def _send_raw(self, writer: asyncio.StreamWriter, frame: bytes) -> bool:
        try:
            writer.write(frame)
            await writer.drain()
            return True
        except (ConnectionError, OSError, RuntimeError):
            return False

    async def broadcast_binary(self, data: bytes) -> int:
        """Broadcast a binary WebSocket frame to all connected clients.

        Returns the number of clients that received the frame.
        """
        if not self._clients:
            return 0
        frame = encode_frame(data, OP_BINARY)
        clients = list(self._clients)
        results = await asyncio.gather(
            *(self._send_raw(w, frame) for w in clients),
            return_exceptions=True,
        )
        sent = 0
        for writer, ok in zip(clients, results):
            if ok is True:
                sent += 1
            else:
                self._clients.discard(writer)
                _safe_close(writer)
        return sent

    async def broadcast_meta(self, meta: Union[Mapping[str, Any], str, bytes]) -> int:
        """Store manifest and broadcast ``b'META' + utf8_json`` to all clients."""
        self._meta_bytes = _to_json_bytes(meta)
        return await self.broadcast_binary(TAG_META + self._meta_bytes)

    async def broadcast_step(self, payload_bytes: bytes) -> int:
        """Broadcast ``b'LIVE' + raw_uncompressed_step_payload`` to all clients."""
        self._last_step_bytes = payload_bytes
        return await self.broadcast_binary(TAG_LIVE + payload_bytes)

    def broadcast_step_threadsafe(
        self, payload_bytes: bytes, loop: asyncio.AbstractEventLoop
    ) -> None:
        """Schedule ``broadcast_step`` from a non-event-loop thread."""
        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self.broadcast_step(payload_bytes))
            )
        except RuntimeError:
            pass

    def broadcast_meta_threadsafe(
        self, meta: Union[Mapping[str, Any], str, bytes], loop: asyncio.AbstractEventLoop
    ) -> None:
        """Schedule ``broadcast_meta`` from a non-event-loop thread."""
        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.create_task(self.broadcast_meta(meta))
            )
        except RuntimeError:
            pass

    async def handle_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        headers: Mapping[str, str],
    ) -> None:
        """Complete the RFC 6455 HTTP upgrade and service a client connection."""
        key = headers.get("sec-websocket-key")
        if not key:
            body = b"Missing Sec-WebSocket-Key header\n"
            resp = (
                "HTTP/1.1 400 Bad Request\r\n"
                "Content-Type: text/plain; charset=utf-8\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("latin-1") + body
            writer.write(resp)
            await writer.drain()
            _safe_close(writer)
            return

        accept = compute_accept_key(key)
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "\r\n"
        ).encode("latin-1")
        writer.write(handshake)
        await writer.drain()

        self._clients.add(writer)
        try:
            # Send manifest immediately on connect if available.
            if self._meta_bytes is not None:
                ok = await self._send_raw(writer, encode_frame(TAG_META + self._meta_bytes, OP_BINARY))
                if not ok:
                    return

            while True:
                msg = await read_frame(reader)
                if msg is None:
                    break
                opcode, payload = msg
                if opcode == OP_PING:
                    ok = await self._send_raw(writer, encode_frame(payload, OP_PONG))
                    if not ok:
                        break
                elif opcode == OP_CLOSE:
                    # Echo close code if present.
                    close_payload = payload[:2] if len(payload) >= 2 else b""
                    await self._send_raw(writer, encode_frame(close_payload, OP_CLOSE))
                    break
                elif opcode in (OP_PONG, OP_TEXT, OP_BINARY):
                    # Currently live WS stream is server-push; ignore client data frames.
                    continue
        except ValueError as exc:
            logger.debug("WebSocket protocol error: %s", exc)
        except Exception as exc:  # pragma: no cover - defensive
            logger.debug("WebSocket handler closed unexpectedly: %s", exc)
        finally:
            self._clients.discard(writer)
            _safe_close(writer)

    async def close_all(self) -> None:
        """Send close frames to all connected clients and clear the hub."""
        clients = list(self._clients)
        self._clients.clear()
        close_frame = encode_frame(struct.pack("!H", 1001), OP_CLOSE)
        for writer in clients:
            try:
                writer.write(close_frame)
                await writer.drain()
            except Exception:
                pass
            _safe_close(writer)


def _safe_close(writer: asyncio.StreamWriter) -> None:
    try:
        if not writer.is_closing():
            writer.close()
    except Exception:
        pass
