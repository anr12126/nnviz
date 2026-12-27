"""Roundtrip tests for the binary .nnviz v1 format and RunReader."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from nnviz.capture import watch
from nnviz.config import CaptureConfig
from nnviz.storage import (
    END_MAGIC,
    FORMAT_VERSION,
    HEADER_MAGIC,
    INDEX_MAGIC,
    STEP_MAGIC,
    BlobPacker,
    RunReader,
    decode_step_payload,
    encode_step_payload,
)


def _make_small_cnn() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(4 * 4 * 4, 5),
    )


def test_binary_header_and_index_exact_layout(tmp_path: Path) -> None:
    path = tmp_path / "run.nnviz"
    model = nn.Sequential(nn.Linear(8, 6), nn.ReLU(), nn.Linear(6, 3))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.randn(4, 8)
    y = torch.tensor([0, 1, 2, 1])

    live_frames: list[bytes] = []
    cfg = CaptureConfig(
        mode="full",
        every_n_steps=1,
        every_epoch=True,
        live_callback=live_frames.append,
    )

    with watch(model, opt, log_path=path, sample_input=x[:1], config=cfg) as w:
        for step in range(4):
            opt.zero_grad()
            out = model(x)
            loss = nn.functional.cross_entropy(out, y)
            loss.backward()
            opt.step()
            w.step(step=step, epoch=step // 2, loss=float(loss.item()), train_acc=0.5, val_acc=0.4)

    raw = path.read_bytes()
    # 16-byte file header check
    magic, version, flags, meta_len, reserved = struct.unpack_from("<4sHHII", raw, 0)
    assert magic == HEADER_MAGIC
    assert version == FORMAT_VERSION
    assert flags == 0
    assert reserved == 0
    manifest = json.loads(raw[16 : 16 + meta_len].decode("utf-8"))
    assert manifest["format_version"] == 1
    assert manifest["total_params"] == sum(p.numel() for p in model.parameters())
    assert "graph" in manifest

    # Trailing index check
    index_offset, end_magic = struct.unpack_from("<Q4s", raw, len(raw) - 12)
    assert end_magic == END_MAGIC
    indx_magic, count = struct.unpack_from("<4sI", raw, index_offset)
    assert indx_magic == INDEX_MAGIC
    assert count == 4

    # First step chunk check + 4-byte aligned JSON header
    chunk_magic, sidx, epoch, comp_len, uncomp_len = struct.unpack_from("<4sIIII", raw, 16 + meta_len)
    assert chunk_magic == STEP_MAGIC
    assert sidx == 0
    assert epoch == 0
    comp = raw[16 + meta_len + 20 : 16 + meta_len + 20 + comp_len]
    payload = zlib.decompress(comp)
    assert len(payload) == uncomp_len
    (step_json_len,) = struct.unpack_from("<I", payload, 0)
    assert (4 + step_json_len) % 4 == 0

    # Live callback received identical raw uncompressed step payloads
    assert len(live_frames) == 4
    with RunReader(path) as reader:
        assert reader.finalized is True
        assert len(reader) == 4
        assert reader.step_indices() == [0, 1, 2, 3]
        for i in range(4):
            assert reader.read_step_bytes(i) == live_frames[i]
            decoded = reader.read_step(i)
            assert decoded["step"] == i
            assert decoded["epoch"] == i // 2
            assert decoded["loss"] is not None
            assert len(decoded["nodes"]) > 0
        timeline = reader.timeline()
        assert len(timeline) == 4
        assert [t["step"] for t in timeline] == [0, 1, 2, 3]


def test_blob_packer_roundtrip_dtypes() -> None:
    packer = BlobPacker()
    f16 = np.linspace(-1.0, 1.0, 13, dtype=np.float16)
    f32 = np.array([1.5, -2.5, 3.25], dtype=np.float32)
    u32 = np.arange(64, dtype=np.uint32)

    blobs_meta = {
        "a": packer.add(f16, dtype="f16"),
        "b": packer.add(f32, dtype="f32"),
        "c": packer.add(u32, dtype="u32"),
    }
    for desc in blobs_meta.values():
        assert desc["offset"] % 4 == 0

    payload = encode_step_payload(
        {"step": 7, "epoch": 1, "nodes": {"n0": {"blobs": blobs_meta}}},
        packer.to_bytes(),
    )
    decoded = decode_step_payload(payload)
    n0 = decoded["nodes"]["n0"]["blobs"]
    assert n0["a"].dtype == np.float16
    assert n0["b"].dtype == np.float32
    assert n0["c"].dtype == np.uint32
    np.testing.assert_allclose(n0["a"], f16)
    np.testing.assert_allclose(n0["b"], f32)
    np.testing.assert_array_equal(n0["c"], u32)


def test_reader_fallback_scan_on_unfinalized_file(tmp_path: Path) -> None:
    path = tmp_path / "live.nnviz"
    model = _make_small_cnn()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(2, 1, 8, 8)
    y = torch.tensor([0, 2])
    cfg = CaptureConfig(mode="stats", every_n_steps=1)

    with watch(model, opt, log_path=path, sample_input=x[:1], config=cfg) as w:
        for step in range(3):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            w.step(step=step, epoch=0, loss=float(loss.item()))

    # Truncate off the trailing index to simulate an unfinalized live file
    raw = path.read_bytes()
    index_offset, _ = struct.unpack_from("<Q4s", raw, len(raw) - 12)
    live_path = tmp_path / "live_unfinalized.nnviz"
    live_path.write_bytes(raw[:index_offset])

    with RunReader(live_path) as reader:
        assert reader.finalized is False
        assert reader.step_indices() == [0, 1, 2]
        step1 = reader.read_step(1)
        assert step1["step"] == 1
        assert len(step1["nodes"]) > 0
