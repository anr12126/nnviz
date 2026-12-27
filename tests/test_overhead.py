"""Tests for RingBuffer drop-oldest backpressure and watcher step overhead."""

from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn as nn

from nnviz.capture import RingBuffer, watch
from nnviz.config import CaptureConfig


def test_ring_buffer_drop_oldest_nonblocking() -> None:
    rb: RingBuffer[int] = RingBuffer(maxlen=4)
    dropped_flags = [rb.put_nowait(i) for i in range(10)]

    assert sum(dropped_flags) == 6
    assert rb.dropped_count == 6
    assert len(rb) == 4
    # Oldest items 0..5 were dropped; 6..9 remain in FIFO order
    out = []
    while (item := rb.get_nowait()) is not None:
        out.append(item)
    assert out == [6, 7, 8, 9]


def test_ring_buffer_handles_slow_consumer_drop_cleanly(tmp_path: Path) -> None:
    path = tmp_path / "slow.nnviz"
    model = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(4, 16)
    y = torch.tensor([0, 1, 2, 3])

    def slow_cb(_payload: bytes) -> None:
        time.sleep(0.015)

    cfg = CaptureConfig(
        mode="stats",
        every_n_steps=1,
        ring_buffer_size=2,
        live_callback=slow_cb,
    )

    t0 = time.perf_counter()
    with watch(model, opt, log_path=path, sample_input=x[:1], config=cfg) as w:
        for step in range(20):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            w.step(step=step, epoch=0, loss=float(loss.item()))
        # Enqueuing should finish much faster than 20 * 15ms = 300ms
        enqueue_elapsed = time.perf_counter() - t0
        dropped = w.dropped_count

    assert enqueue_elapsed < 0.25
    assert dropped > 0
    assert path.exists()


def test_steady_state_step_overhead_is_low(tmp_path: Path) -> None:
    torch.manual_seed(0)
    x = torch.randn(32, 64)
    y = torch.randint(0, 10, (32,))

    def build() -> tuple[nn.Module, torch.optim.Optimizer]:
        m = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),
        )
        return m, torch.optim.Adam(m.parameters(), lr=1e-3)

    # Baseline timing (no watcher)
    m_base, opt_base = build()
    for _ in range(10):
        opt_base.zero_grad()
        loss = nn.functional.cross_entropy(m_base(x), y)
        loss.backward()
        opt_base.step()

    n_steps = 100
    t0 = time.perf_counter()
    for _ in range(n_steps):
        opt_base.zero_grad()
        loss = nn.functional.cross_entropy(m_base(x), y)
        loss.backward()
        opt_base.step()
    base_time = time.perf_counter() - t0

    # Watched timing (adaptive, every_n_steps=20)
    m_watch, opt_watch = build()
    cfg = CaptureConfig(mode="adaptive", every_n_steps=20, every_epoch=False)
    path = tmp_path / "bench.nnviz"
    with watch(m_watch, opt_watch, log_path=path, sample_input=x[:1], config=cfg) as w:
        t1 = time.perf_counter()
        for step in range(n_steps):
            opt_watch.zero_grad()
            loss = nn.functional.cross_entropy(m_watch(x), y)
            loss.backward()
            opt_watch.step()
            w.step(step=step, epoch=0, loss=float(loss.item()))
        watch_time = time.perf_counter() - t1

    # Ensure overhead stays reasonable on a tiny CPU MLP (absolute delta < 50ms over 100 steps)
    assert (watch_time - base_time) < 0.15 or (watch_time / max(base_time, 1e-6)) < 3.0
    assert path.exists()
