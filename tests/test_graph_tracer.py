"""Tests for nnviz.graph IR, FX/hook tracing, and Sugiyama-inspired layout."""

from __future__ import annotations

import json
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nnviz.graph import GraphIR, compute_layout, trace_model


def _boxes_overlap(a: dict[str, float], b: dict[str, float]) -> bool:
    """Return True if two axis-aligned rectangles strictly overlap."""
    return (
        a["x"] < b["x"] + b["w"]
        and a["x"] + a["w"] > b["x"]
        and a["y"] < b["y"] + b["h"]
        and a["y"] + a["h"] > b["y"]
    )


def _assert_common_invariants(graph: GraphIR, model: nn.Module) -> None:
    # 1. Valid DAG
    assert graph.validate_dag(), "Traced graph must be a valid DAG"
    assert len(graph.nodes) >= 3
    assert len(graph.edges) >= 2

    # 2. Accurate total param count
    expected_params = sum(p.numel() for p in model.parameters())
    assert graph.total_params == expected_params, (
        f"Expected total_params={expected_params}, got {graph.total_params}"
    )

    # 3. Every node has layout with positive dimensions and no pairwise overlap
    layouts = []
    for n in graph.nodes:
        assert "layout" in n.attrs, f"Node {n.id} missing layout"
        lay = n.attrs["layout"]
        for k in ("x", "y", "w", "h"):
            assert k in lay and math.isfinite(lay[k]), f"Bad layout coord {k} on {n.id}"
        assert lay["w"] > 0 and lay["h"] > 0
        layouts.append((n.id, lay))

    for i in range(len(layouts)):
        for j in range(i + 1, len(layouts)):
            nid_a, box_a = layouts[i]
            nid_b, box_b = layouts[j]
            assert not _boxes_overlap(box_a, box_b), (
                f"Nodes {nid_a} ({box_a}) and {nid_b} ({box_b}) overlap!"
            )

    # 4. Valid edge waypoints and left-to-right topological ordering
    nmap = graph.node_map()
    for e in graph.edges:
        assert e.kind in ("flow", "skip", "concat", "branch"), f"Unexpected edge kind: {e.kind}"
        assert len(e.points) >= 2, f"Edge {e.src}->{e.dst} has fewer than 2 waypoints"
        for pt in e.points:
            assert len(pt) == 2 and math.isfinite(pt[0]) and math.isfinite(pt[1])
        assert nmap[e.src].depth < nmap[e.dst].depth, (
            f"Edge {e.src} (d={nmap[e.src].depth}) -> {e.dst} (d={nmap[e.dst].depth}) violates layering"
        )

    # 5. Exactly one head node on parametric models
    if expected_params > 0:
        heads = [n for n in graph.nodes if n.is_head]
        assert len(heads) == 1, f"Expected 1 head node, got {[h.id for h in heads]}"

    # 6. Bounds cover all nodes and are positive
    assert graph.bounds["w"] > 0 and graph.bounds["h"] > 0
    for n in graph.nodes:
        lay = n.attrs["layout"]
        assert lay["x"] >= graph.bounds["x"]
        assert lay["y"] >= graph.bounds["y"]
        assert lay["x"] + lay["w"] <= graph.bounds["x"] + graph.bounds["w"] + 1e-3
        assert lay["y"] + lay["h"] <= graph.bounds["y"] + graph.bounds["h"] + 1e-3

    # 7. Clean JSON serialization
    payload = graph.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert len(decoded["nodes"]) == len(graph.nodes)
    assert len(decoded["edges"]) == len(graph.edges)


def test_sequential_mlp():
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    x = torch.randn(2, 1, 28, 28)
    graph = compute_layout(trace_model(model, x))

    assert graph.tracer_mode == "fx"
    assert graph.input_shape == [2, 1, 28, 28]
    assert graph.output_shape == [2, 10]
    assert any(n.is_linear for n in graph.nodes)
    assert any(n.is_norm for n in graph.nodes)
    assert any(n.is_activation for n in graph.nodes)
    _assert_common_invariants(graph, model)

    # Check determinism
    graph2 = compute_layout(trace_model(model, x))
    assert graph.to_dict() == graph2.to_dict()


def test_sequential_cnn():
    model = nn.Sequential(
        nn.Conv2d(1, 8, kernel_size=3, padding=1),
        nn.BatchNorm2d(8),
        nn.GELU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 4, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(4 * 14 * 14, 10),
    )
    x = torch.randn(2, 1, 28, 28)
    graph = compute_layout(trace_model(model, x))

    assert graph.tracer_mode == "fx"
    assert graph.input_shape == [2, 1, 28, 28]
    assert graph.output_shape == [2, 10]
    assert sum(1 for n in graph.nodes if n.is_conv) == 2
    assert any(n.is_pool for n in graph.nodes)
    assert any(n.is_linear for n in graph.nodes)
    head = [n for n in graph.nodes if n.is_head][0]
    assert head.is_linear
    _assert_common_invariants(graph, model)


def test_residual_skip_add_network():
    class ResidualBlock(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.act = nn.ReLU()
            self.fc2 = nn.Linear(dim, dim)
            self.out = nn.Linear(dim, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.fc2(self.act(self.fc1(x)))
            y = x + h
            return self.out(y)

    model = ResidualBlock(16)
    x = torch.randn(3, 16)
    graph = compute_layout(trace_model(model, x))

    assert graph.tracer_mode == "fx"
    assert graph.output_shape == [3, 4]
    merges = [n for n in graph.nodes if n.is_merge and n.op_kind == "add"]
    assert len(merges) == 1
    skip_edges = [e for e in graph.edges if e.kind == "skip"]
    assert len(skip_edges) >= 1, f"Expected skip edge, got {[e.kind for e in graph.edges]}"

    # Verify the skip arc clears intermediate nodes vertically (either above or below).
    nmap = graph.node_map()
    skip = skip_edges[0]
    assert len(skip.points) == 4
    arc_y = skip.points[1][1]
    src_d = nmap[skip.src].depth
    dst_d = nmap[skip.dst].depth
    inter_nodes = [n for n in graph.nodes if src_d < n.depth < dst_d]
    assert inter_nodes, "Expected intermediate nodes under skip arc"
    for inode in inter_nodes:
        lay = inode.attrs["layout"]
        assert arc_y < lay["y"] or arc_y > lay["y"] + lay["h"], (
            f"Skip arc y={arc_y} cuts through intermediate node {inode.id} ({lay})"
        )

    _assert_common_invariants(graph, model)


def test_multibranch_split_concat_network():
    class DualBranchNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Conv2d(1, 4, kernel_size=3, padding=1)
            self.b1 = nn.Conv2d(4, 6, kernel_size=1)
            self.b2_a = nn.Conv2d(4, 4, kernel_size=3, padding=1)
            self.b2_b = nn.ReLU()
            self.head = nn.Linear(10 * 8 * 8, 5)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = self.stem(x)
            p1 = self.b1(s)
            p2 = self.b2_b(self.b2_a(s))
            cat = torch.cat([p1, p2], dim=1)
            flat = torch.flatten(cat, 1)
            return self.head(flat)

    model = DualBranchNet()
    x = torch.randn(2, 1, 8, 8)
    graph = compute_layout(trace_model(model, x))

    assert graph.tracer_mode == "fx"
    assert graph.output_shape == [2, 5]
    concat_nodes = [n for n in graph.nodes if n.is_merge and n.op_kind == "concat"]
    assert len(concat_nodes) == 1
    concat_edges = [e for e in graph.edges if e.kind == "concat"]
    assert len(concat_edges) == 2
    branch_edges = [e for e in graph.edges if e.kind == "branch"]
    assert len(branch_edges) == 2

    # Parallel branches should have distinct branch groups.
    nmap = graph.node_map()
    b1_node = next(n for n in graph.nodes if n.name == "b1")
    b2a_node = next(n for n in graph.nodes if n.name == "b2_a")
    assert b1_node.branch_group != b2a_node.branch_group
    # And sit on distinct vertical lanes (no overlap, different center Y).
    cy1 = b1_node.attrs["layout"]["y"] + b1_node.attrs["layout"]["h"] / 2.0
    cy2 = b2a_node.attrs["layout"]["y"] + b2a_node.attrs["layout"]["h"] / 2.0
    assert abs(cy1 - cy2) > 20.0
    assert nmap[concat_nodes[0].id].depth > max(b1_node.depth, b2a_node.depth)

    _assert_common_invariants(graph, model)


def test_dynamic_control_flow_hook_fallback():
    class DynamicNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.fc2 = nn.Linear(16, 16)
            self.fc3 = nn.Linear(16, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.relu(self.fc1(x))
            if h.mean() > -1e9:  # dynamic data-dependent branch forces FX failure
                h = self.fc2(h)
            return self.fc3(h)

    model = DynamicNet()
    x = torch.randn(2, 16)
    graph = compute_layout(trace_model(model, x))

    assert graph.tracer_mode == "hooks"
    assert graph.input_shape == [2, 16]
    assert graph.output_shape == [2, 4]
    names = {n.name for n in graph.nodes}
    assert {"fc1", "fc2", "fc3"}.issubset(names)
    _assert_common_invariants(graph, model)


def test_custom_module_and_nested_sequential():
    class Standardize(nn.Module):
        def __init__(self, mean: float = 0.1307, std: float = 0.3081):
            super().__init__()
            self.register_buffer("mean", torch.tensor(mean))
            self.register_buffer("std", torch.tensor(std))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return (x - self.mean) / self.std

    model = nn.Sequential(
        Standardize(),
        nn.Conv2d(1, 8, kernel_size=5, padding=2),
        nn.BatchNorm2d(8),
        nn.GELU(),
        nn.MaxPool2d(2),
        nn.Dropout(p=0.2),
        nn.Flatten(),
        nn.Linear(8 * 14 * 14, 32),
        nn.GELU(),
        nn.Linear(32, 10),
    )
    x = torch.rand(4, 1, 28, 28)
    graph = compute_layout(trace_model(model, x))
    assert graph.tracer_mode == "fx"
    assert graph.output_shape == [4, 10]
    _assert_common_invariants(graph, model)


if __name__ == "__main__":
    for fn in (
        test_sequential_mlp,
        test_sequential_cnn,
        test_residual_skip_add_network,
        test_multibranch_split_concat_network,
        test_dynamic_control_flow_hook_fallback,
        test_custom_module_and_nested_sequential,
    ):
        fn()
        print(f"PASS {fn.__name__}")
    print("ALL 6 TESTS PASSED")
