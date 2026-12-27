"""Intermediate representation (IR) dataclasses for traced neural network DAGs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TensorShape:
    """Represents a tensor's shape and dtype."""

    dims: tuple[int, ...]
    dtype: str = "float32"

    @property
    def numel(self) -> int:
        total = 1
        for d in self.dims:
            total *= int(d)
        return total

    @classmethod
    def from_obj(cls, obj: Any) -> TensorShape | None:
        """Create a TensorShape from a torch.Tensor, tuple/list of ints, or None."""
        if obj is None:
            return None
        if isinstance(obj, TensorShape):
            return obj
        if hasattr(obj, "shape") and hasattr(obj, "dtype"):
            dims = tuple(int(d) for d in obj.shape)
            dtype = str(obj.dtype).replace("torch.", "")
            return cls(dims=dims, dtype=dtype)
        if isinstance(obj, (tuple, list)) and all(isinstance(d, int) for d in obj):
            return cls(dims=tuple(obj))
        return None

    def to_list(self) -> list[int]:
        return [int(d) for d in self.dims]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dims": self.to_list(),
            "dtype": self.dtype,
        }


@dataclass
class NodeIR:
    """Single node in the traced computational graph."""

    id: str
    name: str
    op_kind: str
    module_type: str
    params: int = 0
    input_shapes: list[list[int]] = field(default_factory=list)
    output_shapes: list[list[int]] = field(default_factory=list)
    branch_group: int = 0
    depth: int = 0
    attrs: dict[str, Any] = field(default_factory=dict)
    is_activation: bool = False
    is_head: bool = False
    is_conv: bool = False
    is_linear: bool = False
    is_norm: bool = False
    is_pool: bool = False
    is_merge: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "op_kind": self.op_kind,
            "module_type": self.module_type,
            "params": int(self.params),
            "input_shapes": [list(s) for s in self.input_shapes],
            "output_shapes": [list(s) for s in self.output_shapes],
            "branch_group": int(self.branch_group),
            "depth": int(self.depth),
            "attrs": dict(self.attrs),
            "is_activation": bool(self.is_activation),
            "is_head": bool(self.is_head),
            "is_conv": bool(self.is_conv),
            "is_linear": bool(self.is_linear),
            "is_norm": bool(self.is_norm),
            "is_pool": bool(self.is_pool),
            "is_merge": bool(self.is_merge),
        }


@dataclass
class EdgeIR:
    """Directed edge between two nodes in the graph."""

    src: str
    dst: str
    kind: str = "flow"  # "flow" | "skip" | "concat" | "branch"
    tensor_shape: list[int] | None = None
    points: list[list[float]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "tensor_shape": list(self.tensor_shape) if self.tensor_shape is not None else None,
            "points": [[float(x), float(y)] for x, y in self.points],
        }


@dataclass
class GraphIR:
    """Complete traced DAG representation of a PyTorch model."""

    nodes: list[NodeIR] = field(default_factory=list)
    edges: list[EdgeIR] = field(default_factory=list)
    bounds: dict[str, float] = field(
        default_factory=lambda: {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
    )
    tracer_mode: str = "fx"
    input_shape: list[int] | None = None
    output_shape: list[int] | None = None
    total_params: int = 0

    def node_map(self) -> dict[str, NodeIR]:
        return {n.id: n for n in self.nodes}

    def validate_dag(self) -> bool:
        """Return True if all edge endpoints exist and the graph has no cycles."""
        ids = {n.id for n in self.nodes}
        adj: dict[str, list[str]] = {nid: [] for nid in ids}
        indeg: dict[str, int] = {nid: 0 for nid in ids}
        for e in self.edges:
            if e.src not in ids or e.dst not in ids:
                return False
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1
        queue = [nid for nid, deg in indeg.items() if deg == 0]
        visited = 0
        while queue:
            u = queue.pop()
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    queue.append(v)
        return visited == len(ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "bounds": {k: float(v) for k, v in self.bounds.items()},
            "tracer_mode": self.tracer_mode,
            "input_shape": list(self.input_shape) if self.input_shape is not None else None,
            "output_shape": list(self.output_shape) if self.output_shape is not None else None,
            "total_params": int(self.total_params),
        }
