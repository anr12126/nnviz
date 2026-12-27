"""Deterministic Sugiyama-inspired left-to-right layered DAG layout."""

from __future__ import annotations

from collections import defaultdict, deque

from .ir import EdgeIR, GraphIR, NodeIR

_NODE_SIZES: dict[str, tuple[float, float]] = {
    "input": (82.0, 52.0),
    "output": (82.0, 52.0),
    "conv": (144.0, 82.0),
    "linear": (132.0, 74.0),
    "norm": (100.0, 48.0),
    "activation": (104.0, 54.0),
    "pool": (108.0, 58.0),
    "dropout": (92.0, 44.0),
    "flatten": (96.0, 46.0),
    "reshape": (96.0, 46.0),
    "embedding": (124.0, 68.0),
    "add": (54.0, 54.0),
    "mul": (54.0, 54.0),
    "concat": (58.0, 58.0),
    "split": (58.0, 58.0),
    "identity": (76.0, 42.0),
}
_DEFAULT_SIZE = (108.0, 54.0)

_H_GAP = 72.0
_V_GAP = 58.0
_SKIP_MARGIN = 44.0
_SKIP_LANE_STEP = 26.0
_PAD_X = 76.0
_PAD_Y = 84.0


def _node_size(node: NodeIR) -> tuple[float, float]:
    if node.is_merge and node.op_kind not in ("add", "mul", "concat"):
        return (54.0, 54.0)
    if node.is_conv:
        return _NODE_SIZES["conv"]
    if node.is_linear:
        return _NODE_SIZES["linear"]
    return _NODE_SIZES.get(node.op_kind, _DEFAULT_SIZE)


def _ensure_depths(nodes: list[NodeIR], edges: list[EdgeIR]) -> None:
    """Guarantee every edge (u, v) satisfies depth[u] < depth[v]."""
    nmap = {n.id: n for n in nodes}
    adj: dict[str, list[str]] = {n.id: [] for n in nodes}
    indeg: dict[str, int] = {n.id: 0 for n in nodes}
    for e in edges:
        if e.src in nmap and e.dst in nmap:
            adj[e.src].append(e.dst)
            indeg[e.dst] += 1

    depth: dict[str, int] = {n.id: 0 for n in nodes}
    q = deque([nid for nid, deg in indeg.items() if deg == 0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if depth[u] + 1 > depth[v]:
                depth[v] = depth[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    for n in nodes:
        n.depth = depth.get(n.id, 0)


def compute_layout(graph: GraphIR) -> GraphIR:
    """Compute deterministic left-to-right Sugiyama-inspired layout for graph.

    Populates:
      - `node.attrs["layout"] = {"x": float, "y": float, "w": float, "h": float}`
      - `edge.points = [[x, y], ...]`
      - `graph.bounds = {"x": float, "y": float, "w": float, "h": float}`

    Returns the same `GraphIR` instance (mutated in place).
    """
    nodes = graph.nodes
    edges = graph.edges
    if not nodes:
        graph.bounds = {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0}
        return graph

    _ensure_depths(nodes, edges)
    nmap = {n.id: n for n in nodes}
    orig_idx = {n.id: i for i, n in enumerate(nodes)}

    in_adj: dict[str, list[str]] = defaultdict(list)
    out_adj: dict[str, list[str]] = defaultdict(list)
    for e in edges:
        if e.src in nmap and e.dst in nmap:
            out_adj[e.src].append(e.dst)
            in_adj[e.dst].append(e.src)

    # Group nodes into depth columns.
    cols_map: dict[int, list[NodeIR]] = defaultdict(list)
    for n in nodes:
        cols_map[n.depth].append(n)
    col_keys = sorted(cols_map.keys())
    columns: list[list[NodeIR]] = [
        sorted(cols_map[k], key=lambda n: (n.branch_group, orig_idx[n.id]))
        for k in col_keys
    ]

    # Compute node sizes.
    sizes: dict[str, tuple[float, float]] = {n.id: _node_size(n) for n in nodes}

    # Barycenter ordering sweeps to reduce crossings on branches.
    order_pos: dict[str, float] = {}
    for col in columns:
        for i, n in enumerate(col):
            order_pos[n.id] = float(i)

    def _barycenter(nid: str, neighbors: list[str]) -> float:
        if not neighbors:
            return order_pos[nid]
        return sum(order_pos[nb] for nb in neighbors) / len(neighbors)

    for _ in range(3):
        # Forward sweep (order by predecessors).
        for col in columns[1:]:
            col.sort(key=lambda n: (_barycenter(n.id, in_adj[n.id]), n.branch_group, orig_idx[n.id]))
            for i, n in enumerate(col):
                order_pos[n.id] = float(i)
        # Backward sweep (order by successors).
        for col in reversed(columns[:-1]):
            col.sort(key=lambda n: (_barycenter(n.id, out_adj[n.id]), n.branch_group, orig_idx[n.id]))
            for i, n in enumerate(col):
                order_pos[n.id] = float(i)

    # Compute x coordinates per column.
    col_widths = [max(sizes[n.id][0] for n in col) for col in columns]
    col_x: list[float] = []
    cursor_x = 0.0
    for cw in col_widths:
        col_x.append(cursor_x)
        cursor_x += cw + _H_GAP

    # Compute y coordinates per column with parallel lanes centered around y = 0.
    coords: dict[str, list[float]] = {}  # nid -> [x, y, w, h]
    col_idx_by_node: dict[str, int] = {}
    for ci, col in enumerate(columns):
        cw = col_widths[ci]
        total_h = sum(sizes[n.id][1] for n in col) + _V_GAP * max(0, len(col) - 1)
        cursor_y = -total_h / 2.0
        for n in col:
            w, h = sizes[n.id]
            x = col_x[ci] + (cw - w) / 2.0
            y = cursor_y
            coords[n.id] = [x, y, w, h]
            col_idx_by_node[n.id] = ci
            cursor_y += h + _V_GAP

    # Align single-child branch chains cleanly on their branch lane so multi-column
    # parallel branches stay visually straight instead of zigzagging toward y = 0.
    group_ys: dict[int, list[float]] = defaultdict(list)
    for n in nodes:
        if n.branch_group > 0:
            _, y, _, h = coords[n.id]
            group_ys[n.branch_group].append(y + h / 2.0)

    # Determine lane center for each branch_group that appears across >1 column.
    if group_ys:
        # Only shift groups that share at least one column with another node,
        # or have predecessors/successors in a parallel group.
        for ci, col in enumerate(columns):
            if len(col) == 1:
                n = col[0]
                if n.branch_group > 0:
                    target_cy = sum(group_ys[n.branch_group]) / len(group_ys[n.branch_group])
                    x, _, w, h = coords[n.id]
                    coords[n.id] = [x, target_cy - h / 2.0, w, h]

    # Route edge waypoints.
    edge_points: list[list[list[float]]] = []
    skip_above_count = 0
    skip_below_count = 0

    for e in edges:
        sx, sy, sw, sh = coords[e.src]
        dx, dy, dw, dh = coords[e.dst]
        start_x = sx + sw
        start_y = sy + sh / 2.0
        end_x = dx
        end_y = dy + dh / 2.0

        src_ci = col_idx_by_node[e.src]
        dst_ci = col_idx_by_node[e.dst]

        is_long_skip = (e.kind == "skip") or (dst_ci - src_ci > 1)
        if is_long_skip:
            # Find vertical envelope of all intermediate columns/nodes strictly between src and dst.
            lo_ci = min(src_ci, dst_ci)
            hi_ci = max(src_ci, dst_ci)
            inter_nodes = [
                n for ci in range(lo_ci + 1, hi_ci) for n in columns[ci]
            ]
            if inter_nodes:
                min_top = min(coords[n.id][1] for n in inter_nodes)
                max_bot = max(coords[n.id][1] + coords[n.id][3] for n in inter_nodes)
            else:
                min_top = min(sy, dy)
                max_bot = max(sy + sh, dy + dh)

            # First skip arc goes cleanly above; alternate below for subsequent overlapping skips.
            if skip_above_count <= skip_below_count:
                arc_y = min(min_top, sy, dy) - _SKIP_MARGIN - skip_above_count * _SKIP_LANE_STEP
                skip_above_count += 1
                anchor_sx = sx + sw / 2.0
                anchor_sy = sy
                anchor_dx = dx + dw / 2.0
                anchor_dy = dy
            else:
                arc_y = max(max_bot, sy + sh, dy + dh) + _SKIP_MARGIN + skip_below_count * _SKIP_LANE_STEP
                skip_below_count += 1
                anchor_sx = sx + sw / 2.0
                anchor_sy = sy + sh
                anchor_dx = dx + dw / 2.0
                anchor_dy = dy + dh

            pts = [
                [anchor_sx, anchor_sy],
                [anchor_sx, arc_y],
                [anchor_dx, arc_y],
                [anchor_dx, anchor_dy],
            ]
        elif abs(start_y - end_y) < 1.0:
            pts = [[start_x, start_y], [end_x, end_y]]
        else:
            mid_x = (start_x + end_x) / 2.0
            pts = [
                [start_x, start_y],
                [mid_x, start_y],
                [mid_x, end_y],
                [end_x, end_y],
            ]
        edge_points.append(pts)

    # Compute raw bounding box over all nodes and edge waypoints.
    min_x = min(c[0] for c in coords.values())
    min_y = min(c[1] for c in coords.values())
    max_x = max(c[0] + c[2] for c in coords.values())
    max_y = max(c[1] + c[3] for c in coords.values())
    for pts in edge_points:
        for px, py in pts:
            min_x = min(min_x, px)
            min_y = min(min_y, py)
            max_x = max(max_x, px)
            max_y = max(max_y, py)

    # Shift everything so top-left starts at (_PAD_X, _PAD_Y).
    shift_x = _PAD_X - min_x
    shift_y = _PAD_Y - min_y

    for n in nodes:
        x, y, w, h = coords[n.id]
        n.attrs["layout"] = {
            "x": round(x + shift_x, 2),
            "y": round(y + shift_y, 2),
            "w": round(w, 2),
            "h": round(h, 2),
        }

    for e, pts in zip(edges, edge_points):
        e.points = [[round(px + shift_x, 2), round(py + shift_y, 2)] for px, py in pts]

    graph.bounds = {
        "x": 0.0,
        "y": 0.0,
        "w": round((max_x - min_x) + 2.0 * _PAD_X, 2),
        "h": round((max_y - min_y) + 2.0 * _PAD_Y, 2),
    }
    return graph
