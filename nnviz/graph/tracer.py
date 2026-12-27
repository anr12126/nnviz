"""Graph tracer using torch.fx with automatic eager hook-based lineage fallback."""

from __future__ import annotations

import operator
from collections import deque
from typing import Any

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from .ir import EdgeIR, GraphIR, NodeIR

_ACTIVATION_MODULES = (
    nn.ReLU,
    nn.ReLU6,
    nn.LeakyReLU,
    nn.PReLU,
    nn.ELU,
    nn.SELU,
    nn.GELU,
    nn.SiLU,
    nn.Sigmoid,
    nn.Tanh,
    nn.Softmax,
    nn.LogSoftmax,
    nn.Softplus,
    nn.Softsign,
    nn.Hardtanh,
    nn.Hardsigmoid,
    nn.Hardswish,
    nn.Mish,
)

_CONV_MODULES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)

_LINEAR_MODULES = (nn.Linear, nn.Bilinear)

_NORM_MODULES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
    nn.LocalResponseNorm,
)

_POOL_MODULES = (
    nn.MaxPool1d,
    nn.MaxPool2d,
    nn.MaxPool3d,
    nn.AvgPool1d,
    nn.AvgPool2d,
    nn.AvgPool3d,
    nn.AdaptiveAvgPool1d,
    nn.AdaptiveAvgPool2d,
    nn.AdaptiveAvgPool3d,
    nn.AdaptiveMaxPool1d,
    nn.AdaptiveMaxPool2d,
    nn.AdaptiveMaxPool3d,
)

_DROPOUT_MODULES = (
    nn.Dropout,
    nn.Dropout1d,
    nn.Dropout2d,
    nn.Dropout3d,
    nn.AlphaDropout,
)

_ACTIVATION_FUNCS = {
    F.relu,
    F.relu6,
    F.leaky_relu,
    F.elu,
    F.selu,
    F.gelu,
    F.silu,
    F.sigmoid,
    F.tanh,
    F.softmax,
    F.log_softmax,
    F.softplus,
    F.hardsigmoid,
    F.hardswish,
    F.mish,
    torch.relu,
    torch.sigmoid,
    torch.tanh,
    torch.softmax,
}

_ADD_FUNCS = {
    operator.add,
    operator.iadd,
    torch.add,
}

_MUL_FUNCS = {
    operator.mul,
    operator.imul,
    torch.mul,
}

_CAT_FUNCS = {
    torch.cat,
    torch.concat,
    torch.stack,
}


def _extract_tensors(obj: Any) -> list[torch.Tensor]:
    """Recursively extract torch.Tensor instances from nested structures."""
    out: list[torch.Tensor] = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            out.extend(_extract_tensors(item))
    elif isinstance(obj, dict):
        for item in obj.values():
            out.extend(_extract_tensors(item))
    return out


def _extract_shapes(obj: Any) -> list[list[int]]:
    return [[int(d) for d in t.shape] for t in _extract_tensors(obj)]


def _move_to_device(obj: Any, device: torch.device) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple):
        return tuple(_move_to_device(x, device) for x in obj)
    if isinstance(obj, list):
        return [_move_to_device(x, device) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_to_device(v, device) for k, v in obj.items()}
    return obj


def _get_model_device(model: nn.Module) -> torch.device:
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def _extract_module_attrs(mod: nn.Module) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    if isinstance(mod, nn.Linear):
        attrs["in_features"] = int(mod.in_features)
        attrs["out_features"] = int(mod.out_features)
        attrs["bias"] = mod.bias is not None
    elif isinstance(mod, _CONV_MODULES):
        attrs["in_channels"] = int(mod.in_channels)
        attrs["out_channels"] = int(mod.out_channels)
        attrs["kernel_size"] = list(mod.kernel_size) if isinstance(mod.kernel_size, tuple) else [int(mod.kernel_size)]
        attrs["stride"] = list(mod.stride) if isinstance(mod.stride, tuple) else [int(mod.stride)]
        if isinstance(mod.padding, tuple):
            attrs["padding"] = list(mod.padding)
        else:
            attrs["padding"] = str(mod.padding) if isinstance(mod.padding, str) else [int(mod.padding)]
        attrs["groups"] = int(mod.groups)
        attrs["bias"] = mod.bias is not None
    elif isinstance(mod, _NORM_MODULES):
        if hasattr(mod, "num_features"):
            attrs["num_features"] = int(mod.num_features)
        elif hasattr(mod, "normalized_shape"):
            attrs["normalized_shape"] = [int(d) for d in mod.normalized_shape]
    elif isinstance(mod, _POOL_MODULES):
        if hasattr(mod, "kernel_size"):
            ks = mod.kernel_size
            attrs["kernel_size"] = list(ks) if isinstance(ks, tuple) else int(ks)
        if hasattr(mod, "stride") and mod.stride is not None:
            st = mod.stride
            attrs["stride"] = list(st) if isinstance(st, tuple) else int(st)
        if hasattr(mod, "output_size"):
            osize = mod.output_size
            attrs["output_size"] = list(osize) if isinstance(osize, tuple) else osize
    elif isinstance(mod, _DROPOUT_MODULES):
        attrs["p"] = float(mod.p)
    return attrs


def _classify_module(mod: nn.Module) -> tuple[str, dict[str, bool]]:
    flags = {
        "is_activation": False,
        "is_conv": False,
        "is_linear": False,
        "is_norm": False,
        "is_pool": False,
        "is_merge": False,
    }
    if isinstance(mod, _CONV_MODULES):
        flags["is_conv"] = True
        return "conv", flags
    if isinstance(mod, _LINEAR_MODULES):
        flags["is_linear"] = True
        return "linear", flags
    if isinstance(mod, _NORM_MODULES):
        flags["is_norm"] = True
        return "norm", flags
    if isinstance(mod, _ACTIVATION_MODULES):
        flags["is_activation"] = True
        return "activation", flags
    if isinstance(mod, _POOL_MODULES):
        flags["is_pool"] = True
        return "pool", flags
    if isinstance(mod, _DROPOUT_MODULES):
        return "dropout", flags
    if isinstance(mod, nn.Flatten):
        return "flatten", flags
    if isinstance(mod, nn.Identity):
        return "identity", flags
    if isinstance(mod, nn.Embedding):
        return "embedding", flags
    name_low = mod.__class__.__name__.lower()
    if "norm" in name_low or "standardize" in name_low:
        flags["is_norm"] = True
        return "norm", flags
    if "relu" in name_low or "gelu" in name_low or "silu" in name_low or "act" in name_low:
        flags["is_activation"] = True
        return "activation", flags
    return "module", flags


def _classify_function(target: Any, op_name: str) -> tuple[str, str, dict[str, bool]]:
    flags = {
        "is_activation": False,
        "is_conv": False,
        "is_linear": False,
        "is_norm": False,
        "is_pool": False,
        "is_merge": False,
    }
    raw_name = getattr(target, "__name__", str(target))
    low = raw_name.lower()

    if target in _ADD_FUNCS or low in ("add", "iadd", "__add__", "add_"):
        flags["is_merge"] = True
        return "add", "add", flags
    if target in _MUL_FUNCS or low in ("mul", "imul", "__mul__", "mul_"):
        flags["is_merge"] = True
        return "mul", "mul", flags
    if target in _CAT_FUNCS or low in ("cat", "concat", "stack"):
        flags["is_merge"] = True
        return "concat", raw_name, flags
    if target in _ACTIVATION_FUNCS or any(k in low for k in ("relu", "gelu", "silu", "sigmoid", "tanh", "softmax")):
        flags["is_activation"] = True
        return "activation", raw_name, flags
    if "conv" in low:
        flags["is_conv"] = True
        return "conv", raw_name, flags
    if low == "linear":
        flags["is_linear"] = True
        return "linear", raw_name, flags
    if "pool" in low:
        flags["is_pool"] = True
        return "pool", raw_name, flags
    if "norm" in low:
        flags["is_norm"] = True
        return "norm", raw_name, flags
    if "dropout" in low:
        return "dropout", raw_name, flags
    if low in ("flatten",):
        return "flatten", raw_name, flags
    if low in ("view", "reshape", "permute", "transpose", "squeeze", "unsqueeze", "contiguous"):
        return "reshape", raw_name, flags
    if low in ("split", "chunk", "unbind"):
        return "split", raw_name, flags
    if op_name == "call_method":
        return "op", raw_name, flags
    return "op", raw_name, flags


def _compute_depths(nodes: list[NodeIR], edges: list[EdgeIR]) -> None:
    """Assign topological longest-path depth so edge (u, v) satisfies depth[u] < depth[v]."""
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


def _assign_branch_groups(nodes: list[NodeIR], edges: list[EdgeIR]) -> None:
    """Assign branch_group integers: 0 for trunk, 1..K for parallel branch lanes."""
    nmap = {n.id: n for n in nodes}
    out_adj: dict[str, list[str]] = {n.id: [] for n in nodes}
    in_adj: dict[str, list[str]] = {n.id: [] for n in nodes}
    for e in edges:
        out_adj[e.src].append(e.dst)
        in_adj[e.dst].append(e.src)

    # Reset all groups to 0.
    for n in nodes:
        n.branch_group = 0

    next_group = 1
    # Process fork nodes in topological order.
    ordered = sorted(nodes, key=lambda n: (n.depth, n.id))
    for n in ordered:
        children = out_adj[n.id]
        if len(children) <= 1:
            continue
        # Detect if this is a skip-add bypass (one direct edge jumping to a merge
        # while the other goes through intermediate nodes) vs parallel branches.
        direct_merges = [c for c in children if nmap[c].is_merge and nmap[c].depth - n.depth > 1]
        if len(direct_merges) == 1 and len(children) == 2:
            # Main branch stays on n.branch_group (usually 0); skip edge is tagged separately.
            continue
        # Assign distinct branch groups along each outgoing branch until reconvergence.
        for idx, child in enumerate(children):
            gid = next_group + idx
            cur = child
            visited: set[str] = set()
            while cur and cur not in visited:
                visited.add(cur)
                if len(in_adj[cur]) > 1 or nmap[cur].is_merge or nmap[cur].op_kind == "output":
                    break
                nmap[cur].branch_group = gid
                nxt = out_adj[cur]
                if len(nxt) == 1:
                    cur = nxt[0]
                else:
                    break
        next_group += len(children)


def _classify_edges(nodes: list[NodeIR], edges: list[EdgeIR]) -> None:
    """Classify each edge as flow, branch, concat, or skip."""
    nmap = {n.id: n for n in nodes}
    out_deg: dict[str, int] = {n.id: 0 for n in nodes}
    in_edges_by_dst: dict[str, list[EdgeIR]] = {n.id: [] for n in nodes}
    for e in edges:
        out_deg[e.src] = out_deg.get(e.src, 0) + 1
        in_edges_by_dst[e.dst].append(e)

    for e in edges:
        src = nmap[e.src]
        dst = nmap[e.dst]
        depth_span = dst.depth - src.depth
        if dst.op_kind == "concat":
            e.kind = "concat"
        elif depth_span > 1:
            e.kind = "skip"
        elif dst.is_merge and dst.op_kind in ("add", "mul"):
            # If there are multiple inputs and one has much smaller depth (already caught above),
            # otherwise keep as flow.
            peers = in_edges_by_dst[e.dst]
            if len(peers) > 1 and any(nmap[p.src].depth < src.depth for p in peers):
                e.kind = "flow"
            elif out_deg[e.src] > 1:
                e.kind = "branch"
            else:
                e.kind = "flow"
        elif out_deg[e.src] > 1:
            e.kind = "branch"
        else:
            e.kind = "flow"


def _tag_head_node(nodes: list[NodeIR], edges: list[EdgeIR]) -> None:
    """Mark the final trainable parametric layer leading to output as is_head=True."""
    for n in nodes:
        n.is_head = False

    candidates = [n for n in nodes if (n.is_linear or n.is_conv) and n.params > 0]
    if not candidates:
        candidates = [n for n in nodes if n.op_kind not in ("input", "output", "activation", "dropout")]
    if not candidates:
        return

    # Prefer the deepest linear/conv node; break ties with linear over conv.
    head = max(candidates, key=lambda n: (n.depth, 1 if n.is_linear else 0))
    head.is_head = True


def _finalize_graph(
    nodes: list[NodeIR],
    edges: list[EdgeIR],
    tracer_mode: str,
    input_shape: list[int] | None,
    output_shape: list[int] | None,
    total_params: int,
) -> GraphIR:
    # Deduplicate edges while preserving order.
    deduped: list[EdgeIR] = []
    seen_pairs: set[tuple[str, str]] = set()
    valid_ids = {n.id for n in nodes}
    for e in edges:
        if e.src not in valid_ids or e.dst not in valid_ids or e.src == e.dst:
            continue
        pair = (e.src, e.dst)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        deduped.append(e)

    _compute_depths(nodes, deduped)
    _assign_branch_groups(nodes, deduped)
    _classify_edges(nodes, deduped)
    _tag_head_node(nodes, deduped)

    return GraphIR(
        nodes=nodes,
        edges=deduped,
        tracer_mode=tracer_mode,
        input_shape=input_shape,
        output_shape=output_shape,
        total_params=total_params,
    )


def _trace_with_fx(
    model: nn.Module,
    sample_input: Any,
    total_params: int,
) -> GraphIR:
    """Trace model using torch.fx.symbolic_trace with real forward shape propagation."""
    traced = fx.symbolic_trace(model)
    modules = dict(model.named_modules())

    # Run a real forward pass through FX interpreter to record node shapes.
    node_values: dict[fx.Node, Any] = {}
    node_input_shapes: dict[fx.Node, list[list[int]]] = {}
    node_output_shapes: dict[fx.Node, list[list[int]]] = {}

    class _ShapeInterpreter(fx.Interpreter):
        def run_node(self, n: fx.Node) -> Any:
            if n.op == "placeholder":
                val = super().run_node(n)
                shapes = _extract_shapes(val)
                node_values[n] = val
                node_input_shapes[n] = shapes
                node_output_shapes[n] = shapes
                return val

            in_shapes: list[list[int]] = []
            for inp in n.all_input_nodes:
                if inp in node_values:
                    in_shapes.extend(_extract_shapes(node_values[inp]))
            val = super().run_node(n)
            out_shapes = _extract_shapes(val)
            node_values[n] = val
            node_input_shapes[n] = in_shapes
            node_output_shapes[n] = out_shapes
            return val

    interp = _ShapeInterpreter(traced)
    if sample_input is not None:
        args = sample_input if isinstance(sample_input, tuple) else (sample_input,)
        with torch.no_grad():
            output = interp.run(*args)
    else:
        output = None

    nodes: list[NodeIR] = []
    edges: list[EdgeIR] = []
    fx_to_id: dict[fx.Node, str] = {}
    skipped_get_attrs: set[fx.Node] = set()

    for fx_node in traced.graph.nodes:
        if fx_node.op == "get_attr":
            skipped_get_attrs.add(fx_node)
            continue

        nid = str(fx_node.name)
        fx_to_id[fx_node] = nid
        in_shapes = node_input_shapes.get(fx_node, [])
        out_shapes = node_output_shapes.get(fx_node, [])

        if fx_node.op == "placeholder":
            nodes.append(
                NodeIR(
                    id=nid,
                    name="input",
                    op_kind="input",
                    module_type="Input",
                    params=0,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                )
            )
        elif fx_node.op == "output":
            nodes.append(
                NodeIR(
                    id=nid,
                    name="output",
                    op_kind="output",
                    module_type="Output",
                    params=0,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                )
            )
        elif fx_node.op == "call_module":
            target_name = str(fx_node.target)
            mod = modules.get(target_name)
            if mod is None:
                mod_type = "Module"
                op_kind = "module"
                params = 0
                flags: dict[str, bool] = {}
                attrs: dict[str, Any] = {}
            else:
                mod_type = mod.__class__.__name__
                op_kind, flags = _classify_module(mod)
                params = sum(p.numel() for p in mod.parameters())
                attrs = _extract_module_attrs(mod)
            nodes.append(
                NodeIR(
                    id=nid,
                    name=target_name,
                    op_kind=op_kind,
                    module_type=mod_type,
                    params=params,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    attrs=attrs,
                    **flags,
                )
            )
        elif fx_node.op in ("call_function", "call_method"):
            op_kind, raw_name, flags = _classify_function(fx_node.target, fx_node.op)
            attrs = {}
            if op_kind == "concat":
                if "dim" in fx_node.kwargs and isinstance(fx_node.kwargs["dim"], int):
                    attrs["dim"] = fx_node.kwargs["dim"]
                elif len(fx_node.args) >= 2 and isinstance(fx_node.args[1], int):
                    attrs["dim"] = fx_node.args[1]
            nodes.append(
                NodeIR(
                    id=nid,
                    name=raw_name,
                    op_kind=op_kind,
                    module_type=raw_name,
                    params=0,
                    input_shapes=in_shapes,
                    output_shapes=out_shapes,
                    attrs=attrs,
                    **flags,
                )
            )

    # Create directed edges using tensor shape from producer node.
    for fx_node in traced.graph.nodes:
        if fx_node in skipped_get_attrs or fx_node not in fx_to_id:
            continue
        dst_id = fx_to_id[fx_node]
        for inp in fx_node.all_input_nodes:
            if inp in skipped_get_attrs or inp not in fx_to_id:
                continue
            src_id = fx_to_id[inp]
            shapes = node_output_shapes.get(inp, [])
            tshape = shapes[0] if shapes else None
            edges.append(EdgeIR(src=src_id, dst=dst_id, kind="flow", tensor_shape=tshape))

    in_shape = _extract_shapes(sample_input)[0] if sample_input is not None and _extract_shapes(sample_input) else None
    out_shape = _extract_shapes(output)[0] if output is not None and _extract_shapes(output) else None

    return _finalize_graph(
        nodes=nodes,
        edges=edges,
        tracer_mode="fx",
        input_shape=in_shape,
        output_shape=out_shape,
        total_params=total_params,
    )


def _trace_with_hooks(
    model: nn.Module,
    sample_input: Any,
    total_params: int,
) -> GraphIR:
    """Eager hook-based lineage tracer fallback for dynamic control-flow models."""
    if sample_input is None:
        raise ValueError("sample_input is required for hook-based fallback tracing")

    # Hook leaf modules (modules with no child modules).
    leaf_modules: list[tuple[str, nn.Module]] = []
    for name, mod in model.named_modules():
        if name == "":
            continue
        if len(list(mod.children())) == 0:
            leaf_modules.append((name, mod))

    nodes: list[NodeIR] = []
    edges: list[EdgeIR] = []

    in_tensors = _extract_tensors(sample_input)
    in_shapes = [[int(d) for d in t.shape] for t in in_tensors]
    input_node = NodeIR(
        id="input",
        name="input",
        op_kind="input",
        module_type="Input",
        params=0,
        input_shapes=in_shapes,
        output_shapes=in_shapes,
    )
    nodes.append(input_node)

    # Hold strong references to all seen tensors so Python cannot recycle id()/data_ptr().
    keepalive: list[torch.Tensor] = list(in_tensors)
    tensor_id_producer: dict[int, str] = {}
    storage_producer: dict[tuple[int, tuple[int, ...]], str] = {}
    raw_storage_producer: dict[int, str] = {}
    data_ptr_producer: dict[int, str] = {}

    def _register_output(node_id: str, tensors: list[torch.Tensor]) -> None:
        for t in tensors:
            keepalive.append(t)
            tensor_id_producer[id(t)] = node_id
            shape_key = tuple(int(d) for d in t.shape)
            try:
                sptr = t.untyped_storage().data_ptr()
                storage_producer[(sptr, shape_key)] = node_id
                raw_storage_producer[sptr] = node_id
            except RuntimeError:
                pass
            try:
                data_ptr_producer[t.data_ptr()] = node_id
            except RuntimeError:
                pass

    _register_output("input", in_tensors)

    last_executed_id: str = "input"
    call_counts: dict[str, int] = {}

    def _make_hook(mod_name: str, mod: nn.Module):
        def _hook(_m: nn.Module, inputs: Any, output: Any) -> None:
            nonlocal last_executed_id
            count = call_counts.get(mod_name, 0)
            call_counts[mod_name] = count + 1
            nid = mod_name if count == 0 else f"{mod_name}__{count}"

            in_ts = _extract_tensors(inputs)
            out_ts = _extract_tensors(output)
            in_s = [[int(d) for d in t.shape] for t in in_ts]
            out_s = [[int(d) for d in t.shape] for t in out_ts]

            op_kind, flags = _classify_module(mod)
            params = sum(p.numel() for p in mod.parameters())
            attrs = _extract_module_attrs(mod)

            node = NodeIR(
                id=nid,
                name=mod_name,
                op_kind=op_kind,
                module_type=mod.__class__.__name__,
                params=params,
                input_shapes=in_s,
                output_shapes=out_s,
                attrs=attrs,
                **flags,
            )
            nodes.append(node)

            # Resolve upstream producer nodes for each input tensor.
            found_srcs: list[tuple[str, list[int]]] = []
            for t in in_ts:
                keepalive.append(t)
                shape_list = [int(d) for d in t.shape]
                src_id: str | None = tensor_id_producer.get(id(t))
                if src_id is None:
                    try:
                        sptr = t.untyped_storage().data_ptr()
                        src_id = storage_producer.get((sptr, tuple(shape_list)))
                        if src_id is None:
                            src_id = raw_storage_producer.get(sptr)
                    except RuntimeError:
                        pass
                if src_id is None:
                    try:
                        src_id = data_ptr_producer.get(t.data_ptr())
                    except RuntimeError:
                        pass
                if src_id is None:
                    # Functional op (e.g., F.relu / add) ran between hooked modules.
                    src_id = last_executed_id
                found_srcs.append((src_id, shape_list))

            if not found_srcs:
                found_srcs.append((last_executed_id, in_s[0] if in_s else []))

            for src_id, tshape in found_srcs:
                edges.append(EdgeIR(src=src_id, dst=nid, kind="flow", tensor_shape=tshape or None))

            _register_output(nid, out_ts)
            last_executed_id = nid

        return _hook

    handles = [mod.register_forward_hook(_make_hook(name, mod)) for name, mod in leaf_modules]
    try:
        with torch.no_grad():
            if isinstance(sample_input, tuple):
                output = model(*sample_input)
            else:
                output = model(sample_input)
    finally:
        for h in handles:
            h.remove()

    out_tensors = _extract_tensors(output)
    out_shapes = [[int(d) for d in t.shape] for t in out_tensors]
    output_node = NodeIR(
        id="output",
        name="output",
        op_kind="output",
        module_type="Output",
        params=0,
        input_shapes=out_shapes,
        output_shapes=out_shapes,
    )
    nodes.append(output_node)

    # Connect final output tensor(s) to output node.
    out_srcs: set[str] = set()
    for t in out_tensors:
        src_id = tensor_id_producer.get(id(t))
        if src_id is None:
            try:
                src_id = data_ptr_producer.get(t.data_ptr())
            except RuntimeError:
                pass
        if src_id is None:
            src_id = last_executed_id
        out_srcs.add(src_id)
        edges.append(EdgeIR(src=src_id, dst="output", kind="flow", tensor_shape=[int(d) for d in t.shape]))

    if not out_srcs:
        edges.append(EdgeIR(src=last_executed_id, dst="output", kind="flow", tensor_shape=out_shapes[0] if out_shapes else None))

    in_shape = in_shapes[0] if in_shapes else None
    out_shape = out_shapes[0] if out_shapes else None

    return _finalize_graph(
        nodes=nodes,
        edges=edges,
        tracer_mode="hooks",
        input_shape=in_shape,
        output_shape=out_shape,
        total_params=total_params,
    )


def trace_model(
    model: nn.Module,
    sample_input: torch.Tensor | tuple[Any, ...] | list[Any] | None = None,
) -> GraphIR:
    """Trace a PyTorch model into a GraphIR DAG.

    Uses torch.fx.symbolic_trace as the primary tracer to capture arbitrary DAGs
    (sequential MLPs/CNNs, residual skip-adds, branch/concat). Automatically falls
    back to an eager forward-hook lineage tracer when symbolic tracing fails due to
    dynamic Python control flow.
    """
    device = _get_model_device(model)
    moved_input = _move_to_device(sample_input, device) if sample_input is not None else None
    total_params = sum(p.numel() for p in model.parameters())

    was_training = model.training
    model.eval()
    try:
        try:
            return _trace_with_fx(model, moved_input, total_params)
        except Exception:
            if moved_input is None:
                raise
            return _trace_with_hooks(model, moved_input, total_params)
    finally:
        model.train(was_training)
