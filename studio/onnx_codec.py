"""Zero-dependency pure-Python ONNX protobuf codec for MLP/Dense neural networks.

Supports reading and writing standard ONNX ModelProto files (ir_version=8, opset=13)
without requiring `onnx`, `onnxruntime`, or `protobuf` packages.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ONNX TensorProto.DataType constants
TENSOR_FLOAT = 1
TENSOR_DOUBLE = 11
TENSOR_FLOAT16 = 10
TENSOR_INT64 = 7
TENSOR_INT32 = 6

# ONNX AttributeProto.AttributeType constants
ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_TENSOR = 4


@dataclass
class DenseLayer:
    """Single affine + activation layer backed by float32 NumPy arrays."""

    weight: np.ndarray  # shape: (in_dim, out_dim)
    bias: np.ndarray  # shape: (out_dim,)
    activation: str = "Relu"  # Relu | Tanh | Sigmoid | LeakyRelu | Linear
    w_name: str = "W"
    b_name: str = "B"
    leaky_alpha: float = 0.01

    @property
    def in_dim(self) -> int:
        return int(self.weight.shape[0])

    @property
    def out_dim(self) -> int:
        return int(self.weight.shape[1])

    @property
    def param_count(self) -> int:
        return int(self.weight.size + self.bias.size)


@dataclass
class OnnxMLPModel:
    """In-memory representation of a sequential MLP stored in an .onnx file."""

    layers: List[DenseLayer]
    input_name: str = "input"
    output_name: str = "output"
    graph_name: str = "NN_Studio_Graph"
    ir_version: int = 8
    opset_version: int = 13
    producer_name: str = "neural-network-hub"
    producer_version: str = "1.0"
    domain: str = "ai.nn.studio"
    model_version: int = 1
    doc_string: str = ""
    source_path: Optional[str] = None
    extra_metadata: Dict[str, str] = field(default_factory=dict)

    @property
    def in_dim(self) -> int:
        return self.layers[0].in_dim if self.layers else 0

    @property
    def out_dim(self) -> int:
        return self.layers[-1].out_dim if self.layers else 0

    @property
    def total_params(self) -> int:
        return sum(layer.param_count for layer in self.layers)

    def clone(self) -> "OnnxMLPModel":
        return OnnxMLPModel(
            layers=[
                DenseLayer(
                    weight=l.weight.copy(),
                    bias=l.bias.copy(),
                    activation=l.activation,
                    w_name=l.w_name,
                    b_name=l.b_name,
                    leaky_alpha=l.leaky_alpha,
                )
                for l in self.layers
            ],
            input_name=self.input_name,
            output_name=self.output_name,
            graph_name=self.graph_name,
            ir_version=self.ir_version,
            opset_version=self.opset_version,
            producer_name=self.producer_name,
            producer_version=self.producer_version,
            domain=self.domain,
            model_version=self.model_version,
            doc_string=self.doc_string,
            source_path=self.source_path,
            extra_metadata=dict(self.extra_metadata),
        )


# ---------------------------------------------------------------------------
# Protobuf Wire Primitives
# ---------------------------------------------------------------------------


def _decode_varint(buf: bytes, idx: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[idx]
        idx += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, idx
        shift += 7


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val &= (1 << 64) - 1
    out = bytearray()
    while True:
        to_write = val & 0x7F
        val >>= 7
        if val:
            out.append(to_write | 0x80)
        else:
            out.append(to_write)
            break
    return bytes(out)


def _field_varint(field_num: int, val: int) -> bytes:
    return _encode_varint((field_num << 3) | 0) + _encode_varint(val)


def _field_bytes(field_num: int, payload: bytes) -> bytes:
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _field_string(field_num: int, text: str) -> bytes:
    return _field_bytes(field_num, text.encode("utf-8"))


def _field_float(field_num: int, val: float) -> bytes:
    return _encode_varint((field_num << 3) | 5) + struct.pack("<f", val)


def _parse_proto(buf: bytes) -> List[Tuple[int, int, object]]:
    idx = 0
    n = len(buf)
    fields: List[Tuple[int, int, object]] = []
    while idx < n:
        key, idx = _decode_varint(buf, idx)
        field_num = key >> 3
        wire_type = key & 0x7
        if wire_type == 0:
            val, idx = _decode_varint(buf, idx)
        elif wire_type == 1:
            val = buf[idx : idx + 8]
            idx += 8
        elif wire_type == 2:
            length, idx = _decode_varint(buf, idx)
            val = buf[idx : idx + length]
            idx += length
        elif wire_type == 5:
            val = buf[idx : idx + 4]
            idx += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type} at byte {idx}")
        fields.append((field_num, wire_type, val))
    return fields


# ---------------------------------------------------------------------------
# ONNX Sub-message Parsers
# ---------------------------------------------------------------------------


def _parse_tensor(buf: bytes) -> Tuple[str, np.ndarray]:
    dims: List[int] = []
    data_type = TENSOR_FLOAT
    name = ""
    raw_data = b""
    float_data: List[float] = []

    for fn, wt, val in _parse_proto(buf):
        if fn == 1:  # dims (repeated int64, packed or unpacked)
            if wt == 0:
                dims.append(int(val))  # type: ignore[arg-type]
            elif wt == 2:
                bval = val  # type: ignore[assignment]
                p = 0
                while p < len(bval):
                    d, p = _decode_varint(bval, p)
                    dims.append(d)
        elif fn == 2 and wt == 0:  # data_type
            data_type = int(val)  # type: ignore[arg-type]
        elif fn == 4:  # float_data
            if wt == 5:
                float_data.append(struct.unpack("<f", val)[0])  # type: ignore[arg-type]
            elif wt == 2:
                bval = val  # type: ignore[assignment]
                count = len(bval) // 4
                float_data.extend(struct.unpack(f"<{count}f", bval))
        elif fn == 8 and wt == 2:  # name
            name = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 9 and wt == 2:  # raw_data
            raw_data = bytes(val)  # type: ignore[arg-type]

    if raw_data:
        if data_type == TENSOR_FLOAT:
            arr = np.frombuffer(raw_data, dtype="<f4").copy()
        elif data_type == TENSOR_FLOAT16:
            arr = np.frombuffer(raw_data, dtype="<f2").astype(np.float32)
        elif data_type == TENSOR_DOUBLE:
            arr = np.frombuffer(raw_data, dtype="<f8").astype(np.float32)
        elif data_type == TENSOR_INT64:
            arr = np.frombuffer(raw_data, dtype="<i8").astype(np.float32)
        elif data_type == TENSOR_INT32:
            arr = np.frombuffer(raw_data, dtype="<i4").astype(np.float32)
        else:
            arr = np.frombuffer(raw_data, dtype="<f4").copy()
    elif float_data:
        arr = np.array(float_data, dtype=np.float32)
    else:
        arr = np.zeros(tuple(dims) if dims else (0,), dtype=np.float32)

    if dims:
        arr = arr.reshape(tuple(dims))
    return name, arr


def _parse_attribute(buf: bytes) -> Tuple[str, object]:
    name = ""
    attr_type = 0
    f_val = 0.0
    i_val = 0
    s_val = ""
    t_val: Optional[np.ndarray] = None
    for fn, wt, val in _parse_proto(buf):
        if fn == 1 and wt == 2:
            name = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 2 and wt == 5:
            f_val = struct.unpack("<f", val)[0]  # type: ignore[arg-type]
        elif fn == 3 and wt == 0:
            i_val = int(val)  # type: ignore[arg-type]
        elif fn == 4 and wt == 2:
            s_val = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 5 and wt == 2:
            _, t_val = _parse_tensor(bytes(val))  # type: ignore[arg-type]
        elif fn == 20 and wt == 0:
            attr_type = int(val)  # type: ignore[arg-type]
    if attr_type == ATTR_FLOAT:
        return name, f_val
    if attr_type == ATTR_INT:
        return name, i_val
    if attr_type == ATTR_STRING:
        return name, s_val
    if attr_type == ATTR_TENSOR and t_val is not None:
        return name, t_val
    if t_val is not None:
        return name, t_val
    return name, i_val if i_val else f_val


def _parse_string_entry(buf: bytes) -> Tuple[str, str]:
    key = ""
    val = ""
    for fn, wt, raw in _parse_proto(buf):
        if fn == 1 and wt == 2:
            key = bytes(raw).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 2 and wt == 2:
            val = bytes(raw).decode("utf-8", errors="replace")  # type: ignore[arg-type]
    return key, val


def _parse_node(buf: bytes) -> dict:
    inputs: List[str] = []
    outputs: List[str] = []
    name = ""
    op_type = ""
    attrs: Dict[str, object] = {}
    for fn, wt, val in _parse_proto(buf):
        if fn == 1 and wt == 2:
            inputs.append(bytes(val).decode("utf-8", errors="replace"))  # type: ignore[arg-type]
        elif fn == 2 and wt == 2:
            outputs.append(bytes(val).decode("utf-8", errors="replace"))  # type: ignore[arg-type]
        elif fn == 3 and wt == 2:
            name = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 4 and wt == 2:
            op_type = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 5 and wt == 2:
            k, v = _parse_attribute(bytes(val))  # type: ignore[arg-type]
            attrs[k] = v
    return {"inputs": inputs, "outputs": outputs, "name": name, "op_type": op_type, "attrs": attrs}


def _parse_value_info(buf: bytes) -> Tuple[str, List[int]]:
    name = ""
    dims: List[int] = []
    for fn, wt, val in _parse_proto(buf):
        if fn == 1 and wt == 2:
            name = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 2 and wt == 2:  # TypeProto
            for tfn, twt, tval in _parse_proto(bytes(val)):  # type: ignore[arg-type]
                if tfn == 1 and twt == 2:  # tensor_type
                    for ttfn, ttwt, ttval in _parse_proto(bytes(tval)):  # type: ignore[arg-type]
                        if ttfn == 2 and ttwt == 2:  # shape
                            for sfn, swt, sval in _parse_proto(bytes(ttval)):  # type: ignore[arg-type]
                                if sfn == 1 and swt == 2:  # dim
                                    for dfn, dwt, dval in _parse_proto(bytes(sval)):  # type: ignore[arg-type]
                                        if dfn == 1 and dwt == 0:
                                            dims.append(int(dval))  # type: ignore[arg-type]
    return name, dims


# ---------------------------------------------------------------------------
# Public Load / Save API
# ---------------------------------------------------------------------------


def load_onnx_mlp(path: str | Path) -> OnnxMLPModel:
    """Parse an ONNX MLP model into editable float32 DenseLayer objects."""
    p = Path(path)
    raw = p.read_bytes()

    ir_version = 8
    producer_name = "neural-network-hub"
    producer_version = "1.0"
    domain = "ai.nn.studio"
    model_version = 1
    doc_string = ""
    opset_version = 13
    graph_buf = b""
    extra_metadata: Dict[str, str] = {}

    for fn, wt, val in _parse_proto(raw):
        if fn == 1 and wt == 0:
            ir_version = int(val)  # type: ignore[arg-type]
        elif fn == 2 and wt == 2:
            producer_name = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 3 and wt == 2:
            producer_version = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 4 and wt == 2:
            domain = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 5 and wt == 0:
            model_version = int(val)  # type: ignore[arg-type]
        elif fn == 6 and wt == 2:
            doc_string = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 7 and wt == 2:
            graph_buf = bytes(val)  # type: ignore[arg-type]
        elif fn == 8 and wt == 2:
            for ofn, owt, oval in _parse_proto(bytes(val)):  # type: ignore[arg-type]
                if ofn == 2 and owt == 0:
                    opset_version = int(oval)  # type: ignore[arg-type]
        elif fn == 14 and wt == 2:
            k, v = _parse_string_entry(bytes(val))  # type: ignore[arg-type]
            if k:
                extra_metadata[k] = v

    if not graph_buf:
        raise ValueError(f"ONNX file contains no GraphProto: {p}")

    nodes: List[dict] = []
    graph_name = "NN_Studio_Graph"
    initializers: Dict[str, np.ndarray] = {}
    graph_inputs: List[Tuple[str, List[int]]] = []
    graph_outputs: List[Tuple[str, List[int]]] = []

    for fn, wt, val in _parse_proto(graph_buf):
        if fn == 1 and wt == 2:
            nodes.append(_parse_node(bytes(val)))  # type: ignore[arg-type]
        elif fn == 2 and wt == 2:
            graph_name = bytes(val).decode("utf-8", errors="replace")  # type: ignore[arg-type]
        elif fn == 5 and wt == 2:
            tname, tarr = _parse_tensor(bytes(val))  # type: ignore[arg-type]
            initializers[tname] = tarr
        elif fn == 11 and wt == 2:
            graph_inputs.append(_parse_value_info(bytes(val)))  # type: ignore[arg-type]
        elif fn == 12 and wt == 2:
            graph_outputs.append(_parse_value_info(bytes(val)))  # type: ignore[arg-type]

    input_name = graph_inputs[0][0] if graph_inputs else "input"
    output_name = graph_outputs[0][0] if graph_outputs else "output"

    layers: List[DenseLayer] = []
    pending_matmul: Optional[dict] = None
    transpose_map: Dict[str, np.ndarray] = {}
    unsupported_ops: List[str] = []

    _SKIP_OPS = {
        "Flatten",
        "Reshape",
        "Squeeze",
        "Unsqueeze",
        "Dropout",
        "Identity",
        "Cast",
        "Softmax",
        "LogSoftmax",
        "Shape",
    }

    def _flush_pending_matmul() -> None:
        nonlocal pending_matmul
        if pending_matmul is not None:
            W = pending_matmul["W"]
            layers.append(
                DenseLayer(
                    weight=W,
                    bias=np.zeros((W.shape[1],), dtype=np.float32),
                    activation="Linear",
                    w_name=pending_matmul["w_name"],
                    b_name=f"B{len(layers)}",
                )
            )
            pending_matmul = None

    for node in nodes:
        op = node["op_type"]
        if op == "Constant":
            t_val = node["attrs"].get("value")
            if isinstance(t_val, np.ndarray) and node["outputs"]:
                initializers[node["outputs"][0]] = t_val.astype(np.float32)
            continue
        if op == "Transpose":
            ins = node["inputs"]
            if ins and ins[0] in initializers and node["outputs"]:
                perm = node["attrs"].get("perm")
                arr = initializers[ins[0]].astype(np.float32)
                transpose_map[node["outputs"][0]] = np.transpose(arr) if arr.ndim == 2 else arr
            continue
        if op in _SKIP_OPS:
            continue

        if op == "Gemm":
            _flush_pending_matmul()
            ins = node["inputs"]
            w_name = ins[1]
            b_name = ins[2] if len(ins) > 2 else ""
            if w_name in transpose_map:
                W = transpose_map[w_name].astype(np.float32).copy()
            else:
                W = initializers[w_name].astype(np.float32).copy()
            trans_a = int(node["attrs"].get("transA", 0))  # type: ignore[arg-type]
            trans_b = int(node["attrs"].get("transB", 0))  # type: ignore[arg-type]
            alpha = float(node["attrs"].get("alpha", 1.0))  # type: ignore[arg-type]
            beta = float(node["attrs"].get("beta", 1.0))  # type: ignore[arg-type]
            if trans_a and W.ndim == 2:
                # Rare, keep standard orientation check
                pass
            if trans_b and W.ndim == 2:
                W = W.T.copy()
            if alpha != 1.0:
                W = W * alpha
            if b_name and b_name in initializers:
                B = initializers[b_name].astype(np.float32).reshape(-1).copy()
                if beta != 1.0:
                    B = B * beta
            else:
                b_name = f"B{len(layers)}"
                B = np.zeros((W.shape[1],), dtype=np.float32)
            layers.append(DenseLayer(weight=W, bias=B, activation="Linear", w_name=w_name, b_name=b_name))
        elif op == "MatMul":
            _flush_pending_matmul()
            ins = node["inputs"]
            w_name = next((name for name in ins if name in initializers or name in transpose_map), "")
            if not w_name:
                unsupported_ops.append("MatMul(dynamic)")
                continue
            W = (
                transpose_map[w_name].astype(np.float32).copy()
                if w_name in transpose_map
                else initializers[w_name].astype(np.float32).copy()
            )
            pending_matmul = {"W": W, "w_name": w_name}
        elif op == "Add" and pending_matmul is not None:
            ins = node["inputs"]
            b_name = next((name for name in ins if name in initializers), f"B{len(layers)}")
            B = (
                initializers[b_name].astype(np.float32).reshape(-1).copy()
                if b_name in initializers
                else np.zeros((pending_matmul["W"].shape[1],), dtype=np.float32)
            )
            layers.append(
                DenseLayer(
                    weight=pending_matmul["W"],
                    bias=B,
                    activation="Linear",
                    w_name=pending_matmul["w_name"],
                    b_name=b_name,
                )
            )
            pending_matmul = None
        elif op == "BatchNormalization":
            _flush_pending_matmul()
            ins = node["inputs"]
            if layers and len(ins) >= 5 and all(n in initializers for n in ins[1:5]):
                scale = initializers[ins[1]].astype(np.float32).reshape(-1)
                bn_b = initializers[ins[2]].astype(np.float32).reshape(-1)
                mean = initializers[ins[3]].astype(np.float32).reshape(-1)
                var = initializers[ins[4]].astype(np.float32).reshape(-1)
                eps = float(node["attrs"].get("epsilon", 1e-5))  # type: ignore[arg-type]
                factor = scale / np.sqrt(var + eps)
                last = layers[-1]
                if last.weight.shape[1] == factor.shape[0]:
                    last.weight = (last.weight * factor.reshape(1, -1)).astype(np.float32)
                    last.bias = ((last.bias - mean) * factor + bn_b).astype(np.float32)
        elif op in ("Relu", "Tanh", "Sigmoid", "LeakyRelu", "Elu", "Gelu", "Selu", "Clip"):
            _flush_pending_matmul()
            if layers:
                if op == "Clip":
                    layers[-1].activation = "Relu"
                else:
                    layers[-1].activation = op
                if op == "LeakyRelu":
                    layers[-1].leaky_alpha = float(node["attrs"].get("alpha", 0.01))  # type: ignore[arg-type]
        elif op not in ("Add",):
            unsupported_ops.append(op)

    _flush_pending_matmul()

    if not layers:
        detail = f" (unsupported ops: {', '.join(sorted(set(unsupported_ops)))})" if unsupported_ops else ""
        raise ValueError(f"No supported Dense/Gemm/MatMul MLP layers found in ONNX graph: {p.name}{detail}")

    return OnnxMLPModel(
        layers=layers,
        input_name=input_name,
        output_name=output_name,
        graph_name=graph_name,
        ir_version=ir_version,
        opset_version=opset_version,
        producer_name=producer_name,
        producer_version=producer_version,
        domain=domain,
        model_version=model_version,
        doc_string=doc_string,
        source_path=str(p),
        extra_metadata=extra_metadata,
    )


def _encode_tensor_proto(name: str, arr: np.ndarray) -> bytes:
    arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
    chunks = []
    for d in arr_f32.shape:
        chunks.append(_field_varint(1, int(d)))
    chunks.append(_field_varint(2, TENSOR_FLOAT))
    chunks.append(_field_string(8, name))
    chunks.append(_field_bytes(9, arr_f32.tobytes()))
    return b"".join(chunks)


def _encode_value_info(name: str, dims: List[int]) -> bytes:
    dim_msgs = [
        _field_bytes(1, _field_varint(1, int(d)))
        for d in dims
    ]
    shape_msg = b"".join(dim_msgs)
    tensor_type_msg = _field_varint(1, TENSOR_FLOAT) + _field_bytes(2, shape_msg)
    type_msg = _field_bytes(1, tensor_type_msg)
    return _field_string(1, name) + _field_bytes(2, type_msg)


def _encode_node_proto(
    inputs: List[str],
    outputs: List[str],
    name: str,
    op_type: str,
    attrs: Optional[List[bytes]] = None,
) -> bytes:
    parts = [_field_string(1, i) for i in inputs]
    parts.extend(_field_string(2, o) for o in outputs)
    parts.append(_field_string(3, name))
    parts.append(_field_string(4, op_type))
    if attrs:
        parts.extend(_field_bytes(5, a) for a in attrs)
    return b"".join(parts)


def _encode_float_attr(name: str, value: float) -> bytes:
    return _field_string(1, name) + _field_float(2, value) + _field_varint(20, ATTR_FLOAT)


def save_onnx_mlp(model: OnnxMLPModel, path: str | Path) -> Path:
    """Serialize an OnnxMLPModel back into a valid ONNX protobuf file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    node_bytes: List[bytes] = []
    init_bytes: List[bytes] = []

    curr_tensor = model.input_name or "input"
    num_layers = len(model.layers)

    for idx, layer in enumerate(model.layers):
        w_name = f"W{idx}"
        b_name = f"B{idx}"
        is_last = idx == num_layers - 1
        has_act = layer.activation != "Linear"

        gemm_out = (model.output_name or "output") if (is_last and not has_act) else f"gemm_{idx}"
        node_bytes.append(
            _encode_node_proto(
                inputs=[curr_tensor, w_name, b_name],
                outputs=[gemm_out],
                name=f"Gemm_{idx}",
                op_type="Gemm",
            )
        )
        init_bytes.append(_encode_tensor_proto(w_name, layer.weight))
        init_bytes.append(_encode_tensor_proto(b_name, layer.bias))

        if has_act:
            act_out = (model.output_name or "output") if is_last else f"act_{idx}"
            attrs = None
            if layer.activation == "LeakyRelu":
                attrs = [_encode_float_attr("alpha", layer.leaky_alpha)]
            node_bytes.append(
                _encode_node_proto(
                    inputs=[gemm_out],
                    outputs=[act_out],
                    name=f"{layer.activation}_{idx}",
                    op_type=layer.activation,
                    attrs=attrs,
                )
            )
            curr_tensor = act_out
        else:
            curr_tensor = gemm_out

    in_info = _encode_value_info(model.input_name or "input", [1, model.in_dim])
    out_info = _encode_value_info(model.output_name or "output", [1, model.out_dim])

    graph_payload = b"".join(
        [_field_bytes(1, nb) for nb in node_bytes]
        + [_field_string(2, model.graph_name or "NN_Studio_Graph")]
        + [_field_bytes(5, ib) for ib in init_bytes]
        + [_field_bytes(11, in_info), _field_bytes(12, out_info)]
    )

    opset_payload = _field_varint(2, model.opset_version or 13)
    meta_bytes = [
        _field_bytes(14, _field_string(1, str(k)) + _field_string(2, str(v)))
        for k, v in sorted(model.extra_metadata.items())
    ]
    model_payload = b"".join(
        [
            _field_varint(1, model.ir_version or 8),
            _field_string(2, model.producer_name or "neural-network-hub"),
            _field_string(3, model.producer_version or "1.0"),
            _field_string(4, model.domain or "ai.nn.studio"),
            _field_varint(5, model.model_version or 1),
            _field_string(6, model.doc_string or "Trained with NN.STUDIO"),
            _field_bytes(7, graph_payload),
            _field_bytes(8, opset_payload),
        ]
        + meta_bytes
    )

    out_path.write_bytes(model_payload)
    model.source_path = str(out_path)
    return out_path


def export_weights_json(model: OnnxMLPModel, path: str | Path) -> Path:
    """Export layers and metadata as portable JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "nn-studio-weights-v1",
        "in_dim": model.in_dim,
        "out_dim": model.out_dim,
        "total_params": model.total_params,
        "doc_string": model.doc_string,
        "layers": [
            {
                "activation": layer.activation,
                "leaky_alpha": layer.leaky_alpha,
                "weight_shape": list(layer.weight.shape),
                "bias_shape": list(layer.bias.shape),
                "weight": layer.weight.tolist(),
                "bias": layer.bias.tolist(),
            }
            for layer in model.layers
        ],
    }
    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return out_path


def import_weights_json(path: str | Path, template: Optional[OnnxMLPModel] = None) -> OnnxMLPModel:
    """Import weights from a JSON checkpoint created by NN.STUDIO."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))
    layers: List[DenseLayer] = []
    for idx, item in enumerate(payload["layers"]):
        layers.append(
            DenseLayer(
                weight=np.array(item["weight"], dtype=np.float32),
                bias=np.array(item["bias"], dtype=np.float32),
                activation=item.get("activation", "Relu"),
                w_name=f"W{idx}",
                b_name=f"B{idx}",
                leaky_alpha=float(item.get("leaky_alpha", 0.01)),
            )
        )
    if template is not None:
        cloned = template.clone()
        cloned.layers = layers
        return cloned
    return OnnxMLPModel(layers=layers, doc_string=payload.get("doc_string", ""))
