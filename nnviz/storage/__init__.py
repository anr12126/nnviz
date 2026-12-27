"""Storage layer for reading, writing, and probing .nnviz v1 recordings."""

from .format import (
    END_MAGIC,
    FORMAT_VERSION,
    HEADER_MAGIC,
    INDEX_MAGIC,
    STEP_MAGIC,
    BlobPacker,
    IndexEntry,
    decode_file_header,
    decode_step_payload,
    encode_file_header,
    encode_index,
    encode_step_chunk,
    encode_step_payload,
)
from .probe import CHECKPOINT_NODE_ID, compute_example_loss_curve, probe_step, restore_model_weights
from .reader import RunReader

__all__ = [
    "CHECKPOINT_NODE_ID",
    "END_MAGIC",
    "FORMAT_VERSION",
    "HEADER_MAGIC",
    "INDEX_MAGIC",
    "STEP_MAGIC",
    "BlobPacker",
    "IndexEntry",
    "RunReader",
    "compute_example_loss_curve",
    "decode_file_header",
    "decode_step_payload",
    "encode_file_header",
    "encode_index",
    "encode_step_chunk",
    "encode_step_payload",
    "probe_step",
    "restore_model_weights",
]
