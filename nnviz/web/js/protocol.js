/**
 * nnviz binary step-frame and WebSocket protocol decoder.
 *
 * Matches Python `nnviz/storage/format.py` and `nnviz/server/ws.py`:
 *   Uncompressed step payload:
 *     meta_json_len : u32 LE
 *     meta_json     : UTF-8 JSON (space-padded to 4-byte boundary)
 *     blobs         : raw LE binary arrays (f16, f32, u32)
 *
 *   WebSocket binary frame:
 *     4-byte ASCII tag: "META" + UTF-8 JSON manifest
 *                    or "LIVE" + raw uncompressed step payload
 */

const textDecoder = new TextDecoder("utf-8");

// Precompute float16 -> float32 lookup table (65536 entries, 256 KB) for fast decoding.
const F16_LUT = new Float32Array(65536);
(function buildFloat16Lut() {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  for (let h = 0; h < 65536; h++) {
    const sign = (h & 0x8000) << 16;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;
    if (exp === 0) {
      if (frac === 0) {
        u32[0] = sign;
      } else {
        // Subnormal
        let e = -1;
        let m = frac;
        do {
          e++;
          m <<= 1;
        } while ((m & 0x0400) === 0);
        m &= 0x03ff;
        u32[0] = sign | ((127 - 15 - e) << 23) | (m << 13);
      }
    } else if (exp === 31) {
      u32[0] = sign | 0x7f800000 | (frac << 13);
    } else {
      u32[0] = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
    }
    F16_LUT[h] = f32[0];
  }
})();

/**
 * Decode a Uint16Array of IEEE 754 binary16 values into a Float32Array.
 * @param {Uint16Array|ArrayBuffer} input
 * @param {number} [byteOffset=0]
 * @param {number} [count]
 * @returns {Float32Array}
 */
export function decodeFloat16Array(input, byteOffset = 0, count) {
  let u16;
  if (input instanceof Uint16Array) {
    u16 = count !== undefined ? input.subarray(0, count) : input;
  } else {
    const len = count !== undefined ? count : Math.floor((input.byteLength - byteOffset) / 2);
    if ((byteOffset & 1) === 0) {
      u16 = new Uint16Array(input, byteOffset, len);
    } else {
      // Unaligned fallback copy
      const slice = input.slice(byteOffset, byteOffset + len * 2);
      u16 = new Uint16Array(slice);
    }
  }
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    out[i] = F16_LUT[u16[i]];
  }
  return out;
}

/**
 * Decode a single binary blob descriptor from the blob region of a step frame.
 * @param {ArrayBuffer} buffer
 * @param {number} blobsStart - absolute byte offset of the blob region
 * @param {{offset: number, len?: number, byte_len?: number, dtype: string, shape?: number[]}} desc
 * @returns {Float32Array|Uint32Array|null}
 */
export function decodeBlob(buffer, blobsStart, desc) {
  if (!desc || typeof desc !== "object") return null;
  const relOffset = Number(desc.offset ?? 0);
  const byteLen = Number(desc.len ?? desc.byte_len ?? 0);
  if (byteLen <= 0) return null;

  const absOffset = blobsStart + relOffset;
  if (absOffset < 0 || absOffset + byteLen > buffer.byteLength) return null;

  const dtype = String(desc.dtype || "f32").toLowerCase();
  if (dtype === "f16" || dtype === "float16") {
    return decodeFloat16Array(buffer, absOffset, Math.floor(byteLen / 2));
  }
  if (dtype === "f32" || dtype === "float32") {
    const count = Math.floor(byteLen / 4);
    if ((absOffset & 3) === 0) {
      return new Float32Array(buffer, absOffset, count);
    }
    return new Float32Array(buffer.slice(absOffset, absOffset + count * 4));
  }
  if (dtype === "u32" || dtype === "uint32") {
    const count = Math.floor(byteLen / 4);
    if ((absOffset & 3) === 0) {
      return new Uint32Array(buffer, absOffset, count);
    }
    return new Uint32Array(buffer.slice(absOffset, absOffset + count * 4));
  }
  return null;
}

/**
 * Decode an uncompressed `.nnviz` step frame ArrayBuffer.
 *
 * Returns a rich object compatible with both canvas renderers and UI panels:
 *   {
 *     step, epoch, loss, train_acc, val_acc, lr, timestamp_ms, dropped_frames,
 *     nodes: {
 *       [nodeId]: {
 *         w_stats, g_stats, a_stats, dead_relu_pct, opt_stats,
 *         blobs: { [name]: { offset, len, dtype, shape, data } },
 *         arrays: { [name]: TypedArray },
 *       }
 *     },
 *     _raw: { header, byteLength }
 *   }
 *
 * @param {ArrayBuffer} arrayBuffer
 * @returns {object}
 */
export function decodeStepFrame(arrayBuffer) {
  if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 4) {
    throw new Error("Invalid step frame: buffer too short");
  }

  const view = new DataView(arrayBuffer);
  const metaJsonLen = view.getUint32(0, true);
  const blobsStart = 4 + metaJsonLen;
  if (blobsStart > arrayBuffer.byteLength) {
    throw new Error(`Invalid step frame: header len ${metaJsonLen} exceeds buffer ${arrayBuffer.byteLength}`);
  }

  const jsonBytes = new Uint8Array(arrayBuffer, 4, metaJsonLen);
  const jsonText = textDecoder.decode(jsonBytes).trim();
  const header = JSON.parse(jsonText);

  const rawNodes = header.nodes || {};
  const decodedNodes = {};

  for (const [nodeId, nodeInfo] of Object.entries(rawNodes)) {
    const blobDescs = nodeInfo?.blobs || {};
    const blobs = {};
    const arrays = {};

    for (const [blobName, desc] of Object.entries(blobDescs)) {
      const data = decodeBlob(arrayBuffer, blobsStart, desc);
      blobs[blobName] = {
        ...desc,
        shape: Array.isArray(desc.shape) ? desc.shape : [],
        data,
      };
      if (data) {
        arrays[blobName] = data;
      }
    }

    decodedNodes[nodeId] = {
      ...nodeInfo,
      blobs,
      arrays,
    };
  }

  return {
    ...header,
    step: Number(header.step ?? 0),
    epoch: Number(header.epoch ?? 0),
    loss: header.loss ?? null,
    train_acc: header.train_acc ?? null,
    val_acc: header.val_acc ?? null,
    lr: header.lr ?? null,
    timestamp_ms: header.timestamp_ms ?? null,
    dropped_frames: Number(header.dropped_frames ?? 0),
    nodes: decodedNodes,
    _raw: {
      byteLength: arrayBuffer.byteLength,
      blobsStart,
    },
  };
}

/**
 * Decode a binary WebSocket message (`META` + JSON or `LIVE` + step payload).
 * @param {ArrayBuffer} arrayBuffer
 * @returns {{ type: "META", meta: object } | { type: "LIVE", stepData: object } | { type: "UNKNOWN", tag: string }}
 */
export function decodeWsFrame(arrayBuffer) {
  if (!(arrayBuffer instanceof ArrayBuffer) || arrayBuffer.byteLength < 4) {
    return { type: "UNKNOWN", tag: "" };
  }
  const tagBytes = new Uint8Array(arrayBuffer, 0, 4);
  const tag = String.fromCharCode(tagBytes[0], tagBytes[1], tagBytes[2], tagBytes[3]);

  if (tag === "META") {
    const jsonText = textDecoder.decode(new Uint8Array(arrayBuffer, 4)).trim();
    return {
      type: "META",
      meta: JSON.parse(jsonText),
    };
  }

  if (tag === "LIVE") {
    const payload = arrayBuffer.slice(4);
    return {
      type: "LIVE",
      stepData: decodeStepFrame(payload),
    };
  }

  if (tag === "RLOD") {
    return { type: "RLOD" };
  }

  return { type: "UNKNOWN", tag };
}

/**
 * Format compact parameter/number readouts in drafting style.
 */
export function formatParamCount(n) {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}k`;
  return String(Math.round(n));
}

export function formatSci(val, digits = 2) {
  if (val === null || val === undefined || !Number.isFinite(val)) return "—";
  const abs = Math.abs(val);
  if (abs === 0) return "0";
  if (abs >= 0.01 && abs < 1000) return val.toFixed(digits + 1);
  return val.toExponential(digits);
}

export function formatShape(shape) {
  if (!Array.isArray(shape) || shape.length === 0) return "—";
  return `[${shape.join("×")}]`;
}
