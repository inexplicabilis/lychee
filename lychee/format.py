"""
Binary specification, reader, and writer for the `.lychee` AI model file format (v1).

Binary layout (little-endian):
  [0..64)   Fixed 64-byte header:
              0..8   magic = b"LYCHEE\\x00\\x01"
              8..12  version (u32 = 1)
             12..16  flags (u32)
             16..24  metadata_offset (u64 = 64)
             24..32  metadata_size (u64)
             32..40  tokenizer_offset (u64)
             40..48  tokenizer_size (u64)
             48..52  tensor_count (u32)
             52..56  header_crc32 (u32)
             56..64  tensor_table_offset (u64)
  Metadata JSON (UTF-8)
  Tokenizer JSON (UTF-8)
  Binary Tensor Table (sequential entries):
      name_len: u16
      name:     [u8; name_len]
      dtype:    u8  (QuantType)
      ndim:     u8
      dims:     [u32; ndim]
      offset:   u64 (absolute file offset, 64-byte aligned)
      size:     u64 (byte size of quantized tensor payload)
  64-byte aligned quantized tensor payloads
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

LYCHEE_MAGIC = b"LYCHEE\x00\x01"
LYCHEE_VERSION = 1
HEADER_SIZE = 64
TENSOR_ALIGNMENT = 64


class QuantType(IntEnum):
    F32 = 0      # 32.0 bpw — raw IEEE-754 float32
    F16 = 1      # 16.0 bpw — raw IEEE-754 float16
    LQ8_0 = 2    #  8.5 bpw — symmetric 8-bit, block 32 (2B f16 scale + 32B i8)
    LQ4_0 = 3    #  4.5 bpw — asymmetric 4-bit, block 64 (2B f16 scale + 2B f16 min + 32B u4)
    LQ3_K = 4    #  3.5 bpw — asymmetric 3-bit, block 64 (2B f16 scale + 2B f16 min + 24B u3)
    LQ2_K = 5    # 2.625 bpw — super-block double-quant 2-bit, block 128 (4x32 sub-blocks, 42B)
    LQ1_58 = 6   #  1.8 bpw — ternary {-1, 0, +1} packed 5 trits/byte, block 80 (2B f16 scale + 16B)

    @property
    def block_size(self) -> int:
        return _BLOCK_SIZES[self]

    @property
    def block_bytes(self) -> int:
        return _BLOCK_BYTES[self]

    @property
    def bits_per_weight(self) -> float:
        return (self.block_bytes * 8.0) / self.block_size


_BLOCK_SIZES: Dict[QuantType, int] = {
    QuantType.F32: 1,
    QuantType.F16: 1,
    QuantType.LQ8_0: 32,
    QuantType.LQ4_0: 64,
    QuantType.LQ3_K: 64,
    QuantType.LQ2_K: 128,
    QuantType.LQ1_58: 80,
}

_BLOCK_BYTES: Dict[QuantType, int] = {
    QuantType.F32: 4,
    QuantType.F16: 2,
    QuantType.LQ8_0: 34,
    QuantType.LQ4_0: 36,
    QuantType.LQ3_K: 28,
    QuantType.LQ2_K: 42,
    QuantType.LQ1_58: 18,
}


def align_up(value: int, alignment: int = TENSOR_ALIGNMENT) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def tensor_row_bytes(cols: int, dtype: QuantType) -> int:
    bs = dtype.block_size
    n_blocks = (cols + bs - 1) // bs
    return n_blocks * dtype.block_bytes


def tensor_byte_size(shape: Sequence[int], dtype: QuantType) -> int:
    if not shape:
        return dtype.block_bytes
    cols = int(shape[-1])
    rows = 1
    for d in shape[:-1]:
        rows *= int(d)
    return rows * tensor_row_bytes(cols, dtype)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: QuantType
    shape: Tuple[int, ...]
    offset: int
    size: int

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def rows(self) -> int:
        if len(self.shape) <= 1:
            return 1
        n = 1
        for d in self.shape[:-1]:
            n *= d
        return n

    @property
    def cols(self) -> int:
        return self.shape[-1] if self.shape else 1

    @property
    def row_bytes(self) -> int:
        return tensor_row_bytes(self.cols, self.dtype)


class LycheeWriter:
    """Streaming writer for creating `.lychee` files."""

    def __init__(
        self,
        path: Union[str, Path],
        metadata: Dict[str, Any],
        tokenizer: Dict[str, Any],
        flags: int = 0,
    ) -> None:
        self.path = Path(path)
        self.metadata = dict(metadata)
        self.tokenizer = dict(tokenizer)
        self.flags = flags
        self._tensors: List[Tuple[str, QuantType, Tuple[int, ...], bytes]] = []

    def add_tensor(
        self,
        name: str,
        dtype: QuantType,
        shape: Sequence[int],
        payload: bytes,
    ) -> None:
        shape_tuple = tuple(int(d) for d in shape)
        expected = tensor_byte_size(shape_tuple, dtype)
        if len(payload) != expected:
            raise ValueError(
                f"Tensor '{name}' payload size mismatch: got {len(payload)}, "
                f"expected {expected} for shape {shape_tuple} dtype {dtype.name}"
            )
        self._tensors.append((name, dtype, shape_tuple, payload))

    def write(self) -> Dict[str, Any]:
        """Serialize header, metadata, tokenizer, tensor table, and aligned payloads."""
        # Record summary stats into metadata before serializing
        total_params = 0
        total_tensor_bytes = 0
        quant_hist: Dict[str, int] = {}
        for _, dtype, shape, payload in self._tensors:
            n = 1
            for d in shape:
                n *= d
            total_params += n
            total_tensor_bytes += len(payload)
            quant_hist[dtype.name] = quant_hist.get(dtype.name, 0) + n

        avg_bpw = (total_tensor_bytes * 8.0 / total_params) if total_params > 0 else 0.0
        self.metadata.setdefault("lychee", {})
        self.metadata["lychee"].update({
            "format_version": LYCHEE_VERSION,
            "total_params": total_params,
            "total_tensor_bytes": total_tensor_bytes,
            "avg_bits_per_weight": round(avg_bpw, 3),
            "compression_vs_fp16": round(16.0 / avg_bpw, 2) if avg_bpw > 0 else 0.0,
            "compression_vs_fp32": round(32.0 / avg_bpw, 2) if avg_bpw > 0 else 0.0,
            "quant_param_counts": quant_hist,
        })

        meta_bytes = json.dumps(self.metadata, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        tok_bytes = json.dumps(self.tokenizer, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        meta_offset = HEADER_SIZE
        tok_offset = meta_offset + len(meta_bytes)
        table_offset = tok_offset + len(tok_bytes)

        # Calculate exact tensor table byte length
        table_size = 0
        encoded_names: List[bytes] = []
        for name, dtype, shape, _ in self._tensors:
            nb = name.encode("utf-8")
            encoded_names.append(nb)
            # u16 name_len + name + u8 dtype + u8 ndim + u32*ndim + u64 offset + u64 size
            table_size += 2 + len(nb) + 1 + 1 + 4 * len(shape) + 8 + 8

        data_cursor = align_up(table_offset + table_size, TENSOR_ALIGNMENT)
        offsets: List[int] = []
        for _, _, _, payload in self._tensors:
            offsets.append(data_cursor)
            data_cursor = align_up(data_cursor + len(payload), TENSOR_ALIGNMENT)

        # Build binary tensor table
        table_buf = bytearray()
        for (name, dtype, shape, payload), nb, off in zip(self._tensors, encoded_names, offsets):
            table_buf.extend(struct.pack("<H", len(nb)))
            table_buf.extend(nb)
            table_buf.extend(struct.pack("<BB", int(dtype), len(shape)))
            for d in shape:
                table_buf.extend(struct.pack("<I", d))
            table_buf.extend(struct.pack("<QQ", off, len(payload)))
        table_bytes = bytes(table_buf)

        crc = zlib.crc32(meta_bytes)
        crc = zlib.crc32(tok_bytes, crc)
        crc = zlib.crc32(table_bytes, crc) & 0xFFFFFFFF

        header = struct.pack(
            "<8sIIQQQQIIQ",
            LYCHEE_MAGIC,
            LYCHEE_VERSION,
            self.flags,
            meta_offset,
            len(meta_bytes),
            tok_offset,
            len(tok_bytes),
            len(self._tensors),
            crc,
            table_offset,
        )
        assert len(header) == HEADER_SIZE

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "wb") as f:
            f.write(header)
            f.write(meta_bytes)
            f.write(tok_bytes)
            f.write(table_bytes)
            pos = table_offset + len(table_bytes)
            for (_, _, _, payload), off in zip(self._tensors, offsets):
                if off > pos:
                    f.write(b"\x00" * (off - pos))
                    pos = off
                f.write(payload)
                pos += len(payload)

        file_size = os.path.getsize(self.path)
        return {
            "path": str(self.path),
            "file_size_bytes": file_size,
            "total_params": total_params,
            "avg_bits_per_weight": round(avg_bpw, 3),
            "compression_vs_fp16": round(16.0 / avg_bpw, 2) if avg_bpw > 0 else 0.0,
            "tensor_count": len(self._tensors),
            "quant_param_counts": quant_hist,
        }


class LycheeReader:
    """Memory-mapped zero-copy reader for `.lychee` files."""

    def __init__(self, path: Union[str, Path], verify_crc: bool = True) -> None:
        self.path = Path(path)
        self._file: Optional[BinaryIO] = None
        self._mm: Optional[mmap.mmap] = None
        self._buf: Optional[memoryview] = None
        try:
            self._file = open(self.path, "rb")
            self.file_size = os.path.getsize(self.path)
            if self.file_size < HEADER_SIZE:
                raise ValueError(
                    f"File too small to be a valid .lychee file: {self.file_size} bytes"
                )
            self._mm = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
            self._buf = memoryview(self._mm)

            (
                magic,
                version,
                flags,
                meta_offset,
                meta_size,
                tok_offset,
                tok_size,
                tensor_count,
                header_crc,
                table_offset,
            ) = struct.unpack_from("<8sIIQQQQIIQ", self._buf, 0)

            if magic != LYCHEE_MAGIC:
                raise ValueError(f"Invalid .lychee magic: {magic!r}")
            if version != LYCHEE_VERSION:
                raise ValueError(f"Unsupported .lychee version: {version}")
            if (
                meta_offset + meta_size > self.file_size
                or tok_offset + tok_size > self.file_size
                or table_offset > self.file_size
            ):
                raise ValueError("Corrupt .lychee header: section offsets exceed file size")

            self.version = version
            self.flags = flags

            meta_bytes = bytes(self._buf[meta_offset : meta_offset + meta_size])
            tok_bytes = bytes(self._buf[tok_offset : tok_offset + tok_size])

            # Parse binary tensor table
            cursor = table_offset
            self.tensors: Dict[str, TensorInfo] = {}
            self.tensor_list: List[TensorInfo] = []
            for _ in range(tensor_count):
                if cursor + 2 > self.file_size:
                    raise ValueError("Truncated .lychee tensor table")
                (name_len,) = struct.unpack_from("<H", self._buf, cursor)
                cursor += 2
                name = bytes(self._buf[cursor : cursor + name_len]).decode("utf-8")
                cursor += name_len
                dtype_id, ndim = struct.unpack_from("<BB", self._buf, cursor)
                cursor += 2
                dims = struct.unpack_from(f"<{ndim}I", self._buf, cursor)
                cursor += 4 * ndim
                offset, size = struct.unpack_from("<QQ", self._buf, cursor)
                cursor += 16
                if offset + size > self.file_size:
                    raise ValueError(f"Tensor '{name}' points past EOF")
                info = TensorInfo(
                    name=name,
                    dtype=QuantType(dtype_id),
                    shape=tuple(dims),
                    offset=offset,
                    size=size,
                )
                self.tensors[name] = info
                self.tensor_list.append(info)

            table_bytes = bytes(self._buf[table_offset:cursor])
            if verify_crc:
                crc = zlib.crc32(meta_bytes)
                crc = zlib.crc32(tok_bytes, crc)
                crc = zlib.crc32(table_bytes, crc) & 0xFFFFFFFF
                if crc != header_crc:
                    raise ValueError(f"Header CRC32 mismatch: expected {header_crc:#x}, got {crc:#x}")

            self.metadata: Dict[str, Any] = json.loads(meta_bytes.decode("utf-8"))
            self.tokenizer_data: Dict[str, Any] = json.loads(tok_bytes.decode("utf-8"))
        except Exception:
            self.close()
            raise

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def get_tensor_bytes(self, name: str) -> memoryview:
        info = self.tensors[name]
        return self._buf[info.offset : info.offset + info.size]

    def get_tensor_u8(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        return np.frombuffer(self._buf[info.offset : info.offset + info.size], dtype=np.uint8)

    def get_row_u8(self, name: str, row: int) -> np.ndarray:
        info = self.tensors[name]
        rb = info.row_bytes
        start = info.offset + row * rb
        return np.frombuffer(self._buf[start : start + rb], dtype=np.uint8)

    def close(self) -> None:
        if self._buf is not None:
            try:
                self._buf.release()
            except BufferError:
                pass
            self._buf = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass
            self._mm = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "LycheeReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


def inspect_lychee(path: Union[str, Path]) -> Dict[str, Any]:
    """Return a rich inspection dictionary for a `.lychee` file."""
    with LycheeReader(path) as reader:
        by_dtype: Dict[str, Dict[str, int]] = {}
        for t in reader.tensor_list:
            d = by_dtype.setdefault(t.dtype.name, {"tensors": 0, "params": 0, "bytes": 0})
            d["tensors"] += 1
            d["params"] += t.numel
            d["bytes"] += t.size
        return {
            "path": str(reader.path),
            "file_size_bytes": reader.file_size,
            "version": reader.version,
            "architecture": reader.metadata.get("architecture"),
            "model_name": reader.metadata.get("model_name"),
            "config": reader.metadata.get("config", {}),
            "lychee": reader.metadata.get("lychee", {}),
            "tokenizer": {
                "type": reader.tokenizer_data.get("type"),
                "vocab_size": len(reader.tokenizer_data.get("vocab", [])),
                "num_merges": len(reader.tokenizer_data.get("merges", [])),
            },
            "tensor_count": len(reader.tensor_list),
            "quant_breakdown": by_dtype,
        }
