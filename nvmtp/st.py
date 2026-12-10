"""Lettore safetensors minimale basato su numpy + mmap.

numpy non conosce bfloat16 né float8, quindi i tensori vengono restituiti come
byte grezzi e decodificati in ``formats``. Così il tool non dipende da torch.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

# dtype safetensors -> dtype numpy con cui leggere i byte grezzi
_RAW = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,
    "F8_E4M3": np.uint8,
    "F8_E5M2": np.uint8,
    "U8": np.uint8,
    "I8": np.int8,
    "I16": np.int16,
    "I32": np.int32,
    "I64": np.int64,
    "U16": np.uint16,
    "U32": np.uint32,
    "U64": np.uint64,
    "BOOL": np.bool_,
}


class TensorInfo:
    __slots__ = ("name", "dtype", "shape", "file", "start", "end")

    def __init__(self, name, dtype, shape, file, start, end):
        self.name = name
        self.dtype = dtype
        self.shape = tuple(shape)
        self.file = file
        self.start = start
        self.end = end

    @property
    def nbytes(self) -> int:
        return self.end - self.start

    def __repr__(self):
        return f"TensorInfo({self.name}, {self.dtype}, {self.shape})"


class SafetensorsFile:
    def __init__(self, path: Path):
        self.path = Path(path)
        with open(self.path, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        self.data_offset = 8 + n
        self.metadata = header.pop("__metadata__", None) or {}
        self.tensors: dict[str, TensorInfo] = {}
        for name, h in header.items():
            s, e = h["data_offsets"]
            self.tensors[name] = TensorInfo(
                name, h["dtype"], h["shape"], self.path,
                self.data_offset + s, self.data_offset + e,
            )
        self._mm = None

    def raw(self, name: str) -> np.ndarray:
        """Restituisce il tensore come array numpy dei byte grezzi (vedi _RAW)."""
        info = self.tensors[name]
        if info.dtype not in _RAW:
            raise ValueError(f"dtype safetensors non supportato: {info.dtype} ({name})")
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r")
        buf = self._mm[info.start:info.end]
        return buf.view(_RAW[info.dtype]).reshape(info.shape)

    def close(self):
        self._mm = None
