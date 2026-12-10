"""Decodifica dei formati usati da NVIDIA ModelOpt: BF16, FP8 E4M3, NVFP4.

NVFP4 (ModelOpt, ``quant_algo: NVFP4``):
  * ``<x>.weight``          uint8 [out, in/2], due valori FP4 E2M1 per byte,
                             nibble basso = elemento di indice pari
  * ``<x>.weight_scale``    float8_e4m3 [out, in/16], una scala per blocco da 16
  * ``<x>.weight_scale_2``  float32 scalare, scala globale del tensore
  * ``<x>.input_scale``     scala delle attivazioni (inutile per i pesi: scartata)
  w = e2m1(q) * float(weight_scale) * weight_scale_2
"""

from __future__ import annotations

import numpy as np

NVFP4_BLOCK = 16

# FP4 E2M1: bit 3 = segno, bit 0-2 = magnitudo
_E2M1 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _build_e4m3_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if b & 0x80 else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0xF and man == 0x7:
            lut[b] = np.nan  # E4M3FN: niente infiniti, solo NaN
        elif exp == 0:
            lut[b] = sign * (man / 8.0) * 2.0 ** -6
        else:
            lut[b] = sign * (1.0 + man / 8.0) * 2.0 ** (exp - 7)
    return lut


_E4M3 = _build_e4m3_lut()


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def e4m3_to_f32(raw_u8: np.ndarray) -> np.ndarray:
    return _E4M3[raw_u8]


def to_f32(raw: np.ndarray, st_dtype: str) -> np.ndarray:
    if st_dtype == "BF16":
        return bf16_to_f32(raw)
    if st_dtype == "F8_E4M3":
        return e4m3_to_f32(raw)
    if st_dtype in ("F16", "F32", "F64"):
        return raw.astype(np.float32)
    raise ValueError(f"impossibile convertire {st_dtype} in float")


def unpack_e2m1(packed: np.ndarray) -> np.ndarray:
    """uint8 [..., n/2] -> float32 [..., n] (nibble basso per primo)."""
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.float32)
    out[..., 0::2] = _E2M1[packed & 0x0F]
    out[..., 1::2] = _E2M1[packed >> 4]
    return out


def dequant_nvfp4(packed: np.ndarray, block_scale_e4m3: np.ndarray,
                  global_scale: float, block: int = NVFP4_BLOCK) -> np.ndarray:
    w = unpack_e2m1(packed)
    scale = e4m3_to_f32(block_scale_e4m3) * np.float32(global_scale)
    if scale.shape[-1] * block != w.shape[-1]:
        raise ValueError(
            f"forma scale {scale.shape} incompatibile con pesi {w.shape} (blocco {block})"
        )
    w = w.reshape(w.shape[:-1] + (scale.shape[-1], block))
    w *= scale[..., None]
    return w.reshape(w.shape[:-2] + (-1,))


def dequant_fp8(w_f32: np.ndarray, scale_f32: np.ndarray) -> np.ndarray:
    """FP8 con scala per-tensore, per-canale o a blocchi 2D."""
    s = np.asarray(scale_f32, dtype=np.float32)
    if s.size == 1:
        return w_f32 * s.reshape(())
    if s.ndim == w_f32.ndim and all(
        ws % ss == 0 for ws, ss in zip(w_f32.shape, s.shape)
    ):
        # scala a blocchi (es. 128x128) o per-canale [out, 1]
        for ax, (ws, ss) in enumerate(zip(w_f32.shape, s.shape)):
            if ss != ws:
                s = np.repeat(s, ws // ss, axis=ax)
        return w_f32 * s
    return w_f32 * s.reshape(s.shape + (1,) * (w_f32.ndim - s.ndim))
