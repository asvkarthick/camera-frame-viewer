"""
framecore.py - core logic of the Camera Frame Viewer (Python edition).

Decodes headerless camera frames, renders them to RGB888, and crops /
downscales them *in their own input format* (the result can be written back
as a file of the same type).

Supported input formats
-----------------------
BAYER_RGGB, BAYER_BGGR   unpacked Bayer, 8-bit (1 byte/px) or 9..16-bit (16-bit LE words)
RAW8                     1 byte/px, monochrome or Bayer (RGGB/BGGR/GRBG/GBRG)
RAW10                    MIPI CSI-2 packed (4 px in 5 bytes) or unpacked 16-bit LE,
                         monochrome or Bayer
YUV420P (I420), NV12, NV21
YUYV, UYVY (packed 4:2:2), YUV422P (planar 4:2:2)
YUV444P (planar), YUV444 (packed Y,U,V per pixel)
RGB888                   packed 24-bit, RGB or BGR byte order

Only numpy is required.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

FORMATS = {
    "BAYER_RGGB": ("raw", "Bayer RGGB (unpacked, 8 or 10-16 bit in 16-bit LE)"),
    "BAYER_BGGR": ("raw", "Bayer BGGR (unpacked, 8 or 10-16 bit in 16-bit LE)"),
    "RAW8": ("raw", "RAW8 - 1 byte/pixel, mono or Bayer"),
    "RAW10": ("raw", "RAW10 - MIPI packed or unpacked 16-bit, mono or Bayer"),
    "YUV420P": ("yuv", "YUV420 planar (I420): Y, U, V"),
    "NV12": ("yuv", "NV12: Y plane + interleaved UV (4:2:0)"),
    "NV21": ("yuv", "NV21: Y plane + interleaved VU (4:2:0)"),
    "YUYV": ("yuv", "YUV422 packed YUYV (Y0 U Y1 V)"),
    "UYVY": ("yuv", "YUV422 packed UYVY (U Y0 V Y1)"),
    "YUV422P": ("yuv", "YUV422 planar: Y, U, V (U/V half width)"),
    "YUV444P": ("yuv", "YUV444 planar: Y, U, V full size"),
    "YUV444": ("yuv", "YUV444 packed: Y U V per pixel"),
    "RGB888": ("rgb", "RGB888 packed 24-bit (RGB or BGR order)"),
}

CHROMA = {  # chroma subsampling (sx, sy)
    "YUV420P": (2, 2), "NV12": (2, 2), "NV21": (2, 2),
    "YUYV": (2, 1), "UYVY": (2, 1), "YUV422P": (2, 1),
    "YUV444P": (1, 1), "YUV444": (1, 1),
}

CFA_PATTERNS = ("RGGB", "BGGR", "GRBG", "GBRG")

COMMON_RESOLUTIONS = [
    (160, 120), (176, 144), (320, 240), (352, 288), (640, 360), (640, 480),
    (720, 480), (720, 576), (800, 600), (1024, 768), (1280, 720), (1280, 800),
    (1280, 960), (1280, 1024), (1600, 1200), (1920, 1080), (1920, 1200),
    (2048, 1536), (2560, 1440), (2592, 1944), (3264, 2448), (3840, 2160),
    (4000, 3000), (4032, 3024), (4096, 2160), (4208, 3120), (4656, 3496),
]


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ----------------------------------------------------------------------------
# Frame specification
# ----------------------------------------------------------------------------
@dataclass
class FrameSpec:
    fmt: str
    width: int
    height: int
    bits: int = 8            # BAYER_*: 8 (1 byte/px) or 9..16 (16-bit LE container)
    sensor: str = "bayer"    # RAW8/RAW10: "mono" or "bayer"
    cfa: str = "RGGB"        # RAW8/RAW10 Bayer pattern
    packing: str = "mipi"    # RAW10: "mipi" (4 px / 5 bytes) or "unpacked" (16-bit LE)
    rgb_order: str = "RGB"   # RGB888: "RGB" or "BGR"
    stride: int = 0          # line stride in bytes for single-plane formats (0 = tight)
    offset: int = 0          # header bytes to skip
    frame: int = 0           # frame index inside a multi-frame file

    def __post_init__(self):
        self.fmt = self.fmt.upper()
        if self.fmt not in FORMATS:
            raise ValueError(f"Unknown format '{self.fmt}'. Choose from: {', '.join(FORMATS)}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Width and height must be positive")
        if self.fmt in ("YUYV", "UYVY") and self.width % 2:
            raise ValueError("Packed YUV422 needs an even width")
        if self.fmt.startswith("BAYER") and not (self.bits == 8 or 9 <= self.bits <= 16):
            raise ValueError("Bayer bit depth must be 8 or 9..16")
        if self.cfa.upper() not in CFA_PATTERNS:
            raise ValueError(f"CFA pattern must be one of {CFA_PATTERNS}")
        self.cfa = self.cfa.upper()
        lb = self.line_bytes()
        if self.stride and lb is not None and self.stride < lb:
            raise ValueError(f"Stride {self.stride} is smaller than one line ({lb} bytes)")

    @property
    def kind(self) -> str:
        return FORMATS[self.fmt][0]

    @property
    def cfa_pattern(self) -> Optional[str]:
        if self.fmt == "BAYER_RGGB":
            return "RGGB"
        if self.fmt == "BAYER_BGGR":
            return "BGGR"
        if self.fmt in ("RAW8", "RAW10") and self.sensor == "bayer":
            return self.cfa
        return None

    @property
    def bit_depth(self) -> int:
        if self.fmt == "RAW8":
            return 8
        if self.fmt == "RAW10":
            return 10
        return self.bits if self.kind == "raw" else 8

    @property
    def mipi10(self) -> bool:
        return self.fmt == "RAW10" and self.packing == "mipi"

    def line_bytes(self) -> Optional[int]:
        """Tight bytes per line for single-plane formats, None for planar ones."""
        w = self.width
        if self.fmt in ("BAYER_RGGB", "BAYER_BGGR"):
            return w if self.bits <= 8 else 2 * w
        if self.fmt == "RAW8":
            return w
        if self.fmt == "RAW10":
            return _ceil_div(w, 4) * 5 if self.mipi10 else 2 * w
        if self.fmt in ("RGB888", "YUV444"):
            return 3 * w
        if self.fmt in ("YUYV", "UYVY"):
            return 2 * w
        return None

    def frame_size(self) -> int:
        lb = self.line_bytes()
        if lb is not None:
            return (self.stride or lb) * self.height
        sx, sy = CHROMA[self.fmt]
        cw, ch = _ceil_div(self.width, sx), _ceil_div(self.height, sy)
        return self.width * self.height + 2 * cw * ch

    def alignment(self):
        """(x, y, w, h) alignment that keeps the format valid after a crop."""
        if self.kind == "raw":
            a = 2 if self.cfa_pattern else 1
            aw = 4 if self.mipi10 else a
            return a, a, aw, a
        if self.kind == "yuv":
            sx, sy = CHROMA[self.fmt]
            return sx, sy, sx, sy
        return 1, 1, 1, 1

    def with_size(self, w: int, h: int) -> "FrameSpec":
        """Spec for an output frame of the same type, tightly packed, no header."""
        return replace(self, width=w, height=h, stride=0, offset=0, frame=0)


# ----------------------------------------------------------------------------
# Decoded frame
# ----------------------------------------------------------------------------
@dataclass
class Frame:
    kind: str                       # "raw" | "yuv" | "rgb"
    width: int
    height: int
    raw: Optional[np.ndarray] = None    # uint16 HxW
    bits: int = 8
    cfa: Optional[str] = None
    y: Optional[np.ndarray] = None      # uint8 HxW
    u: Optional[np.ndarray] = None      # uint8 (H/sy)x(W/sx)
    v: Optional[np.ndarray] = None
    sx: int = 1
    sy: int = 1
    rgb: Optional[np.ndarray] = None    # uint8 HxWx3


def frame_count(file_size: int, spec: FrameSpec) -> int:
    return max(0, (file_size - spec.offset) // spec.frame_size())


def guess_resolutions(file_size: int, spec: FrameSpec):
    """Common resolutions whose frame size divides the file size exactly."""
    out = []
    for w, h in COMMON_RESOLUTIONS:
        try:
            s = replace(spec, width=w, height=h, stride=0)
        except ValueError:
            continue
        fs = s.frame_size()
        n = (file_size - spec.offset) // fs
        if n >= 1 and (file_size - spec.offset) % fs == 0:
            out.append((w, h, n))
    return out


def decode(buf: bytes, spec: FrameSpec) -> Frame:
    need = spec.frame_size()
    start = spec.offset + spec.frame * need
    if len(buf) < start + need:
        raise ValueError(
            f"File too small: frame {spec.frame} of {spec.fmt} {spec.width}x{spec.height} "
            f"needs bytes {start}..{start + need}, file has {len(buf)} bytes")
    mv = np.frombuffer(buf, np.uint8, count=need, offset=start)
    w, h = spec.width, spec.height
    lb = spec.line_bytes()
    rows = mv.reshape(h, spec.stride or lb)[:, :lb] if lb is not None else None

    if spec.kind == "raw":
        bd = spec.bit_depth
        if spec.mipi10:
            g = np.ascontiguousarray(rows).reshape(h, -1, 5).astype(np.uint16)
            lo = g[..., 4]
            px = np.empty((h, g.shape[1], 4), np.uint16)
            for i in range(4):
                px[..., i] = (g[..., i] << 2) | ((lo >> (2 * i)) & 3)
            data = px.reshape(h, -1)[:, :w]
        elif lb == w:
            data = rows.astype(np.uint16)
        else:
            data = rows.copy().view("<u2").astype(np.uint16) & ((1 << bd) - 1)
        return Frame("raw", w, h, raw=np.ascontiguousarray(data), bits=bd, cfa=spec.cfa_pattern)

    if spec.kind == "rgb":
        rgb = rows.reshape(h, w, 3)
        if spec.rgb_order == "BGR":
            rgb = rgb[..., ::-1]
        return Frame("rgb", w, h, rgb=np.ascontiguousarray(rgb))

    f = spec.fmt
    sx, sy = CHROMA[f]
    cw, ch = _ceil_div(w, sx), _ceil_div(h, sy)
    if f == "YUYV":
        y, u, v = rows[:, 0::2], rows[:, 1::4], rows[:, 3::4]
    elif f == "UYVY":
        u, y, v = rows[:, 0::4], rows[:, 1::2], rows[:, 2::4]
    elif f == "YUV444":
        p = rows.reshape(h, w, 3)
        y, u, v = p[..., 0], p[..., 1], p[..., 2]
    else:
        y = mv[: w * h].reshape(h, w)
        rest = mv[w * h:]
        if f in ("NV12", "NV21"):
            uv = rest.reshape(ch, 2 * cw)
            a, b = uv[:, 0::2], uv[:, 1::2]
            u, v = (a, b) if f == "NV12" else (b, a)
        else:
            u = rest[: cw * ch].reshape(ch, cw)
            v = rest[cw * ch: 2 * cw * ch].reshape(ch, cw)
    c = np.ascontiguousarray
    return Frame("yuv", w, h, y=c(y), u=c(u), v=c(v), sx=sx, sy=sy)


def encode(fr: Frame, spec: FrameSpec) -> bytes:
    """Serialise a frame in the format described by `spec` (tight stride, no header)."""
    w, h = fr.width, fr.height
    f = spec.fmt
    if fr.kind == "raw":
        d = fr.raw
        if spec.mipi10:
            pw = _ceil_div(w, 4) * 4
            p = np.zeros((h, pw), np.uint16)
            p[:, :w] = d
            g = p.reshape(h, -1, 4)
            out = np.empty((h, g.shape[1], 5), np.uint8)
            out[..., :4] = (g >> 2).astype(np.uint8)
            out[..., 4] = ((g[..., 0] & 3) | ((g[..., 1] & 3) << 2)
                           | ((g[..., 2] & 3) << 4) | ((g[..., 3] & 3) << 6)).astype(np.uint8)
            return out.tobytes()
        if spec.bit_depth <= 8:
            return d.astype(np.uint8).tobytes()
        return d.astype("<u2").tobytes()
    if fr.kind == "rgb":
        a = fr.rgb[..., ::-1] if spec.rgb_order == "BGR" else fr.rgb
        return np.ascontiguousarray(a).tobytes()
    y, u, v = fr.y, fr.u, fr.v
    if f in ("YUYV", "UYVY"):
        row = np.empty((h, 2 * w), np.uint8)
        if f == "YUYV":
            row[:, 0::2], row[:, 1::4], row[:, 3::4] = y, u, v
        else:
            row[:, 1::2], row[:, 0::4], row[:, 2::4] = y, u, v
        return row.tobytes()
    if f == "YUV444":
        return np.stack([y, u, v], -1).tobytes()
    if f in ("NV12", "NV21"):
        uv = np.empty((u.shape[0], 2 * u.shape[1]), np.uint8)
        first, second = (u, v) if f == "NV12" else (v, u)
        uv[:, 0::2], uv[:, 1::2] = first, second
        return y.tobytes() + uv.tobytes()
    return y.tobytes() + u.tobytes() + v.tobytes()


# ----------------------------------------------------------------------------
# Rendering to RGB888
# ----------------------------------------------------------------------------
def _to_u8(a: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(a + 0.5), 0, 255).astype(np.uint8)


def cfa_channel_map(h: int, w: int, cfa: str) -> np.ndarray:
    """HxW array of channel indices (0=R, 1=G, 2=B) for a Bayer pattern."""
    idx = np.array(["RGB".index(c) for c in cfa], np.uint8).reshape(2, 2)
    return np.tile(idx, (_ceil_div(h, 2), _ceil_div(w, 2)))[:h, :w]


def _box3(a: np.ndarray) -> np.ndarray:
    p = np.pad(a, 1)
    return (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
            p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:] +
            p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])


def demosaic_bilinear(f: np.ndarray, cfa: str) -> np.ndarray:
    """Bilinear demosaic: each missing colour = mean of same-colour pixels in the 3x3 window."""
    cmap = cfa_channel_map(*f.shape, cfa)
    out = np.empty(f.shape + (3,), np.float64)
    for c in range(3):
        m = (cmap == c).astype(np.float64)
        num, den = _box3(f * m), _box3(m)
        out[..., c] = np.where(cmap == c, f, num / np.maximum(den, 1e-12))
    return out


YUV_MATRICES = {
    # (Rv, Gu, Gv, Bu)
    "bt601": (1.402, 0.344136, 0.714136, 1.772),
    "bt709": (1.5748, 0.187324, 0.468124, 1.8556),
}


def yuv_to_rgb(fr: Frame, matrix: str = "bt601", yuv_range: str = "limited") -> np.ndarray:
    h, w = fr.height, fr.width
    Y = fr.y.astype(np.float64)
    U = np.repeat(np.repeat(fr.u, fr.sy, 0), fr.sx, 1)[:h, :w].astype(np.float64)
    V = np.repeat(np.repeat(fr.v, fr.sy, 0), fr.sx, 1)[:h, :w].astype(np.float64)
    if yuv_range == "limited":
        Y = (Y - 16) * (255 / 219)
        U = (U - 128) * (255 / 224)
        V = (V - 128) * (255 / 224)
    else:
        U = U - 128
        V = V - 128
    rv, gu, gv, bu = YUV_MATRICES[matrix]
    return _to_u8(np.stack([Y + rv * V, Y - gu * U - gv * V, Y + bu * U], -1))


def render(fr: Frame, demosaic: bool = True, bayer_view: str = "gray", black_level: int = 0,
           awb: bool = False, gamma: bool = False, matrix: str = "bt601",
           yuv_range: str = "limited") -> np.ndarray:
    """Return an HxWx3 uint8 RGB888 image."""
    if fr.kind == "rgb":
        return fr.rgb.copy()
    if fr.kind == "yuv":
        return yuv_to_rgb(fr, matrix, yuv_range)
    maxv = (1 << fr.bits) - 1
    bl = max(0, min(int(black_level), maxv - 1))
    f = np.clip((fr.raw.astype(np.float64) - bl) / (maxv - bl), 0, 1)
    if fr.cfa is None:
        rgb = np.repeat(f[..., None], 3, 2)
    elif demosaic:
        rgb = demosaic_bilinear(f, fr.cfa)
        if awb:
            m = rgb.reshape(-1, 3).mean(0)
            rgb = np.clip(rgb * (m[1] / np.maximum(m, 1e-9)), 0, 1)
    elif bayer_view == "cfa":
        cmap = cfa_channel_map(fr.height, fr.width, fr.cfa)
        rgb = np.zeros(f.shape + (3,))
        for c in range(3):
            rgb[..., c] = np.where(cmap == c, f, 0)
    else:
        rgb = np.repeat(f[..., None], 3, 2)
    if gamma:
        rgb = rgb ** (1 / 2.2)
    return _to_u8(rgb * 255)


# ----------------------------------------------------------------------------
# Crop and downscale in the SAME input format
# ----------------------------------------------------------------------------
def align_crop(spec: FrameSpec, W: int, H: int, x: int, y: int, w: int, h: int):
    ax, ay, aw, ah = spec.alignment()
    x = max(0, min(int(x), W - 1))
    y = max(0, min(int(y), H - 1))
    x -= x % ax
    y -= y % ay
    w = min(int(w), W - x)
    h = min(int(h), H - y)
    w -= w % aw
    h -= h % ah
    if w <= 0 or h <= 0:
        raise ValueError("Crop region is empty after alignment "
                         f"(format needs x%{ax}, y%{ay}, w%{aw}, h%{ah} == 0)")
    return x, y, w, h


def crop(fr: Frame, spec: FrameSpec, x: int, y: int, w: int, h: int):
    """Crop; returns (frame, (x, y, w, h) actually used after alignment)."""
    x, y, w, h = align_crop(spec, fr.width, fr.height, x, y, w, h)
    if fr.kind == "raw":
        return replace(fr, width=w, height=h, raw=fr.raw[y:y + h, x:x + w].copy()), (x, y, w, h)
    if fr.kind == "rgb":
        return replace(fr, width=w, height=h, rgb=fr.rgb[y:y + h, x:x + w].copy()), (x, y, w, h)
    sx, sy = fr.sx, fr.sy
    cs = (slice(y // sy, (y + h) // sy), slice(x // sx, (x + w) // sx))
    return replace(fr, width=w, height=h, y=fr.y[y:y + h, x:x + w].copy(),
                   u=fr.u[cs].copy(), v=fr.v[cs].copy()), (x, y, w, h)


def _box(a: np.ndarray, n: int, oh: int, ow: int) -> np.ndarray:
    a = a[: oh * n, : ow * n].astype(np.float64)
    if a.ndim == 2:
        r = a.reshape(oh, n, ow, n).mean((1, 3))
    else:
        r = a.reshape(oh, n, ow, n, a.shape[2]).mean((1, 3))
    return np.floor(r + 0.5)


def downscale(fr: Frame, spec: FrameSpec, n: int) -> Frame:
    """Integer box-filter downscale by `n`, keeping the input format (and Bayer pattern)."""
    n = int(n)
    if n <= 1:
        return fr
    W, H = fr.width, fr.height
    if fr.kind == "raw":
        if fr.cfa:
            hw, hh = (W // 2) // n, (H // 2) // n
            if spec.mipi10:
                hw -= hw % 2
            if hw <= 0 or hh <= 0:
                raise ValueError("Downscale factor too large for this image")
            out = np.empty((2 * hh, 2 * hw), np.uint16)
            for i in range(2):
                for j in range(2):
                    out[i::2, j::2] = _box(fr.raw[i::2, j::2], n, hh, hw)
        else:
            _, _, aw, ah = spec.alignment()
            ow, oh = W // n, H // n
            ow -= ow % aw
            oh -= oh % ah
            if ow <= 0 or oh <= 0:
                raise ValueError("Downscale factor too large for this image")
            out = _box(fr.raw, n, oh, ow).astype(np.uint16)
        return replace(fr, width=out.shape[1], height=out.shape[0], raw=out)
    if fr.kind == "rgb":
        ow, oh = W // n, H // n
        if ow <= 0 or oh <= 0:
            raise ValueError("Downscale factor too large for this image")
        return replace(fr, width=ow, height=oh, rgb=_box(fr.rgb, n, oh, ow).astype(np.uint8))
    sx, sy = fr.sx, fr.sy
    ow, oh = W // n, H // n
    ow -= ow % sx
    oh -= oh % sy
    if ow <= 0 or oh <= 0:
        raise ValueError("Downscale factor too large for this image")
    return replace(fr, width=ow, height=oh,
                   y=_box(fr.y, n, oh, ow).astype(np.uint8),
                   u=_box(fr.u, n, oh // sy, ow // sx).astype(np.uint8),
                   v=_box(fr.v, n, oh // sy, ow // sx).astype(np.uint8))


def pixel_info(fr: Frame, x: int, y: int) -> str:
    """Source values at (x, y) as text."""
    if fr.kind == "raw":
        val = int(fr.raw[y, x])
        if fr.cfa:
            return f"{fr.cfa[(y % 2) * 2 + (x % 2)]}={val}"
        return f"V={val}"
    if fr.kind == "yuv":
        return (f"Y={fr.y[y, x]} U={fr.u[y // fr.sy, x // fr.sx]} "
                f"V={fr.v[y // fr.sy, x // fr.sx]}")
    r, g, b = fr.rgb[y, x]
    return f"R={r} G={g} B={b}"


def output_extension(spec: FrameSpec) -> str:
    return {"BAYER_RGGB": "raw", "BAYER_BGGR": "raw", "RAW8": "raw8", "RAW10": "raw10",
            "RGB888": "rgb"}.get(spec.fmt, spec.fmt.lower())


# ----------------------------------------------------------------------------
# Test pattern generator
# ----------------------------------------------------------------------------
PATTERNS = {
    "colorbars": "8 vertical 75% colour bars: white, yellow, cyan, green, magenta, red, blue, black",
    "ramp_h": "Horizontal gray ramp, black (left) to white (right)",
    "ramp_v": "Vertical gray ramp, black (top) to white (bottom)",
    "rgb_ramp": "Three horizontal bands with R, G and B ramps",
    "checker": "Black/white checkerboard, square size = cell",
    "grid": "White grid every `cell` pixels on black, red centre cross-hair",
    "zoneplate": "Circular zone plate, frequency rises to Nyquist at the edge (aliasing / demosaic test)",
    "colorchecker": "24-patch colour checker (approximate sRGB values of the classic chart)",
    "solid": "Single flat colour",
    "noise": "Uniform random RGB noise (deterministic for a given seed)",
    "composite": "Colour bars + hue ramp + gray ramp + fine checker + orange disc",
}

BARS75 = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0],
                   [1, 0, 1], [1, 0, 0], [0, 0, 1], [0, 0, 0]], np.float64) * 0.75

COLORCHECKER = np.array([
    (115, 82, 68), (194, 150, 130), (98, 122, 157), (87, 108, 67), (133, 128, 177), (103, 189, 170),
    (214, 126, 44), (80, 91, 166), (193, 90, 99), (94, 60, 108), (157, 188, 64), (224, 163, 46),
    (56, 61, 150), (70, 148, 73), (175, 54, 60), (231, 199, 31), (187, 86, 149), (8, 133, 161),
    (243, 243, 242), (200, 200, 200), (160, 160, 160), (122, 122, 121), (85, 85, 85), (52, 52, 52),
], np.float64) / 255

YUV_KRB = {"bt601": (0.299, 0.114), "bt709": (0.2126, 0.0722)}


def _hash01(x, y, s: int) -> np.ndarray:
    """Deterministic 32-bit integer hash -> [0, 1). Identical to hash01() in the HTML viewer."""
    M = 0xFFFFFFFF
    x = x.astype(np.uint64)
    y = y.astype(np.uint64)
    h = (x * np.uint64(374761393) + y * np.uint64(668265263)
         + np.uint64((s * 2246822519) & M)) & np.uint64(M)
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(1274126177)) & np.uint64(M)
    h = h ^ (h >> np.uint64(16))
    return h.astype(np.float64) / 4294967296.0


def pattern_rgb(name: str, w: int, h: int, cell: int = 32, color=(255, 255, 255),
                seed: int = 1) -> np.ndarray:
    """Return the pattern as float64 HxWx3 RGB in 0..1 (display-referred, sRGB-like)."""
    if name not in PATTERNS:
        raise ValueError(f"Unknown pattern '{name}'. Choose from: {', '.join(PATTERNS)}")
    cell = max(1, int(cell))
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3))
    if name == "colorbars":
        img = BARS75[np.minimum(xx * 8 // w, 7)]
    elif name == "ramp_h":
        img[:] = (xx / max(w - 1, 1))[..., None]
    elif name == "ramp_v":
        img[:] = (yy / max(h - 1, 1))[..., None]
    elif name == "rgb_ramp":
        band = np.minimum(yy * 3 // h, 2)
        r = xx / max(w - 1, 1)
        for c in range(3):
            img[..., c] = np.where(band == c, r, 0.0)
    elif name == "checker":
        img[:] = (((xx // cell) + (yy // cell)) % 2 == 0)[..., None] * 1.0
    elif name == "grid":
        line = (xx % cell == 0) | (yy % cell == 0) | (xx == w - 1) | (yy == h - 1)
        img[line] = 1.0
        img[(xx == w // 2) | (yy == h // 2)] = (1.0, 0.0, 0.0)
    elif name == "zoneplate":
        cx, cy, R = (w - 1) / 2, (h - 1) / 2, max(w, h) / 2
        r2 = (xx - cx) * (xx - cx) + (yy - cy) * (yy - cy)
        img[:] = (0.5 + 0.5 * np.cos(np.pi * r2 / (2 * R)))[..., None]
    elif name == "colorchecker":
        img[:] = 0.1
        col, row = xx * 6 // w, yy * 4 // h
        fx = (xx * 6 - col * w) / w           # position inside the patch, 0..1
        fy = (yy * 4 - row * h) / h
        inside = (fx >= 0.08) & (fx < 0.92) & (fy >= 0.08) & (fy < 0.92)
        img[inside] = COLORCHECKER[(row * 6 + col)[inside]]
    elif name == "solid":
        img[:] = np.asarray(color, np.float64) / 255
    elif name == "noise":
        for c in range(3):
            img[..., c] = _hash01(xx, yy, seed * 3 + c)
    elif name == "composite":
        xf, yf = xx.astype(np.float64), yy.astype(np.float64)
        top = yf < h * 0.45
        img[top] = (BARS75 / 0.75 * 0.85)[np.minimum((xf[top] * 8 // w).astype(int), 7)]
        mid = (yf >= h * 0.45) & (yf < h * 0.65)
        img[mid] = np.stack([xf / w, 1 - xf / w, (xf / w) ** 2], -1)[mid]
        low = yf >= h * 0.65
        img[low] = (xf / w)[low][..., None]
        cx, cy, rad = w * 0.75, h * 0.82, h * 0.12
        img[(xf - cx) ** 2 + (yf - cy) ** 2 < rad ** 2] = (0.95, 0.55, 0.15)
        img[low & (xf < w * 0.25) & ((xf // 2 + yf // 2) % 2 == 0)] = 1.0
    return img


def frame_from_rgb(img: np.ndarray, spec: FrameSpec, linear: bool = False, black: int = 0,
                   matrix: str = "bt601", yuv_range: str = "limited") -> Frame:
    """Convert a float RGB image (0..1) into a Frame of the format described by `spec`.

    RAW/Bayer: Bayer formats sample the CFA colour of each pixel; mono uses BT.601 luma.
               `linear` applies a 2.2 power (sensor-like linear data), `black` adds a pedestal.
    YUV:       RGB -> YUV with the chosen matrix/range, chroma = box average of each sx*sy block.
    """
    h, w = img.shape[:2]
    if spec.kind == "rgb":
        return Frame("rgb", w, h, rgb=_to_u8(img * 255))
    if spec.kind == "raw":
        bits = spec.bit_depth
        maxv = (1 << bits) - 1
        bl = max(0, min(int(black), maxv - 1))
        cfa = spec.cfa_pattern
        if cfa:
            cmap = cfa_channel_map(h, w, cfa)
            v = np.take_along_axis(img, cmap[..., None].astype(np.intp), 2)[..., 0]
        else:
            v = img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114
        if linear:
            v = v ** 2.2
        raw = np.clip(np.floor(bl + v * (maxv - bl) + 0.5), 0, maxv).astype(np.uint16)
        return Frame("raw", w, h, raw=raw, bits=bits, cfa=cfa)
    kr, kb = YUV_KRB[matrix]
    kg = 1 - kr - kb
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    Y = kr * R + kg * G + kb * B
    U = (B - Y) / (2 * (1 - kb))
    V = (R - Y) / (2 * (1 - kr))
    if yuv_range == "limited":
        Y8, U8, V8 = 16 + 219 * Y, 128 + 224 * U, 128 + 224 * V
    else:
        Y8, U8, V8 = 255 * Y, 128 + 255 * U, 128 + 255 * V
    sx, sy = CHROMA[spec.fmt]
    cw, ch = _ceil_div(w, sx), _ceil_div(h, sy)

    def sub(P):
        P = np.pad(P, ((0, ch * sy - h), (0, cw * sx - w)), mode="edge")
        acc = np.zeros((ch, cw))
        for i in range(sy):              # same summation order as the JS version
            for j in range(sx):
                acc = acc + P[i::sy, j::sx]
        return _to_u8(acc / (sx * sy))

    return Frame("yuv", w, h, y=_to_u8(Y8), u=sub(U8), v=sub(V8), sx=sx, sy=sy)


def generate(name: str, spec: FrameSpec, cell: int = 32, color=(255, 255, 255), seed: int = 1,
             linear: bool = False, black: int = 0, matrix: str = "bt601",
             yuv_range: str = "limited"):
    """Generate a test pattern in the format of `spec`. Returns (frame, bytes, tight_spec)."""
    tight = spec.with_size(spec.width, spec.height)
    img = pattern_rgb(name, spec.width, spec.height, cell=cell, color=color, seed=seed)
    fr = frame_from_rgb(img, tight, linear=linear, black=black, matrix=matrix,
                        yuv_range=yuv_range)
    return fr, encode(fr, tight), tight
