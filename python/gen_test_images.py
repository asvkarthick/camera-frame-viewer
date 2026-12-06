#!/usr/bin/env python3
"""
gen_test_images.py - writes a synthetic test frame in every supported format.

  python gen_test_images.py [out_dir] [width] [height]     (default ../samples 640 480)
"""
import os
import sys

import numpy as np

import framecore as fc


def scene(w: int, h: int) -> np.ndarray:
    """Float RGB test scene in 0..1: colour bars, gradients, circle and fine lines."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = np.zeros((h, w, 3))
    bars = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0],
                     [1, 0, 1], [1, 0, 0], [0, 0, 1], [0, 0, 0]], float) * 0.85
    top = yy < h * 0.45
    img[top] = bars[np.minimum((xx[top] * 8 // w).astype(int), 7)]
    mid = (yy >= h * 0.45) & (yy < h * 0.65)
    img[mid] = np.stack([xx / w, 1 - xx / w, (xx / w) ** 2], -1)[mid]
    low = yy >= h * 0.65
    g = (xx / w)[..., None] * np.ones(3)
    img[low] = g[low]
    cx, cy, rad = w * 0.75, h * 0.82, h * 0.12
    circ = (xx - cx) ** 2 + (yy - cy) ** 2 < rad ** 2
    img[circ] = [0.95, 0.55, 0.15]
    lines = low & (xx < w * 0.25) & ((xx // 2 + yy // 2) % 2 == 0)
    img[lines] = 1.0
    return img


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "samples")
    w = int(sys.argv[2]) if len(sys.argv) > 2 else 640
    h = int(sys.argv[3]) if len(sys.argv) > 3 else 480
    os.makedirs(out, exist_ok=True)
    img = scene(w, h)
    rgb8 = np.clip(np.floor(img * 255 + 0.5), 0, 255).astype(np.uint8)

    # YUV (BT.601 limited range)
    R, G, B = (rgb8[..., i].astype(float) for i in range(3))
    Y = 16 + (65.481 * R + 128.553 * G + 24.966 * B) / 255
    U = 128 + (-37.797 * R - 74.203 * G + 112.0 * B) / 255
    V = 128 + (112.0 * R - 93.786 * G - 18.214 * B) / 255
    q = lambda a: np.clip(np.floor(a + 0.5), 0, 255).astype(np.uint8)

    def sub(a, sx, sy):
        return a.reshape(h // sy, sy, w // sx, sx).mean((1, 3))

    def write(name, spec, fr):
        path = os.path.join(out, name)
        with open(path, "wb") as fh:
            fh.write(fc.encode(fr, spec))
        print(f"{path:55s} {spec.fmt:10s} {os.path.getsize(path):>9d} bytes")

    for fmt in ("YUV420P", "NV12", "NV21", "YUYV", "UYVY", "YUV422P", "YUV444P", "YUV444"):
        sx, sy = fc.CHROMA[fmt]
        fr = fc.Frame("yuv", w, h, y=q(Y), u=q(sub(U, sx, sy)), v=q(sub(V, sx, sy)), sx=sx, sy=sy)
        write(f"sample_{w}x{h}.{fmt.lower()}", fc.FrameSpec(fmt, w, h), fr)

    write(f"sample_{w}x{h}.rgb888", fc.FrameSpec("RGB888", w, h), fc.Frame("rgb", w, h, rgb=rgb8))

    # Sensor-like linear data: undo gamma, apply "sensor" colour gains so AWB has work to do
    lin = (img ** 2.2) * np.array([0.55, 1.0, 0.7])

    def mosaic(cfa, bits, black=0):
        cmap = fc.cfa_channel_map(h, w, cfa)
        v = np.take_along_axis(lin, cmap[..., None].astype(int), 2)[..., 0]
        maxv = (1 << bits) - 1
        return np.clip(np.floor(black + v * (maxv - black) + 0.5), 0, maxv).astype(np.uint16)

    mono8 = np.clip(np.floor(img.mean(2) * 255 + 0.5), 0, 255).astype(np.uint16)
    mono10 = np.clip(np.floor((img.mean(2) ** 2.2) * 1023 + 0.5), 0, 1023).astype(np.uint16)

    def raw(d, bits, cfa=None):
        return fc.Frame("raw", w, h, raw=d, bits=bits, cfa=cfa)

    write(f"sample_{w}x{h}_rggb8.raw", fc.FrameSpec("BAYER_RGGB", w, h, bits=8),
          raw(mosaic("RGGB", 8), 8, "RGGB"))
    write(f"sample_{w}x{h}_bggr12.raw", fc.FrameSpec("BAYER_BGGR", w, h, bits=12),
          raw(mosaic("BGGR", 12, 256), 12, "BGGR"))
    write(f"sample_{w}x{h}_mono.raw8", fc.FrameSpec("RAW8", w, h, sensor="mono"), raw(mono8, 8))
    write(f"sample_{w}x{h}_grbg.raw8", fc.FrameSpec("RAW8", w, h, cfa="GRBG"),
          raw(mosaic("GRBG", 8), 8, "GRBG"))
    write(f"sample_{w}x{h}_rggb.raw10", fc.FrameSpec("RAW10", w, h, cfa="RGGB"),
          raw(mosaic("RGGB", 10, 64), 10, "RGGB"))
    write(f"sample_{w}x{h}_mono.raw10", fc.FrameSpec("RAW10", w, h, sensor="mono"), raw(mono10, 10))
    write(f"sample_{w}x{h}_bggr_unpacked.raw10",
          fc.FrameSpec("RAW10", w, h, cfa="BGGR", packing="unpacked"),
          raw(mosaic("BGGR", 10, 64), 10, "BGGR"))


if __name__ == "__main__":
    main()
