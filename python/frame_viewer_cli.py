#!/usr/bin/env python3
"""
frame_viewer_cli.py - command-line Camera Frame Viewer.

Examples
--------
  # Render a 640x480 MIPI RAW10 Bayer (RGGB) frame, demosaic, save PNG and show it
  python frame_viewer_cli.py ../samples/sample_640x480_rggb.raw10 -f RAW10 -W 640 -H 480 \
         --sensor bayer --cfa RGGB --awb --gamma -o out.png --show

  # Crop + downscale an NV12 frame and write the result as NV12 again
  python frame_viewer_cli.py in.nv12 -f NV12 -W 1920 -H 1080 --crop 100,100,800,600 \
         --downscale 2 --out-raw small.nv12 -o small.png

  # Guess the resolution from the file size
  python frame_viewer_cli.py in.yuv -f YUV420P --guess

  # Test pattern generator: 1920x1080 colour bars as NV12, plus a preview PNG
  python frame_viewer_cli.py --pattern colorbars -f NV12 -W 1920 -H 1080 \
         --gen-out bars_1920x1080.nv12 -o bars.png

  # Zone plate as linear MIPI RAW10 Bayer GRBG with a 64 pedestal
  python frame_viewer_cli.py --pattern zoneplate -f RAW10 --cfa GRBG -W 1280 -H 720 \
         --linear --pedestal 64 --gen-out zp.raw10 -o zp.png --black-level 64 --gamma

  # List patterns
  python frame_viewer_cli.py --list-patterns
"""
import argparse
import os
import sys

import numpy as np

import framecore as fc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render headerless camera frames (Bayer/RAW/YUV/RGB) to RGB888.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Formats: " + ", ".join(fc.FORMATS))
    p.add_argument("input", nargs="?", help="input frame file (omit when using --pattern)")
    p.add_argument("-f", "--format", type=str.upper, choices=list(fc.FORMATS),
                   help="image type")
    p.add_argument("-W", "--width", type=int, help="frame width in pixels")
    p.add_argument("-H", "--height", type=int, help="frame height in pixels")
    g = p.add_argument_group("format options")
    g.add_argument("--bits", type=int, default=8,
                   help="BAYER_*: bit depth, 8 = 1 byte/px, 9..16 = 16-bit LE words (default 8)")
    g.add_argument("--sensor", choices=["mono", "bayer"], default="bayer",
                   help="RAW8/RAW10: monochrome or Bayer sensor (default bayer)")
    g.add_argument("--cfa", type=str.upper, choices=list(fc.CFA_PATTERNS), default="RGGB",
                   help="RAW8/RAW10 Bayer pattern (default RGGB)")
    g.add_argument("--packing", choices=["mipi", "unpacked"], default="mipi",
                   help="RAW10: MIPI CSI-2 packed or unpacked 16-bit (default mipi)")
    g.add_argument("--rgb-order", choices=["RGB", "BGR"], default="RGB", help="RGB888 byte order")
    g.add_argument("--stride", type=int, default=0,
                   help="line stride in bytes for single-plane formats (0 = tight)")
    g.add_argument("--offset", type=int, default=0, help="header bytes to skip")
    g.add_argument("--frame", type=int, default=0, help="frame index in a multi-frame file")
    r = p.add_argument_group("rendering")
    r.add_argument("--no-demosaic", action="store_true", help="do not demosaic Bayer data")
    r.add_argument("--bayer-view", choices=["gray", "cfa"], default="gray",
                   help="how to show Bayer data when not demosaicing")
    r.add_argument("--black-level", type=int, default=0, help="black level in sensor units")
    r.add_argument("--awb", action="store_true", help="gray-world auto white balance (Bayer)")
    r.add_argument("--gamma", action="store_true", help="apply 1/2.2 gamma (RAW/Bayer)")
    r.add_argument("--matrix", choices=list(fc.YUV_MATRICES), default="bt601", help="YUV matrix")
    r.add_argument("--range", dest="yuv_range", choices=["limited", "full"], default="limited",
                   help="YUV range")
    t = p.add_argument_group("crop / downscale (output keeps the input format)")
    t.add_argument("--crop", help="x,y,w,h crop rectangle (auto-aligned to the format)")
    t.add_argument("--downscale", type=int, default=1, help="integer downscale factor (box filter)")
    tp = p.add_argument_group("test pattern generator (replaces the input file)")
    tp.add_argument("--pattern", choices=list(fc.PATTERNS), help="generate this test pattern "
                    "in the chosen format/size instead of reading a file")
    tp.add_argument("--list-patterns", action="store_true", help="list patterns and exit")
    tp.add_argument("--cell", type=int, default=32, help="checker / grid cell size in px")
    tp.add_argument("--color", default="255,255,255", help="solid pattern colour R,G,B")
    tp.add_argument("--seed", type=int, default=1, help="noise pattern seed")
    tp.add_argument("--linear", action="store_true",
                    help="RAW/Bayer: write linear sensor-like data (2.2 power)")
    tp.add_argument("--pedestal", type=int, default=0,
                    help="RAW/Bayer: black-level pedestal added to the generated data")
    tp.add_argument("--gen-out", help="save the generated frame (in the chosen format)")
    o = p.add_argument_group("output")
    o.add_argument("-o", "--out-png", help="save rendered RGB888 image as PNG")
    o.add_argument("--out-rgb", help="save rendered image as raw RGB888 bytes")
    o.add_argument("--out-raw", help="save cropped/downscaled frame in the INPUT format")
    o.add_argument("--show", action="store_true", help="display the rendered image on screen")
    o.add_argument("--guess", action="store_true",
                   help="list common resolutions that match the file size and exit")
    return p


def main(argv=None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.list_patterns:
        for k, d in fc.PATTERNS.items():
            print(f"  {k:13s} {d}")
        return 0
    if not a.format:
        ap.error("-f/--format is required")
    if a.pattern:
        if not a.width or not a.height:
            ap.error("--pattern needs --width and --height")
        gspec = fc.FrameSpec(a.format, a.width, a.height, bits=a.bits, sensor=a.sensor,
                             cfa=a.cfa, packing=a.packing, rgb_order=a.rgb_order)
        color = tuple(int(c) for c in a.color.split(","))
        _, buf, _ = fc.generate(a.pattern, gspec, cell=a.cell, color=color, seed=a.seed,
                                linear=a.linear, black=a.pedestal, matrix=a.matrix,
                                yuv_range=a.yuv_range)
        a.input = f"pattern_{a.pattern}_{a.width}x{a.height}.{fc.output_extension(gspec)}"
        a.stride = a.offset = a.frame = 0
        print(f"Generated pattern '{a.pattern}' as {gspec.fmt} {a.width}x{a.height} "
              f"({len(buf)} bytes)")
        if a.gen_out:
            with open(a.gen_out, "wb") as fh:
                fh.write(buf)
            print(f"Saved : {a.gen_out}")
            if not (a.out_png or a.out_rgb or a.out_raw or a.show):
                return 0
    else:
        if not a.input:
            ap.error("an input file is required (or use --pattern)")
        with open(a.input, "rb") as fh:
            buf = fh.read()

    if a.guess:
        spec = fc.FrameSpec(a.format, a.width or 640, a.height or 480, bits=a.bits,
                            sensor=a.sensor, cfa=a.cfa, packing=a.packing, offset=a.offset)
        hits = fc.guess_resolutions(len(buf), spec)
        print(f"{a.input}: {len(buf)} bytes")
        if not hits:
            print("No common resolution matches this size exactly.")
        for w, h, n in hits:
            print(f"  {w}x{h}  ({n} frame{'s' if n > 1 else ''})")
        return 0

    if not a.width or not a.height:
        print("error: --width and --height are required (use --guess to find candidates)",
              file=sys.stderr)
        return 2

    spec = fc.FrameSpec(a.format, a.width, a.height, bits=a.bits, sensor=a.sensor, cfa=a.cfa,
                        packing=a.packing, rgb_order=a.rgb_order, stride=a.stride,
                        offset=a.offset, frame=a.frame)
    n_frames = fc.frame_count(len(buf), spec)
    print(f"Input : {a.input} ({len(buf)} bytes), {spec.fmt} {spec.width}x{spec.height}, "
          f"frame size {spec.frame_size()} bytes, {n_frames} frame(s)")
    if (len(buf) - spec.offset) % spec.frame_size():
        print("Warning: file size is not a multiple of the frame size - check width/height/format")

    fr = fc.decode(buf, spec)
    if a.crop:
        x, y, w, h = (int(v) for v in a.crop.split(","))
        fr, used = fc.crop(fr, spec, x, y, w, h)
        print(f"Crop  : x={used[0]} y={used[1]} w={used[2]} h={used[3]} (after alignment)")
    if a.downscale > 1:
        fr = fc.downscale(fr, spec, a.downscale)
        print(f"Scale : 1/{a.downscale} -> {fr.width}x{fr.height}")

    rgb = fc.render(fr, demosaic=not a.no_demosaic, bayer_view=a.bayer_view,
                    black_level=a.black_level, awb=a.awb, gamma=a.gamma,
                    matrix=a.matrix, yuv_range=a.yuv_range)

    if a.out_raw:
        out_spec = spec.with_size(fr.width, fr.height)
        with open(a.out_raw, "wb") as fh:
            fh.write(fc.encode(fr, out_spec))
        print(f"Saved : {a.out_raw} ({spec.fmt} {fr.width}x{fr.height}, "
              f"{out_spec.frame_size()} bytes)")
    if a.out_rgb:
        with open(a.out_rgb, "wb") as fh:
            fh.write(np.ascontiguousarray(rgb).tobytes())
        print(f"Saved : {a.out_rgb} (RGB888 {fr.width}x{fr.height})")
    if a.out_png or a.show:
        from PIL import Image
        img = Image.fromarray(rgb, "RGB")
        if a.out_png:
            img.save(a.out_png)
            print(f"Saved : {a.out_png}")
        if a.show:
            try:
                import matplotlib.pyplot as plt
                plt.figure(os.path.basename(a.input))
                plt.imshow(rgb, interpolation="nearest")
                plt.title(f"{spec.fmt} {fr.width}x{fr.height}")
                plt.axis("off")
                plt.show()
            except ImportError:
                img.show()
    if not (a.out_png or a.out_rgb or a.out_raw or a.show):
        print("Nothing to output: add -o out.png, --out-rgb, --out-raw or --show")
    return 0


if __name__ == "__main__":
    sys.exit(main())
