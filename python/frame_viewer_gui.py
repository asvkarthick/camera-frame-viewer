#!/usr/bin/env python3
"""
frame_viewer_gui.py - desktop Camera Frame Viewer (Tkinter + Pillow + numpy).

  python frame_viewer_gui.py [optional_input_file]

Choose the image type, enter width/height, press "Load / Render".
Drag with the left mouse button on the image to select a crop rectangle.
"Test pattern generator..." creates a synthetic frame in the selected image type and size.
"""
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

import framecore as fc

ZOOMS = ["Fit", "25%", "50%", "100%", "200%", "400%"]


class FrameViewer(tk.Tk):
    def __init__(self, path=None):
        super().__init__()
        self.title("Camera Frame Viewer")
        self.geometry("1280x820")
        self.buf = None
        self.path = None
        self.spec = None
        self.original = None     # decoded frame
        self.current = None      # after crop / downscale
        self.rgb = None          # rendered RGB888 (numpy HxWx3)
        self.photo = None
        self.scale = 1.0
        self.drag_start = None
        self.gen = None          # active test-pattern settings (None = frame from a file)
        self.gen_win = None
        self._build_ui()
        if path:
            self.open_file(path)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        side = ttk.Frame(self, padding=6)
        side.pack(side=tk.LEFT, fill=tk.Y)
        main = ttk.Frame(self)
        main.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.v = {k: tk.StringVar(value=d) for k, d in dict(
            fmt="RAW10", width="640", height="480", bits="10", sensor="bayer", cfa="RGGB",
            packing="mipi", rgb_order="RGB", stride="0", offset="0", frame="0",
            bayer_view="gray", black="0", matrix="bt601", range="limited",
            cx="0", cy="0", cw="0", ch="0", down="1", zoom="Fit").items()}
        self.demosaic = tk.BooleanVar(value=True)
        self.awb = tk.BooleanVar(value=False)
        self.gamma = tk.BooleanVar(value=False)

        def row(parent, label, widget):
            f = ttk.Frame(parent)
            f.pack(fill=tk.X, pady=1)
            ttk.Label(f, text=label, width=14).pack(side=tk.LEFT)
            widget(f).pack(side=tk.LEFT, fill=tk.X, expand=True)

        def combo(var, values):
            return lambda p: ttk.Combobox(p, textvariable=var, values=values, state="readonly",
                                          width=14)

        def entry(var):
            return lambda p: ttk.Entry(p, textvariable=var, width=10)

        lf = ttk.LabelFrame(side, text="Input", padding=4)
        lf.pack(fill=tk.X)
        ttk.Button(lf, text="Open file...", command=self.open_dialog).pack(fill=tk.X)
        ttk.Button(lf, text="Test pattern generator...",
                   command=self.open_generator).pack(fill=tk.X, pady=(3, 0))
        self.file_lbl = ttk.Label(lf, text="no file", wraplength=250)
        self.file_lbl.pack(fill=tk.X)

        lf = ttk.LabelFrame(side, text="Image type", padding=4)
        lf.pack(fill=tk.X, pady=4)
        row(lf, "Format", combo(self.v["fmt"], list(fc.FORMATS)))
        row(lf, "Width", entry(self.v["width"]))
        row(lf, "Height", entry(self.v["height"]))
        ttk.Button(lf, text="Guess resolution", command=self.guess).pack(fill=tk.X)
        row(lf, "Bayer bits", combo(self.v["bits"], [str(b) for b in (8, 10, 12, 14, 16)]))
        row(lf, "Sensor (RAW)", combo(self.v["sensor"], ["bayer", "mono"]))
        row(lf, "CFA (RAW)", combo(self.v["cfa"], list(fc.CFA_PATTERNS)))
        row(lf, "RAW10 packing", combo(self.v["packing"], ["mipi", "unpacked"]))
        row(lf, "RGB order", combo(self.v["rgb_order"], ["RGB", "BGR"]))
        row(lf, "Stride (bytes)", entry(self.v["stride"]))
        row(lf, "Header offset", entry(self.v["offset"]))
        row(lf, "Frame index", entry(self.v["frame"]))
        ttk.Button(lf, text="Load / Render", command=self.load).pack(fill=tk.X, pady=(4, 0))

        lf = ttk.LabelFrame(side, text="Rendering", padding=4)
        lf.pack(fill=tk.X, pady=4)
        ttk.Checkbutton(lf, text="Demosaic (bilinear)", variable=self.demosaic,
                        command=self.render).pack(anchor=tk.W)
        row(lf, "No-demosaic view", combo(self.v["bayer_view"], ["gray", "cfa"]))
        row(lf, "Black level", entry(self.v["black"]))
        ttk.Checkbutton(lf, text="Auto white balance", variable=self.awb,
                        command=self.render).pack(anchor=tk.W)
        ttk.Checkbutton(lf, text="Gamma 2.2", variable=self.gamma,
                        command=self.render).pack(anchor=tk.W)
        row(lf, "YUV matrix", combo(self.v["matrix"], list(fc.YUV_MATRICES)))
        row(lf, "YUV range", combo(self.v["range"], ["limited", "full"]))
        ttk.Button(lf, text="Re-render", command=self.render).pack(fill=tk.X)

        lf = ttk.LabelFrame(side, text="Crop / downscale (same format)", padding=4)
        lf.pack(fill=tk.X, pady=4)
        f = ttk.Frame(lf)
        f.pack(fill=tk.X)
        for k in ("cx", "cy", "cw", "ch"):
            ttk.Label(f, text=k[1]).pack(side=tk.LEFT)
            ttk.Entry(f, textvariable=self.v[k], width=6).pack(side=tk.LEFT, padx=(0, 3))
        row(lf, "Downscale 1/N", combo(self.v["down"], ["1", "2", "3", "4", "8"]))
        f = ttk.Frame(lf)
        f.pack(fill=tk.X)
        ttk.Button(f, text="Apply", command=self.apply_proc).pack(side=tk.LEFT, expand=True,
                                                                  fill=tk.X)
        ttk.Button(f, text="Reset", command=self.reset_proc).pack(side=tk.LEFT, expand=True,
                                                                  fill=tk.X)
        ttk.Label(lf, text="Tip: drag on the image to select", foreground="#666").pack()

        lf = ttk.LabelFrame(side, text="Export", padding=4)
        lf.pack(fill=tk.X, pady=4)
        ttk.Button(lf, text="Save rendered PNG", command=self.save_png).pack(fill=tk.X)
        ttk.Button(lf, text="Save rendered RGB888 (.rgb)", command=self.save_rgb).pack(fill=tk.X)
        ttk.Button(lf, text="Save processed frame (input format)",
                   command=self.save_raw).pack(fill=tk.X)

        self.v["bayer_view"].trace_add("write", lambda *_: self.render())
        for k in ("matrix", "range"):
            self.v[k].trace_add("write", lambda *_: self.load() if self.gen else self.render())

        bar = ttk.Frame(main)
        bar.pack(fill=tk.X)
        ttk.Label(bar, text="Zoom").pack(side=tk.LEFT, padx=4)
        z = ttk.Combobox(bar, textvariable=self.v["zoom"], values=ZOOMS, state="readonly", width=6)
        z.pack(side=tk.LEFT)
        self.v["zoom"].trace_add("write", lambda *_: self.show())
        self.info = ttk.Label(bar, text="")
        self.info.pack(side=tk.LEFT, padx=10)

        cf = ttk.Frame(main)
        cf.pack(fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(cf, bg="#202020", highlightthickness=0)
        xs = ttk.Scrollbar(cf, orient=tk.HORIZONTAL, command=self.canvas.xview)
        ys = ttk.Scrollbar(cf, orient=tk.VERTICAL, command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=xs.set, yscrollcommand=ys.set)
        ys.pack(side=tk.RIGHT, fill=tk.Y)
        xs.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<Configure>", lambda e: self.v["zoom"].get() == "Fit" and self.show())

        self.status = ttk.Label(self, text="Open a file to begin", relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    # --------------------------------------------------------------- logic
    def make_spec(self) -> fc.FrameSpec:
        g = lambda k: self.v[k].get()
        return fc.FrameSpec(g("fmt"), int(g("width")), int(g("height")), bits=int(g("bits")),
                            sensor=g("sensor"), cfa=g("cfa"), packing=g("packing"),
                            rgb_order=g("rgb_order"), stride=int(g("stride") or 0),
                            offset=int(g("offset") or 0), frame=int(g("frame") or 0))

    def open_dialog(self):
        p = filedialog.askopenfilename(title="Open raw frame")
        if p:
            self.open_file(p)

    def open_file(self, path):
        with open(path, "rb") as fh:
            self.buf = fh.read()
        self.path = path
        self.gen = None
        self.file_lbl.config(text=f"{os.path.basename(path)}\n{len(self.buf):,} bytes")
        self.load()

    def guess(self):
        if self.buf is None:
            return messagebox.showinfo("Guess", "Open a file first")
        try:
            hits = fc.guess_resolutions(len(self.buf), self.make_spec())
        except ValueError as e:
            return messagebox.showerror("Guess", str(e))
        if not hits:
            return messagebox.showinfo("Guess", "No common resolution matches the file size.")
        w, h, _ = hits[0]
        self.v["width"].set(str(w))
        self.v["height"].set(str(h))
        messagebox.showinfo("Guess", "Matches:\n" + "\n".join(
            f"{a}x{b}  ({n} frame(s))" for a, b, n in hits) + f"\n\nUsing {w}x{h}")
        self.load()

    def load(self):
        if self.buf is None and self.gen is None:
            return
        try:
            self.spec = self.make_spec()
            if self.gen is not None:      # regenerate with the current type / size
                _, self.buf, self.spec = fc.generate(
                    spec=self.spec, matrix=self.v["matrix"].get(),
                    yuv_range=self.v["range"].get(), **self.gen)
                self.path = (f"pattern_{self.gen['name']}_{self.spec.width}x{self.spec.height}"
                             f".{fc.output_extension(self.spec)}")
                self.file_lbl.config(text=f"[generated] {self.path}\n{len(self.buf):,} bytes")
            self.original = fc.decode(self.buf, self.spec)
        except Exception as e:  # noqa: BLE001 - show any decoding problem to the user
            self.status.config(text=f"Error: {e}")
            return messagebox.showerror("Decode error", str(e))
        self.current = self.original
        self.v["cx"].set("0")
        self.v["cy"].set("0")
        self.v["cw"].set(str(self.original.width))
        self.v["ch"].set(str(self.original.height))
        self.render()

    def apply_proc(self):
        if self.original is None:
            return
        try:
            fr, used = fc.crop(self.original, self.spec, *(int(self.v[k].get())
                                                          for k in ("cx", "cy", "cw", "ch")))
            for k, val in zip(("cx", "cy", "cw", "ch"), used):
                self.v[k].set(str(val))
            self.current = fc.downscale(fr, self.spec, int(self.v["down"].get()))
        except Exception as e:  # noqa: BLE001
            return messagebox.showerror("Crop / downscale", str(e))
        self.render()

    def reset_proc(self):
        if self.original is not None:
            self.current = self.original
            self.v["down"].set("1")
            self.render()

    def render(self):
        if self.current is None:
            return
        try:
            self.rgb = fc.render(self.current, demosaic=self.demosaic.get(),
                                 bayer_view=self.v["bayer_view"].get(),
                                 black_level=int(self.v["black"].get() or 0), awb=self.awb.get(),
                                 gamma=self.gamma.get(), matrix=self.v["matrix"].get(),
                                 yuv_range=self.v["range"].get())
        except Exception as e:  # noqa: BLE001
            return messagebox.showerror("Render error", str(e))
        n = fc.frame_count(len(self.buf), self.spec)
        warn = "" if (len(self.buf) - self.spec.offset) % self.spec.frame_size() == 0 \
            else "  |  WARNING: file size is not a multiple of the frame size"
        self.status.config(text=f"{self.spec.fmt}  source {self.original.width}x"
                                f"{self.original.height}  ->  shown {self.current.width}x"
                                f"{self.current.height}  |  frame {self.spec.frame_size():,} "
                                f"bytes, {n} frame(s) in file{warn}")
        self.show()

    def show(self):
        if self.rgb is None:
            return
        h, w = self.rgb.shape[:2]
        z = self.v["zoom"].get()
        if z == "Fit":
            cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
            self.scale = min(cw / w, ch / h)
        else:
            self.scale = int(z.rstrip("%")) / 100
        img = Image.fromarray(self.rgb, "RGB")
        size = (max(1, int(w * self.scale)), max(1, int(h * self.scale)))
        resample = Image.NEAREST if self.scale >= 1 else Image.BILINEAR
        self.photo = ImageTk.PhotoImage(img.resize(size, resample))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=(0, 0, *size))

    # ------------------------------------------------------ test patterns
    def open_generator(self):
        if self.gen_win is not None and self.gen_win.winfo_exists():
            return self.gen_win.lift()
        win = self.gen_win = tk.Toplevel(self)
        win.title("Test pattern generator")
        win.resizable(False, False)
        gv = self.gen_vars = {
            "name": tk.StringVar(value="colorbars"), "cell": tk.StringVar(value="32"),
            "color": tk.StringVar(value="255,128,0"), "seed": tk.StringVar(value="1"),
            "black": tk.StringVar(value="0")}
        self.gen_linear = tk.BooleanVar(value=False)
        frm = ttk.Frame(win, padding=10)
        frm.pack(fill=tk.BOTH)
        ttk.Label(frm, text="Uses the image type, size and format options of the main window.\n"
                            "YUV output uses the YUV matrix / range of the Rendering panel.",
                  foreground="#555").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        rows = [("Pattern", ttk.Combobox(frm, textvariable=gv["name"], values=list(fc.PATTERNS),
                                         state="readonly", width=16)),
                ("Cell size (px)", ttk.Entry(frm, textvariable=gv["cell"], width=10)),
                ("Solid colour R,G,B", ttk.Entry(frm, textvariable=gv["color"], width=12)),
                ("Noise seed", ttk.Entry(frm, textvariable=gv["seed"], width=10)),
                ("RAW pedestal", ttk.Entry(frm, textvariable=gv["black"], width=10))]
        for i, (lbl, wdg) in enumerate(rows, start=1):
            ttk.Label(frm, text=lbl).grid(row=i, column=0, sticky="w", pady=2)
            wdg.grid(row=i, column=1, sticky="we", pady=2)
        ttk.Checkbutton(frm, text="RAW: linear sensor-like data (2.2 power)",
                        variable=self.gen_linear).grid(row=6, column=0, columnspan=2, sticky="w")
        self.gen_desc = ttk.Label(frm, text=fc.PATTERNS["colorbars"], wraplength=320,
                                  foreground="#555")
        self.gen_desc.grid(row=7, column=0, columnspan=2, sticky="w", pady=4)
        gv["name"].trace_add("write", lambda *_: self.gen_desc.config(
            text=fc.PATTERNS[gv["name"].get()]))
        bf = ttk.Frame(frm)
        bf.grid(row=8, column=0, columnspan=2, sticky="we", pady=(6, 0))
        ttk.Button(bf, text="Generate & view", command=self.generate_pattern).pack(
            side=tk.LEFT, expand=True, fill=tk.X)
        ttk.Button(bf, text="Save generated frame...", command=self.save_generated).pack(
            side=tk.LEFT, expand=True, fill=tk.X)

    def generate_pattern(self):
        gv = self.gen_vars
        try:
            self.gen = dict(name=gv["name"].get(), cell=int(gv["cell"].get() or 32),
                            color=tuple(int(c) for c in gv["color"].get().split(",")),
                            seed=int(gv["seed"].get() or 1), linear=self.gen_linear.get(),
                            black=int(gv["black"].get() or 0))
            if len(self.gen["color"]) != 3:
                raise ValueError("Colour must be R,G,B")
        except ValueError as e:
            return messagebox.showerror("Test pattern", f"Invalid setting: {e}", parent=self.gen_win)
        for k in ("stride", "offset", "frame"):
            self.v[k].set("0")
        self.load()

    def save_generated(self):
        if self.gen is None or self.buf is None:
            return messagebox.showinfo("Test pattern", "Generate a pattern first",
                                       parent=self.gen_win)
        p = filedialog.asksaveasfilename(initialfile=self.path, parent=self.gen_win)
        if p:
            with open(p, "wb") as fh:
                fh.write(self.buf)

    # --------------------------------------------------------------- mouse
    def img_xy(self, e):
        x = int(self.canvas.canvasx(e.x) / self.scale)
        y = int(self.canvas.canvasy(e.y) / self.scale)
        return x, y

    def on_motion(self, e):
        if self.rgb is None:
            return
        x, y = self.img_xy(e)
        h, w = self.rgb.shape[:2]
        if 0 <= x < w and 0 <= y < h:
            r, g, b = self.rgb[y, x]
            self.info.config(text=f"x={x} y={y}  src: {fc.pixel_info(self.current, x, y)}  "
                                  f"RGB=({r},{g},{b})")

    def on_press(self, e):
        if self.rgb is not None and self.current is self.original:
            self.drag_start = self.img_xy(e)

    def on_drag(self, e):
        if not self.drag_start:
            return
        x0, y0 = self.drag_start
        x1, y1 = self.img_xy(e)
        s = self.scale
        self.canvas.delete("sel")
        self.canvas.create_rectangle(x0 * s, y0 * s, x1 * s, y1 * s, outline="#ffcc00",
                                     dash=(4, 2), tags="sel")

    def on_release(self, e):
        if not self.drag_start:
            return
        x0, y0 = self.drag_start
        x1, y1 = self.img_xy(e)
        self.drag_start = None
        w, h = self.original.width, self.original.height
        x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
        y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
        if x1 - x0 > 1 and y1 - y0 > 1:
            for k, val in zip(("cx", "cy", "cw", "ch"), (x0, y0, x1 - x0, y1 - y0)):
                self.v[k].set(str(val))
            self.status.config(text="Crop selected - press Apply")

    # -------------------------------------------------------------- export
    def _base(self):
        return os.path.splitext(os.path.basename(self.path or "frame"))[0]

    def save_png(self):
        if self.rgb is None:
            return
        p = filedialog.asksaveasfilename(defaultextension=".png",
                                         initialfile=f"{self._base()}_rgb888.png")
        if p:
            Image.fromarray(self.rgb, "RGB").save(p)

    def save_rgb(self):
        if self.rgb is None:
            return
        h, w = self.rgb.shape[:2]
        p = filedialog.asksaveasfilename(defaultextension=".rgb",
                                         initialfile=f"{self._base()}_{w}x{h}.rgb888")
        if p:
            with open(p, "wb") as fh:
                fh.write(np.ascontiguousarray(self.rgb).tobytes())

    def save_raw(self):
        if self.current is None:
            return
        fr = self.current
        ext = fc.output_extension(self.spec)
        p = filedialog.asksaveasfilename(
            initialfile=f"{self._base()}_{fr.width}x{fr.height}.{ext}")
        if p:
            with open(p, "wb") as fh:
                fh.write(fc.encode(fr, self.spec.with_size(fr.width, fr.height)))
            messagebox.showinfo("Saved", f"{self.spec.fmt} {fr.width}x{fr.height} written to\n{p}")


if __name__ == "__main__":
    FrameViewer(sys.argv[1] if len(sys.argv) > 1 else None).mainloop()
