"""Renders the SAFlow walkthrough video (1080p, 30 fps, ~45 s) with a synthesized score.

    python promo/make_intro.py                      -> promo/saflow-intro.mp4
    python promo/make_intro.py --stills DIR 1 3.4   -> PNG stills at those times

Needs Pillow, numpy and ffmpeg on PATH.
"""
import math
import os
import subprocess
import sys
import tempfile
import wave
from functools import lru_cache
from multiprocessing import Pool, cpu_count

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
S = 2                                   # supersampling factor for sharp shapes
CX, CY = W / 2, H / 2
BAR = int(round((H - W / 2.39) / 2))    # 2.39:1 letterbox bars
QW, QH = W // 4, H // 4                 # quarter-res buffer for soft light
T_IMP = 3.3                             # logo impact
# chapter starts: setup, browser, player (steps 3-5), folder, end card
T1, T2, TP, T6, TE, DUR = 7.8, 13.3, 19.35, 35.8, 40.6, 45.4
T4, T5 = TP + 5.0, TP + 10.5            # step 4 (zoom to button), step 5 (pan to panel)
N = int(DUR * FPS)
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = r"C:\Windows\Fonts"
FONT_FILES = {
    "bold": ["segoeuib.ttf", "arialbd.ttf"],
    "semi": ["seguisb.ttf", "segoeuib.ttf"],
    "reg": ["segoeui.ttf", "arial.ttf"],
    "light": ["segoeuil.ttf", "segoeui.ttf"],
    "mono": ["consola.ttf", "cour.ttf"],
}
STOPS = [(0.0, (124, 58, 237)), (0.55, (219, 39, 119)), (1.0, (249, 115, 22))]
PINK = (236, 72, 153)
GREEN = (74, 222, 128)


# ---------------------------------------------------------------- helpers
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def fade(t, a, b):
    x = clamp((t - a) / (b - a))
    return x * x * (3 - 2 * x)


def ease_out(x):
    return 1 - (1 - x) ** 3


def ease_in(x):
    return x ** 3


def ease_io(x):
    return x * x * (3 - 2 * x)


def ease_back(x):
    c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2


def lerp(a, b, k):
    return a + (b - a) * k


def grad(u):
    u = clamp(u)
    for (u0, c0), (u1, c1) in zip(STOPS, STOPS[1:]):
        if u <= u1:
            k = (u - u0) / (u1 - u0)
            return tuple(c0[i] + (c1[i] - c0[i]) * k for i in range(3))
    return STOPS[-1][1]


def col(c, a=1.0):
    return tuple(int(clamp(v * a, 0, 255)) for v in c)


def rgba(c, a=1.0):
    return (int(c[0]), int(c[1]), int(c[2]), int(clamp(a) * 255))


def q(size):
    return round(size * 2) / 2


def grad_img(w, h, u0=0.0, u1=1.0):
    u = np.linspace(u0, u1, w)
    xs = [s[0] for s in STOPS]
    row = np.stack([np.interp(u, xs, [s[1][i] for s in STOPS]) for i in range(3)], -1)
    return Image.fromarray(np.repeat(row[None], h, 0).astype(np.uint8), "RGB")


@lru_cache(maxsize=None)
def font(key, size):
    for name in FONT_FILES[key]:
        try:
            return ImageFont.truetype(os.path.join(FONT_DIR, name), int(size))
        except OSError:
            pass
    return ImageFont.load_default()


PAD = 8 * S


@lru_cache(maxsize=None)
def text_sprite(text, fkey, size, tracking=0.0, color=(255, 255, 255), gu=None):
    f = font(fkey, round(size * S))
    asc, desc = f.getmetrics()
    if tracking:
        xs, x = [], 0.0
        for ch in text:
            xs.append(x)
            x += f.getlength(ch) + tracking * S
        width = x - tracking * S
    else:
        width = f.getlength(text)
    w, h = int(width) + 2 * PAD, asc + desc + 2 * PAD
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    if tracking:
        for ch, xx in zip(text, xs):
            d.text((PAD + xx, PAD + asc), ch, font=f, fill=255, anchor="ls")
    else:
        d.text((PAD, PAD + asc), text, font=f, fill=255, anchor="ls")
    rgb = grad_img(w, h, *gu) if gu else Image.new("RGB", (w, h), color)
    return rgb, m


def text_w(text, fkey, size, tracking=0.0):
    """Width in output pixels."""
    return (text_sprite(text, fkey, q(size), tracking)[0].width - 2 * PAD) / S


@lru_cache(maxsize=None)
def title_letters(size):
    """Per-letter sprites for 'SAFlow': 'SA' white, 'Flow' in the brand gradient."""
    f = font("bold", size * S)
    word = "SAFlow"
    asc, desc = f.getmetrics()
    pad = 10 * S
    total, xf = f.getlength(word), f.getlength("SA")
    out = []
    for i, ch in enumerate(word):
        x0, adv = f.getlength(word[:i]), f.getlength(ch)
        w, h = int(adv) + 2 * pad, asc + desc + 2 * pad
        m = Image.new("L", (w, h), 0)
        ImageDraw.Draw(m).text((pad, pad + asc), ch, font=f, fill=255, anchor="ls")
        if i < 2:
            rgb = Image.new("RGB", (w, h), (255, 255, 255))
        else:
            span = total - xf
            rgb = grad_img(w, h, (x0 - pad - xf) / span, (x0 + adv + pad - xf) / span)
        out.append((rgb, m, (x0 + adv / 2 - total / 2) / S))
    return out


def paste_sprite(img, sprite, x, y, op=1.0, anchor="c"):
    """x, y in supersampled pixels."""
    if op <= 0.004:
        return
    rgb, m = sprite[0], sprite[1]
    if op < 0.996:
        m = m.point(lambda v: int(v * op))
    if anchor == "c":
        px = x - rgb.width / 2
    elif anchor == "l":
        px = x - PAD
    else:
        px = x - rgb.width + PAD
    img.paste(rgb, (int(round(px)), int(round(y - rgb.height / 2))), m)


def put(canvas, sprite, cx, cy, op=1.0, anchor="c"):
    paste_sprite(canvas, sprite, cx * S, cy * S, op, anchor)


def stamp(d, pts, r, fill):
    for x, y in pts:
        d.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def path_pts(a, b, p, step):
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) * p / step) + 1)
    return [(a[0] + (b[0] - a[0]) * p * i / (n - 1), a[1] + (b[1] - a[1]) * p * i / (n - 1))
            for i in range(n)]


def along(keys, tau):
    """Eased position along (time, x, y) keyframes."""
    if tau <= keys[0][0]:
        return keys[0][1], keys[0][2]
    for (t0, x0, y0), (t1, x1, y1) in zip(keys, keys[1:]):
        if tau <= t1:
            k = ease_io((tau - t0) / (t1 - t0)) if t1 > t0 else 1
            return lerp(x0, x1, k), lerp(y0, y1, k)
    return keys[-1][1], keys[-1][2]


class G:
    """Drawing surface with a pan/zoom view: local (x, y) -> supersampled pixels."""

    def __init__(self, img, ox=0.0, oy=0.0, z=1.0):
        self.img, self.ox, self.oy, self.z = img, ox, oy, z
        self.d = ImageDraw.Draw(img, "RGBA")

    def X(self, x):
        return (x - self.ox) * self.z * S

    def Y(self, y):
        return (y - self.oy) * self.z * S

    def L(self, v):
        return v * self.z * S

    def wd(self, v):
        return max(1, int(round(self.L(v))))

    def rect(self, x0, y0, x1, y1, r=0, fill=None, outline=None, width=1):
        b = (self.X(x0), self.Y(y0), self.X(x1), self.Y(y1))
        if b[2] - b[0] < 1 or b[3] - b[1] < 1:
            return
        rad = min(self.L(r), (b[2] - b[0]) / 2, (b[3] - b[1]) / 2)
        self.d.rounded_rectangle(b, rad, fill=fill, outline=outline, width=self.wd(width))

    def circle(self, x, y, r, fill=None, outline=None, width=1):
        cx, cy, rr = self.X(x), self.Y(y), self.L(r)
        self.d.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), fill=fill, outline=outline, width=self.wd(width))

    def arc(self, x, y, r, a0, a1, fill, width):
        cx, cy, rr = self.X(x), self.Y(y), self.L(r)
        self.d.arc((cx - rr, cy - rr, cx + rr, cy + rr), a0, a1, fill=fill, width=self.wd(width))

    def stroke(self, pts, fill, width):
        p = [(self.X(x), self.Y(y)) for x, y in pts]
        w = self.wd(width)
        self.d.line(p, fill=fill, width=w, joint="curve")
        if w >= 3 and (len(fill) < 4 or fill[3] == 255):
            for x, y in (p[0], p[-1]):
                self.d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=fill)

    def poly(self, pts, fill):
        self.d.polygon([(self.X(x), self.Y(y)) for x, y in pts], fill=fill)

    def text(self, s, x, y, size, fkey="reg", color=(255, 255, 255), op=1.0, anchor="l", tracking=0.0, gu=None):
        paste_sprite(self.img, text_sprite(s, fkey, q(size * self.z), tracking, color, gu),
                     self.X(x), self.Y(y), op, anchor)

    def image(self, sprite, x, y, op=1.0):
        paste_sprite(self.img, sprite, self.X(x), self.Y(y), op)


CUR = [(0, 0), (0, 17), (4.6, 12.9), (7.6, 19.6), (10.2, 18.4), (7.3, 11.9), (13, 11.9)]


def draw_cursor(img, x, y, clicks, tau, op=1.0):
    """x, y in supersampled pixels."""
    if op <= 0.01:
        return
    d = ImageDraw.Draw(img, "RGBA")
    for c in clicks:
        p = (tau - c) / 0.5
        if 0 <= p < 1:
            r = (8 + 34 * ease_out(p)) * S
            d.ellipse((x - r, y - r, x + r, y + r), outline=(255, 255, 255, int(235 * (1 - p))), width=3 * S)
            d.ellipse((x - r * .6, y - r * .6, x + r * .6, y + r * .6),
                      outline=rgba(PINK, 0.8 * (1 - p)), width=2 * S)
    press = any(0 <= tau - c < 0.13 for c in clicks)
    k = 1.8 * S * (0.86 if press else 1.0)
    pts = [(x + px * k, y + py * k) for px, py in CUR]
    sh = [(px + 2 * S, py + 3 * S) for px, py in pts]
    d.polygon(sh, fill=(0, 0, 0, int(90 * op)))
    d.polygon(pts, fill=(255, 255, 255, int(255 * op)))
    d.line(pts + [pts[0]], fill=(18, 18, 24, int(255 * op)), width=int(1.5 * S), joint="curve")


# ---------------------------------------------------------------- icon
ICON_R = 1200


@lru_cache(maxsize=1)
def icon_base():
    k = ICON_R / 1024
    yy, xx = np.mgrid[0:ICON_R, 0:ICON_R].astype(np.float32)
    u = np.clip(((xx + yy) / 2 - 40 * k) / (944 * k), 0, 1)
    xs = [s[0] for s in STOPS]
    rgb = np.stack([np.interp(u, xs, [s[1][i] for s in STOPS]) for i in range(3)], -1)
    sheen = 0.25 * np.clip(1 - (yy - 40 * k) / (472 * k), 0, 1)[..., None]
    rgb = rgb + (255 - rgb) * sheen
    m = Image.new("L", (ICON_R, ICON_R), 0)
    ImageDraw.Draw(m).rounded_rectangle((40 * k, 40 * k, 984 * k, 984 * k), 220 * k, fill=255)
    return Image.fromarray(rgb.astype(np.uint8), "RGB"), m


def icon_draw(ap, wp):
    k = ICON_R / 1024
    base, mask = icon_base()
    strokes = Image.new("L", (ICON_R, ICON_R), 0)
    d = ImageDraw.Draw(strokes)
    sc = lambda p: (p[0] * k, p[1] * k)
    if ap > 0:
        stamp(d, path_pts(sc((512, 200)), sc((512, 590)), clamp(ap / 0.6), 4), 52 * k, 255)
    if ap > 0.6:
        hp = (ap - 0.6) / 0.4
        stamp(d, path_pts(sc((512, 596)), sc((336, 420)), hp, 4), 52 * k, 255)
        stamp(d, path_pts(sc((512, 596)), sc((688, 420)), hp, 4), 52 * k, 255)
    if wp > 0:
        n = int(140 * wp) + 2
        pts = []
        for i in range(n):
            x = 232 + 560 * wp * i / (n - 1)
            pts.append(sc((x, 800 - 39 * math.sin(math.pi * (x - 232) / 140))))
        stamp(d, pts, 38 * k, 255)
    out = base.copy()
    sh = strokes.filter(ImageFilter.GaussianBlur(22 * k)).point(lambda v: int(v * 0.35))
    out.paste(Image.new("RGB", out.size, (59, 7, 100)), (0, int(18 * k)), sh)
    out.paste(Image.new("RGB", out.size, (255, 255, 255)), (0, 0), strokes)
    return out, mask


@lru_cache(maxsize=1)
def icon_full():
    return icon_draw(1, 1)


@lru_cache(maxsize=64)
def icon_full_sized(px):
    rgb, m = icon_full()
    return rgb.resize((px, px), Image.LANCZOS), m.resize((px, px), Image.LANCZOS)


def icon_sprite(size, ap=1.0, wp=1.0):
    px = max(8, int(size * S))
    if ap >= 1 and wp >= 1:
        return icon_full_sized(px)
    rgb, m = icon_draw(ap, wp)
    return rgb.resize((px, px), Image.LANCZOS), m.resize((px, px), Image.LANCZOS)


# ---------------------------------------------------------------- per-process statics
_ST = {}


def statics():
    if _ST:
        return _ST
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - CX) / CX, (yy - CY) / CY)
    bg = np.empty((H, W, 3), np.float32)
    for i, (c0, c1) in enumerate(zip((20, 11, 36), (4, 3, 9))):
        bg[..., i] = c0 + (c1 - c0) * np.clip(r / 1.1, 0, 1) ** 0.8
    _ST["bg"] = bg
    _ST["vig"] = (1 - 0.55 * np.clip(r - 0.35, 0, 1) ** 1.6)[..., None].astype(np.float32)
    _ST["diag"] = xx + 0.35 * (yy - CY)
    qy, qx = np.mgrid[0:QH, 0:QW].astype(np.float32)
    _ST["qx"], _ST["qy"] = qx * 4 + 2, qy * 4 + 2
    rng = np.random.default_rng(7)
    _ST["grain"] = np.clip(rng.normal(0, 4.5, (6, H, W, 1)), -127, 127).astype(np.int8)
    prng = np.random.default_rng(21)
    _ST["parts"] = [dict(x=prng.uniform(0, W), y=prng.uniform(0, H), v=prng.uniform(6, 26),
                         r=prng.uniform(0.6, 2.6), b=prng.uniform(0.25, 1.0),
                         u=prng.uniform(0, 1), ph=prng.uniform(0, 6.28), dx=prng.uniform(-8, 8))
                    for _ in range(70)]
    return _ST


def blob(soft, st, cx, cy, sx, sy, color, amp):
    if amp <= 0.002:
        return
    g = np.exp(-((st["qx"] - cx) / sx) ** 2 - ((st["qy"] - cy) / sy) ** 2) * amp
    soft += g[..., None] * np.asarray(color, np.float32)


def upscale(arr):
    return np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(arr[..., c]), "F")
                                .resize((W, H), Image.BILINEAR)) for c in range(3)], -1)


# ---------------------------------------------------------------- opening + end card
def scene_open(t, canvas, d, soft, st):
    a = fade(t, 0.4, 1.1) * (1 - fade(t, 1.8, 2.4))
    if a > 0:
        tr = round((12 + 5 * t) * 4) / 4
        put(canvas, text_sprite("SA BROTHERS  PRESENTS", "light", 26, tr, (215, 210, 230)), CX, CY, a)
    if 1.9 <= t < T_IMP:
        p = ease_out(clamp((t - 1.9) / 0.9))
        c = ease_in(clamp((t - 2.7) / 0.6))
        n = max(3, int(260 * p))
        pts = []
        for i in range(n):
            u = p * i / (n - 1)
            env = math.sin(math.pi * u) ** 1.2
            y = CY + env * (30 + 55 * c) * (math.sin(2 * math.pi * (u * 5 - t * 1.3))
                                             + 0.35 * math.sin(2 * math.pi * (u * 11 + t * 2.1)))
            pts.append(((CX + (u - 0.5) * 1400 * (1 - c)) * S, y * S, u))
        wd = int((5 + 4 * c) * S)
        for i in range(0, n - 1, 4):
            seg = pts[i:i + 5]
            d.line([(x, y) for x, y, _ in seg], fill=col(grad(seg[0][2])), width=wd, joint="curve")
        hx, hy, _ = pts[-1]
        if c < 1:
            stamp(d, [(hx, hy)], 6 * S, (255, 255, 255))
            blob(soft, st, hx / S, hy / S, 70, 70, grad(p), 0.9 * (1 - c))
        blob(soft, st, CX, CY, 700 * (1 - c) + 120, 90, grad(0.5), 0.25 + 0.9 * c)


def scene_logo(t, canvas, d, soft, st):
    if not (T_IMP <= t < T1 + 0.1):
        return
    o = fade(t, T1 - 0.55, T1 - 0.05)
    out = 1 - o
    dt = t - T_IMP
    sc = 0.55 + 0.45 * ease_back(clamp(dt / 0.7))
    mv = ease_io(clamp((t - 4.7) / 0.9))
    grow = 1 + 0.5 * ease_in(o)                      # push in as it leaves
    size = 340 * sc * (1 - 0.38 * mv) * grow
    icy = CY - 150 * mv - 60 * ease_in(o)
    op = clamp(dt / 0.12) * out
    blob(soft, st, CX, icy, size * 1.25, size * 1.25, grad(0.35), 0.42 * op)
    k = math.exp(-dt * 1.5) * out
    blob(soft, st, CX, icy, 1000, 9, (190, 160, 255), 1.5 * k)
    blob(soft, st, CX, icy, 330, 5, (255, 255, 255), 1.2 * k)
    blob(soft, st, CX, icy, 320, 320, (255, 240, 250), 0.9 * math.exp(-dt * 6))
    rp = dt / 1.0
    if rp < 1:
        r = (170 + 560 * ease_out(rp)) * S
        d.ellipse((CX * S - r, icy * S - r, CX * S + r, icy * S + r),
                  outline=col(grad(0.5), (1 - rp) ** 2), width=3 * S)
    ap = ease_out(clamp((t - 3.45) / 0.6))
    wp = ease_io(clamp((t - 3.9) / 0.6))
    put(canvas, icon_sprite(size, ap, wp), CX, icy, op)
    for i, (rgb, m, off) in enumerate(title_letters(150)):
        e = ease_out(clamp((t - (5.2 + i * 0.08)) / 0.55))
        put(canvas, (rgb, m), CX + off, 612 + 34 * (1 - e) + 30 * ease_in(o), e * out)
    tp = fade(t, 6.0, 6.8)
    if tp > 0:
        hw = 150 * ease_out(tp)
        line = grad_img(max(2, int(2 * hw * S)), 3 * S)
        put(canvas, (line, Image.new("L", line.size, 255)), CX, 706 + 30 * ease_in(o), tp * out)
        put(canvas, text_sprite("YOUTUBE TO MP3 & MP4   ·   ONE CLICK", "light", 27,
                                round((16 - 6 * tp) * 4) / 4, (214, 210, 226)), CX, 752 + 30 * ease_in(o), tp * out)


def scene_end(t, canvas, d, soft, st):
    if t < TE:
        return
    ep = fade(t, TE + 0.1, TE + 0.9)
    blob(soft, st, CX, CY - 135, 260, 260, grad(0.35), 0.38 * ep)
    blob(soft, st, CX, CY - 135, 760, 7, (190, 160, 255), 0.5 * ep)
    put(canvas, icon_sprite(150 * (0.9 + 0.1 * ease_out(ep))), CX, CY - 135, ep)
    for rgb, m, off in title_letters(84):
        put(canvas, (rgb, m), CX + off, CY + 5, ep)
    put(canvas, text_sprite("Developed by SA Brothers", "light", 32, 1.0, (232, 230, 240)),
        CX, CY + 96, fade(t, TE + 0.5, TE + 1.2))
    put(canvas, text_sprite("CHROME  ·  EDGE  ·  BRAVE  ·  OPERA  ·  VIVALDI  ·  FIREFOX", "reg", 17,
                            5.0, (140, 138, 152)), CX, CY + 162, fade(t, TE + 0.9, TE + 1.6))


# ---------------------------------------------------------------- captions (left column)
STEPS = [
    (T1, T2, ["Run setup once"],
     ["Double-click SETUP.bat. It installs", "Python, yt-dlp and ffmpeg if missing", "and connects your browsers."]),
    (T2, TP, ["Add it to your", "browser"],
     ["On the extensions page, turn on", "Developer mode, click Load unpacked,", "choose the extension folder,",
      "then restart the browser."]),
    (TP, T4, ["Open any", "YouTube video"],
     ["A new download button appears", "in the player controls,", "right next to CC."]),
    (T4, T5, ["Click it and pick", "a format"],
     ["MP3 at 320, 192 or 128 kbps,", "or MP4 video at 1080p,", "720p or 480p."]),
    (T5, T6, ["Watch it", "download"],
     ["A ring fills around the button", "and a panel in the player", "shows the progress."]),
    (T6, TE, ["Find it in", "Downloads"],
     ["Songs are saved to", "Downloads\\SAFlow\\Songs, and videos", "to Downloads\\SAFlow\\Videos."]),
]
CAPX = 132


def captions(t, canvas):
    if not (T1 <= t < TE + 0.1):
        return
    allop = fade(t, T1 + 0.15, T1 + 0.7) * (1 - fade(t, TE - 0.5, TE - 0.05))
    cur = 0
    for k, (t0, t1, title, body) in enumerate(STEPS):
        if t >= t0:
            cur = k
        lines = [("STEP %02d / %02d" % (k + 1, len(STEPS)), "semi", 20, 5.0, None, (0.0, 1.0), 0)]
        y = 62
        for s in title:
            lines.append((s, "bold", 54, 0.0, (255, 255, 255), None, y))
            y += 68
        y += 26
        for s in body:
            lines.append((s, "reg", 25, 0.0, (178, 174, 194), None, y))
            y += 39
        top = 540 - (y - 20) / 2 - 20
        for j, (s, fk, size, tr, color, gu, yy) in enumerate(lines):
            a_in = ease_out(clamp((t - (t0 + 0.15 + 0.07 * j)) / 0.55))
            a_out = fade(t, t1 - 0.45 + 0.03 * j, t1 - 0.05)
            op = a_in * (1 - a_out)
            if op <= 0.004:
                continue
            put(canvas, text_sprite(s, fk, size, tr, color or (255, 255, 255), gu),
                CAPX, top + yy + 28 * (1 - a_in) - 22 * a_out, op, "l")
    d = ImageDraw.Draw(canvas)
    for k in range(len(STEPS)):
        x0 = CAPX + k * 56
        on = fade(t, STEPS[k][0] + 0.1, STEPS[k][0] + 0.6)
        c = tuple(lerp(a, b, on) for a, b in zip((62, 58, 80), grad(k / (len(STEPS) - 1))))
        wdt = 34 + 10 * (1 if k == cur else 0)
        d.rounded_rectangle((x0 * S, 842 * S, (x0 + wdt) * S, 847 * S), 3 * S, fill=col(c, allop))


# ---------------------------------------------------------------- mock UI pieces
WX0, WY0, WX1, WY1 = 740, 225, 1750, 855      # window frame for file/browser mocks
PANEL, PANEL_HI, EDGE = (24, 22, 34), (34, 31, 48), (66, 60, 90)
TXT, DIM = (228, 225, 238), (136, 132, 152)


def window(g, title, x0=WX0, y0=WY0, x1=WX1, y1=WY1, a=1.0):
    g.rect(x0, y0, x1, y1, 16, fill=rgba(PANEL, a), outline=rgba(EDGE, a), width=2)
    g.rect(x0 + 2, y0 + 2, x1 - 2, y0 + 46, 14, fill=rgba(PANEL_HI, a))
    g.rect(x0 + 2, y0 + 30, x1 - 2, y0 + 46, 0, fill=rgba(PANEL_HI, a))
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        g.circle(x0 + 26 + i * 22, y0 + 23, 6.5, fill=rgba(c, a))
    g.text(title, (x0 + x1) / 2, y0 + 23, 15, "semi", (190, 186, 206), a, "c")


def folder_icon(g, x, y, s, a=1.0):
    g.rect(x, y + 0.06 * s, x + 0.46 * s, y + 0.4 * s, 0.08 * s, fill=rgba((222, 160, 50), a))
    g.rect(x, y + 0.2 * s, x + s, y + 0.86 * s, 0.1 * s, fill=rgba((247, 190, 70), a))


def file_icon(g, x, y, s, c=(196, 194, 212), a=1.0):
    g.rect(x + 0.14 * s, y, x + 0.84 * s, y + 0.94 * s, 0.1 * s, fill=rgba(c, a))
    for i in range(3):
        g.rect(x + 0.27 * s, y + (0.3 + 0.18 * i) * s, x + (0.7 - 0.1 * (i == 2)) * s, y + (0.36 + 0.18 * i) * s,
               0, fill=rgba((120, 116, 140), a))


def song_icon(g, x, y, s, a=1.0, bright=True):
    if bright:
        im = grad_img(int(g.L(s)), int(g.L(s)), 0.1, 0.9)
        m = Image.new("L", im.size, 0)
        ImageDraw.Draw(m).rounded_rectangle((0, 0, im.width - 1, im.height - 1), int(g.L(s * 0.22)), fill=int(255 * a))
        g.img.paste(im, (int(g.X(x)), int(g.Y(y))), m)
    else:
        g.rect(x, y, x + s, y + s, s * 0.22, fill=rgba((70, 66, 92), a))
    for i, hgt in enumerate((0.22, 0.42, 0.3, 0.5, 0.26)):
        bx = x + s * (0.2 + 0.15 * i)
        g.rect(bx - s * 0.04, y + s * (0.5 - hgt / 2), bx + s * 0.04, y + s * (0.5 + hgt / 2), s * 0.04,
               fill=rgba((255, 255, 255), a))


def check(g, x, y, s, color, p=1.0, width=3):
    a, b, c = (x, y + 0.52 * s), (x + 0.36 * s, y + 0.86 * s), (x + s, y + 0.14 * s)
    if p <= 0:
        return
    if p < 0.4:
        k = p / 0.4
        g.stroke([a, (lerp(a[0], b[0], k), lerp(a[1], b[1], k))], color, width)
    else:
        k = (p - 0.4) / 0.6
        g.stroke([a, b, (lerp(b[0], c[0], k), lerp(b[1], c[1], k))], color, width)


def toggle(g, x, y, on, a=1.0):
    c = tuple(lerp(p, r, on) for p, r in zip((72, 68, 94), grad(0.5)))
    g.rect(x, y, x + 46, y + 24, 12, fill=rgba(c, a))
    g.circle(x + 12 + 22 * on, y + 12, 9, fill=rgba((255, 255, 255), a))


def saflow_glyph(g, cx, cy, u, color):
    """The in-player button glyph (24-unit viewBox), centred on (cx, cy)."""
    P = lambda x, y: (cx + (x - 12) * u, cy + (y - 12) * u)
    g.stroke([P(12, 5), P(12, 13)], color, 2 * u)
    g.stroke([P(8.5, 9.5), P(12, 13), P(15.5, 9.5)], color, 2 * u)
    g.stroke([P(6.5 + 11 * i / 40, 17.5 - 0.62 * math.sin(math.pi * (11 * i / 40) / 2.75)) for i in range(41)],
             color, 2 * u)


# ---------------------------------------------------------------- step 1: setup
SETUP_ROWS = [("folder", "extension", "File folder"), ("folder", "host", "File folder"),
              ("file", "LICENSE", "File"), ("file", "README.md", "Markdown file"),
              ("bat", "SETUP.bat", "Windows Batch File")]
SETUP_LINES = ["Python", "yt-dlp", "ffmpeg", "Helper connected to your browsers"]
S1_CLICKS = (1.6, 1.85)


def mock_setup(t):
    tau = t - T1
    mc = Image.new("RGB", (W * S, H * S))
    g = G(mc)
    window(g, "SAFlow Extension")
    g.text("Name", 790, 296, 14, "reg", DIM)
    g.text("Type", 1440, 296, 14, "reg", DIM)
    g.rect(WX0 + 24, 314, WX1 - 24, 315, 0, fill=rgba(EDGE))
    for i, (kind, name, typ) in enumerate(SETUP_ROWS):
        y = 326 + 62 * i
        if kind == "bat" and tau >= 1.5:
            g.rect(WX0 + 16, y + 4, WX1 - 16, y + 58, 10, fill=rgba(grad(0.3), 0.30), outline=rgba(grad(0.4), 0.9), width=2)
        if kind == "folder":
            folder_icon(g, 786, y + 13, 36)
        else:
            file_icon(g, 786, y + 13, 36, (240, 150, 190) if kind == "bat" else (196, 194, 212))
        g.text(name, 846, y + 31, 20, "semi" if kind == "bat" else "reg", TXT)
        g.text(typ, 1440, y + 31, 16, "reg", DIM)
    ta = fade(tau, 2.1, 2.5)
    if ta > 0:
        oy = 24 * (1 - ease_out(ta))
        x0, y0, x1, y1 = 900, 452 + oy, 1728, 838 + oy
        g.rect(x0 + 8, y0 + 12, x1 + 8, y1 + 12, 14, fill=(0, 0, 0, int(110 * ta)))
        g.rect(x0, y0, x1, y1, 12, fill=rgba((9, 9, 14), ta), outline=rgba((88, 80, 120), ta), width=2)
        g.rect(x0 + 2, y0 + 2, x1 - 2, y0 + 38, 10, fill=rgba((26, 25, 36), ta))
        g.text("SETUP.bat", x0 + 20, y0 + 20, 14, "reg", (170, 166, 186), ta)
        head = "=== SAFlow Extension setup ==="
        n = int(len(head) * clamp((tau - 2.45) / 0.5))
        if n:
            g.text(head[:n], x0 + 30, y0 + 78, 19, "mono", (226, 226, 236), ta)
        for i, s in enumerate(SETUP_LINES):
            ts = 3.05 + 0.48 * i
            if tau < ts:
                continue
            ly = y0 + 132 + 46 * i
            if tau < ts + 0.3:
                a0 = (tau * 720) % 360
                g.arc(x0 + 42, ly, 9, a0, a0 + 250, rgba(PINK), 2.5)
            else:
                check(g, x0 + 32, ly - 10, 20, rgba(GREEN), clamp((tau - ts - 0.3) / 0.2))
            g.text(s, x0 + 70, ly, 19, "mono", (226, 226, 236), ta)
        if tau >= 5.0:
            g.text("Setup complete.", x0 + 30, y0 + 132 + 46 * 4 + 6, 19, "mono", GREEN, ta * fade(tau, 5.0, 5.2))
    x, y = along([(0.5, 1560, 790), (1.4, 1010, 608), (2.6, 1010, 608), (3.2, 820, 500)], tau)
    draw_cursor(mc, x * S, y * S, S1_CLICKS, tau, fade(tau, 0.4, 0.7))
    return mc.reduce(S)


# ---------------------------------------------------------------- step 2: browser
S2_CLICKS = (1.4, 2.8, 4.0)


def mock_browser(t):
    tau = t - T2
    mc = Image.new("RGB", (W * S, H * S))
    g = G(mc)
    window(g, "Extensions")
    g.rect(770, 281, 1720, 311, 15, fill=rgba((15, 14, 22)))
    g.text("chrome://extensions", 796, 296, 15, "reg", (176, 172, 192))
    g.text("Extensions", 782, 358, 28, "bold", TXT)
    on = ease_io(clamp((tau - 1.4) / 0.3))
    g.text("Developer mode", 1648, 358, 17, "reg", TXT, 1, "r")
    toggle(g, 1664, 346, on)
    ta = fade(tau, 1.5, 2.0)
    if ta > 0:
        oy = -12 * (1 - ta)
        for label, x0, x1 in (("Load unpacked", 782, 942), ("Pack extension", 956, 1122), ("Update", 1136, 1228)):
            hot = label == "Load unpacked" and 2.6 <= tau < 4.1
            g.rect(x0, 398 + oy, x1, 436 + oy, 19, fill=rgba((255, 255, 255), 0.13 * ta if hot else 0),
                   outline=rgba(grad(0.5) if hot else (96, 90, 128), ta), width=1.6)
            g.text(label, (x0 + x1) / 2, 417 + oy, 15, "semi", TXT, ta, "c")
    g.rect(WX0 + 24, 456, WX1 - 24, 457, 0, fill=rgba(EDGE))
    ca = clamp((tau - 4.3) / 0.25)
    if ca > 0:
        sc = 0.9 + 0.1 * ease_back(clamp((tau - 4.3) / 0.5))
        cx, cy = 1042, 574
        X = lambda v: cx + (v - cx) * sc
        Y = lambda v: cy + (v - cy) * sc
        pulse = 0.55 + 0.45 * math.sin((tau - 4.3) * 5)
        g.rect(X(782), Y(480), X(1302), Y(668), 14 * sc, fill=rgba((33, 30, 48), ca),
               outline=rgba(grad(0.5), ca * (0.6 + 0.4 * pulse)), width=2)
        g.image(icon_sprite(64 * sc), X(838), Y(536), ca)
        g.text("SAFlow Extension", X(888), Y(520), 21 * sc, "semi", TXT, ca)
        g.text("Download YouTube videos as MP3 or MP4", X(888), Y(550), 14.5 * sc, "reg", (164, 160, 182), ca)
        g.text("from a button in the player.", X(888), Y(572), 14.5 * sc, "reg", (164, 160, 182), ca)
        g.text("Details", X(806), Y(634), 14.5 * sc, "semi", (178, 160, 255), ca)
        g.text("Remove", X(880), Y(634), 14.5 * sc, "semi", (178, 160, 255), ca)
        toggle(g, X(1236), Y(622), 1.0, ca)
    else:
        g.text("No extensions loaded yet", 782, 500, 17, "reg", DIM, 1 - fade(tau, 2.9, 3.1))
    da = fade(tau, 2.9, 3.2) * (1 - fade(tau, 4.05, 4.3))
    if da > 0:
        g.rect(WX0 + 2, WY0 + 46, WX1 - 2, WY1 - 2, 14, fill=(0, 0, 0, int(120 * da)))
        oy = 18 * (1 - da)
        x0, y0, x1, y1 = 1000, 420 + oy, 1600, 800 + oy
        g.rect(x0, y0, x1, y1, 14, fill=rgba((31, 29, 44), da), outline=rgba((90, 84, 122), da), width=2)
        g.text("Select the extension directory", x0 + 26, y0 + 34, 17, "semi", TXT, da)
        for i, name in enumerate(("extension", "host")):
            ry = y0 + 70 + 56 * i
            if i == 0:
                g.rect(x0 + 16, ry, x1 - 16, ry + 50, 9, fill=rgba(grad(0.3), 0.32 * da),
                       outline=rgba(grad(0.4), 0.9 * da), width=1.6)
            folder_icon(g, x0 + 32, ry + 9, 32, da)
            g.text(name, x0 + 82, ry + 25, 18, "reg", TXT, da)
        hot = tau >= 3.85
        g.rect(x1 - 176, y1 - 62, x1 - 26, y1 - 24, 19, fill=rgba(grad(0.5 if not hot else 0.62), da))
        g.text("Select Folder", x1 - 101, y1 - 43, 15, "semi", (255, 255, 255), da, "c")
        g.text("Cancel", x1 - 206, y1 - 43, 15, "reg", DIM, da, "r")
    x, y = along([(0.4, 1320, 720), (1.3, 1690, 362), (2.0, 1690, 362), (2.7, 866, 420), (3.3, 866, 420),
                  (3.9, 1502, 762), (4.5, 1502, 762), (5.2, 1420, 720)], tau)
    draw_cursor(mc, x * S, y * S, S2_CLICKS, tau, fade(tau, 0.3, 0.6))
    return mc.reduce(S)


# ---------------------------------------------------------------- steps 3-5: the player
VX, VY, VW, VH = 700, 233, 1090, 613          # viewport on screen == player size at zoom 1
BX, BY = 924, 588                             # SAFlow button centre (player coords)
MENU = (758, 266, 948, 556)
P_CLICKS = (7.0, 8.9, 15.5)
T_DONE = 14.0
ZOOM = 1.75
F_BTN, F_TOAST = (778, 438), (312, 438)
P_CURSOR = [(6.0, 610, 400), (6.9, BX + 2, BY + 2), (7.55, BX + 2, BY + 2), (8.3, 812, 322), (9.3, 812, 322),
            (10.3, 720, 430), (14.5, 600, 470), (15.3, 100, 524)]


@lru_cache(maxsize=1)
def video_img():
    w, h = 2400, 1350
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / w, yy / h
    vs = [0.0, 0.42, 0.66, 0.8]
    cs = [(12, 12, 46), (84, 38, 128), (236, 108, 92), (252, 176, 96)]
    img = np.stack([np.interp(v, vs, [c[i] for c in cs]) for i in range(3)], -1).astype(np.float32)
    dsun = np.hypot((u - 0.64) * w / h, v - 0.64)
    img += np.exp(-(dsun / 0.2) ** 2)[..., None] * np.array([150, 100, 50], np.float32)
    img += np.clip((0.05 - dsun) * 400, 0, 1)[..., None] * np.array([255, 240, 210], np.float32)
    rng = np.random.default_rng(5)
    for _ in range(140):
        sx, sy = int(rng.uniform(0, w)), int(rng.uniform(0, h * 0.4))
        img[sy:sy + 3, sx:sx + 3] += rng.uniform(40, 150)
    for base, amp, c, (f1, f2, f3, ph) in ((0.69, 0.07, (92, 46, 124), (5.1, 11.3, 23.0, 0.4)),
                                           (0.78, 0.07, (52, 26, 86), (4.2, 9.7, 19.0, 2.1)),
                                           (0.88, 0.05, (20, 11, 42), (3.3, 8.1, 27.0, 4.0))):
        ridge = base + amp * (0.5 * np.sin(u * f1 + ph) + 0.3 * np.sin(u * f2 + ph * 2) + 0.12 * np.sin(u * f3 + ph * 3))
        m = np.clip((v - ridge) * h / 1.5, 0, 1)[..., None]
        shade = (1 - 0.35 * np.clip((v - ridge) * 4, 0, 1))[..., None]
        img = img * (1 - m) + np.array(c, np.float32) * shade * m
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


@lru_cache(maxsize=1)
def view_mask():
    m = Image.new("L", (VW * S, VH * S), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, VW * S - 1, VH * S - 1), 18 * S, fill=255)
    return m


def cam(tau):
    a = ease_io(clamp((tau - 5.0) / 1.2))
    b = ease_io(clamp((tau - 10.9) / 1.1))
    k = clamp(tau / 5.0)
    z0 = 1.0 + 0.06 * k
    z = lerp(z0, ZOOM, a)
    fx = lerp(545 + 30 * k, F_BTN[0], a) + (F_TOAST[0] - F_BTN[0]) * b
    fy = lerp(306.5 + 16 * k, F_BTN[1], a)
    hx, hy = VW / (2 * z), VH / (2 * z)
    return z, clamp(fx, hx, VW - hx), clamp(fy, hy, VH - hy)


def pct_at(tau):
    if tau < 9.3:
        return 0.0
    k = clamp((tau - 9.3) / (T_DONE - 9.3))
    return clamp(0.02 + 0.98 * (0.55 * k + 0.45 * ease_io(k)))


def to_screen(tau, x, y):
    z, fx, fy = cam(tau)
    return VX + VW / 2 + (x - fx) * z, VY + VH / 2 + (y - fy) * z


def mock_player(t):
    tau = t - TP
    z, fx, fy = cam(tau)
    ox, oy = fx - VW / (2 * z), fy - VH / (2 * z)
    k = video_img().width / VW
    pim = video_img().resize((VW * S, VH * S), Image.BILINEAR,
                             box=(ox * k, oy * k, (ox + VW / z) * k, (oy + VH / z) * k))
    g = G(pim, ox, oy, z)
    for i in range(14):
        g.rect(0, 473 + i * 10, VW, VH + 2, 0, fill=(0, 0, 0, 17))
    # timeline + controls
    g.rect(14, 558, 1076, 562, 2, fill=(255, 255, 255, 76))
    played = 14 + 1062 * (0.30 + 0.004 * tau)
    g.rect(14, 558, played, 562, 2, fill=(255, 62, 72, 255))
    g.circle(played, 560, 6.5, fill=(255, 62, 72, 255))
    wh = (255, 255, 255, 255)
    g.poly([(26, 578), (26, 598), (43, 588)], wh)
    g.poly([(70, 579), (70, 597), (83, 588)], wh)
    g.rect(84, 579, 87.5, 597, 0, fill=wh)
    g.poly([(112, 584), (118, 584), (125, 578), (125, 598), (118, 592), (112, 592)], wh)
    g.arc(125, 588, 7, -55, 55, wh, 2)
    g.text("1:%02d / 3:45" % (12 + int(tau)), 150, 588, 13, "reg", (238, 238, 238))
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cxx, cyy = 1056 + sx * 8, 588 + sy * 8
        g.stroke([(cxx, cyy - sy * 6), (cxx, cyy), (cxx - sx * 6, cyy)], wh, 2.2)
    g.circle(1012, 588, 7, outline=wh, width=2.4)
    g.circle(1012, 588, 2.4, fill=wh)
    for i in range(8):
        a = i * math.pi / 4
        g.stroke([(1012 + 8 * math.cos(a), 588 + 8 * math.sin(a)), (1012 + 10.6 * math.cos(a), 588 + 10.6 * math.sin(a))], wh, 3)
    g.rect(956.5, 579.5, 979.5, 596.5, 3, outline=wh, width=1.9)
    g.text("CC", 968, 588, 9.5, "bold", (255, 255, 255), 1, "c")
    # the SAFlow button
    u = 26 / 24
    hl = fade(tau, 0.8, 1.4) * (1 - fade(tau, 6.6, 7.0))
    if hl > 0:
        pr = 19 + 4 * (0.5 + 0.5 * math.sin(tau * 5.5))
        g.circle(BX, BY, pr + 5, outline=rgba(grad(0.2), 0.45 * hl), width=2)
        g.circle(BX, BY, pr, outline=rgba(grad(0.6), 0.95 * hl), width=2.2)
    saflow_glyph(g, BX, BY, u, wh)
    pct = pct_at(tau)
    working = 8.95 <= tau < T_DONE
    if working:
        g.circle(BX, BY, 10.5 * u + 1, outline=(255, 255, 255, 70), width=2.6 * u)
        if pct <= 0:
            a0 = (tau * 360) % 360
            g.arc(BX, BY, 10.5 * u + 1, a0, a0 + 90, rgba(PINK), 2.6 * u)
        else:
            g.arc(BX, BY, 10.5 * u + 1, -90, -90 + 360 * pct, rgba(PINK), 2.6 * u)
    tip = fade(tau, 1.3, 1.7) * (1 - fade(tau, 4.5, 4.9))
    if tip > 0:
        g.rect(BX - 70, 522, BX + 70, 552, 6, fill=(28, 28, 28, int(235 * tip)))
        g.text("Download (SAFlow)", BX, 537, 13, "semi", (238, 238, 238), tip, "c")
    # format menu
    ma = fade(tau, 7.05, 7.3) * (1 - fade(tau, 8.95, 9.12))
    if ma > 0:
        x0, y0, x1, y1 = MENU
        dy = 10 * (1 - ma)
        g.rect(x0 + 3, y0 + dy + 6, x1 + 3, y1 + dy + 6, 12, fill=(0, 0, 0, int(80 * ma)))
        g.rect(x0, y0 + dy, x1, y1 + dy, 12, fill=(28, 28, 28, int(240 * ma)))
        y = y0 + 8 + dy
        for head, items in (("MP3 · AUDIO", ("320 kbps", "192 kbps", "128 kbps")),
                            ("MP4 · VIDEO", ("1080p", "720p", "480p"))):
            g.text(head, x0 + 16, y + 14, 11.5, "reg", (170, 170, 170), ma, "l", 0.5)
            y += 26
            for it in items:
                if it == "320 kbps" and tau >= 8.2:
                    g.rect(x0, y, x1, y + 37, 0, fill=(255, 255, 255, int((60 if 8.9 <= tau < 9.0 else 28) * ma)))
                g.text(it, x0 + 16, y + 18.5, 14, "semi", (238, 238, 238), ma)
                y += 37
    # status panel (toast)
    ta = fade(tau, 8.95, 9.25)
    if ta > 0:
        done = tau >= T_DONE
        hh = 62 + 41 * ease_out(clamp((tau - T_DONE) / 0.3))
        x0, x1, y1 = 12, 312, 549
        y0 = y1 - hh + 10 * (1 - ta)
        g.rect(x0 + 3, y0 + 6, x1 + 3, y1 + 6, 12, fill=(0, 0, 0, int(80 * ta)))
        g.rect(x0, y0, x1, y1, 12, fill=(28, 28, 28, int(240 * ta)))
        if done:
            check(g, x0 + 15, y0 + 14, 15, rgba(GREEN, ta), clamp((tau - T_DONE) / 0.3), 2.2)
            g.text("Download complete", x0 + 38, y0 + 22, 14, "semi", (238, 238, 238), ta)
        else:
            s = "Downloading MP3 · 320 kbps" + (" — %d%%" % round(pct * 100) if pct > 0 else "")
            g.text(s, x0 + 14, y0 + 22, 14, "semi", (238, 238, 238), ta)
        for sgn in (1, -1):
            g.stroke([(x1 - 23, y0 + 22 - 4.5 * sgn), (x1 - 14, y0 + 22 + 4.5 * sgn)], (170, 170, 170, int(255 * ta)), 1.6)
        g.rect(x0 + 14, y0 + 46, x1 - 14, y0 + 50, 2, fill=(255, 255, 255, int(51 * ta)))
        fw = 1.0 if (done or pct <= 0) else pct
        fa = ta * ((0.25 + 0.45 * (0.5 + 0.5 * math.sin(tau * 4.5))) if (pct <= 0 and not done) else 1.0)
        wpx, hpx = int(g.L(272 * fw)), max(2, int(g.L(4)))
        if wpx > 2:
            bar = grad_img(max(2, int(g.L(272))), hpx).crop((0, 0, wpx, hpx))
            g.img.paste(bar, (int(g.X(x0 + 14)), int(g.Y(y0 + 46))), Image.new("L", bar.size, int(255 * fa)))
        if done:
            pa = fade(tau, T_DONE + 0.15, T_DONE + 0.45)
            hot = tau >= 15.25
            g.rect(x0 + 14, y0 + 60, x0 + 156, y0 + 91, 15.5, fill=(255, 255, 255, int((56 if hot else 31) * pa)))
            folder_icon(g, x0 + 27, y0 + 67.5, 16, pa)
            g.text("Show in Songs", x0 + 51, y0 + 75.5, 13, "reg", (255, 255, 255), pa)
    # cursor
    ca = fade(tau, 5.9, 6.2) * (1 - fade(tau, 10.5, 10.8)) + fade(tau, 14.4, 14.7)
    if ca > 0:
        x, y = along(P_CURSOR, tau)
        draw_cursor(pim, g.X(x), g.Y(y), P_CLICKS, tau, clamp(ca))
    mc = Image.new("RGB", (W * S, H * S))
    mc.paste(pim, (VX * S, VY * S), view_mask())
    ImageDraw.Draw(mc).rounded_rectangle((VX * S, VY * S, (VX + VW) * S, (VY + VH) * S), 18 * S,
                                         outline=(84, 76, 112), width=2 * S)
    return mc.reduce(S)


# ---------------------------------------------------------------- step 6: the folder
def mock_folder(t):
    tau = t - T6
    mc = Image.new("RGB", (W * S, H * S))
    g = G(mc)
    window(g, "Songs")
    x = 782
    for i, part in enumerate(("Downloads", "SAFlow", "Songs")):
        last = i == 2
        g.text(part, x, 296, 16, "semi" if last else "reg", TXT if last else DIM)
        x += text_w(part, "semi" if last else "reg", 16) + 14
        if not last:
            g.stroke([(x, 290), (x + 6, 296), (x, 302)], rgba(DIM), 1.8)
            x += 22
    g.rect(WX0 + 2, 318, WX1 - 2, 319, 0, fill=rgba(EDGE))
    g.rect(980, 319, 981, WY1 - 2, 0, fill=rgba(EDGE))
    for i, name in enumerate(("Songs", "Videos")):
        y = 340 + 54 * i
        if i == 0:
            g.rect(WX0 + 14, y, 968, y + 46, 9, fill=rgba((255, 255, 255), 0.09))
        folder_icon(g, WX0 + 30, y + 8, 30)
        g.text(name, WX0 + 76, y + 23, 17, "semi" if i == 0 else "reg", TXT if i == 0 else DIM)
    g.text("Name", 1010, 346, 14, "reg", DIM)
    g.text("Size", 1620, 346, 14, "reg", DIM)
    rows = [("My Favourite Song.mp3", "8.4 MB"), ("Road Trip Mix.mp3", "7.1 MB"), ("Morning Podcast.mp3", "21.6 MB")]
    for i, (name, size) in enumerate(rows):
        y = 370 + 62 * i
        if i == 0:
            a = clamp((tau - 0.35) / 0.3)
            pulse = 0.6 + 0.4 * math.sin(tau * 5)
            g.rect(996, y + 3, WX1 - 18, y + 59, 10, fill=rgba(grad(0.3), 0.30 * a),
                   outline=rgba(grad(0.45), a * pulse), width=2)
            song_icon(g, 1012, y + 12, 38)
            g.text(name, 1066, y + 31, 19, "semi", TXT)
            g.text(size, 1620, y + 31, 16, "reg", TXT)
            g.text("NEW", 1500, y + 31, 12, "bold", (255, 255, 255), a, "l", 2.0, (0.2, 1.0))
        else:
            song_icon(g, 1012, y + 12, 38, 1.0, False)
            g.text(name, 1066, y + 31, 19, "reg", (150, 146, 168))
            g.text(size, 1620, y + 31, 16, "reg", DIM)
    g.text("1 item selected", 1010, WY1 - 26, 14, "reg", DIM)
    return mc.reduce(S)


# ---------------------------------------------------------------- mock layer + transitions
MCX, MCY = 1245, 540


def arr(img):
    return np.asarray(img, np.float32)


def zoomed(img, z, px, py):
    return img.transform((W, H), Image.AFFINE, (1 / z, 0, px - px / z, 0, 1 / z, py - py / z), Image.BICUBIC)


def vshift(a, dy):
    dy = int(dy)
    out = np.zeros_like(a)
    if dy >= H or dy <= -H:
        return out
    if dy > 0:
        out[dy:] = a[:H - dy]
    elif dy < 0:
        out[:H + dy] = a[-dy:]
    else:
        out[:] = a
    return out


def mblur(a, length, axis):
    k = int(length) | 1
    if k < 3:
        return a
    r = k // 2
    pad = [(0, 0)] * 3
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a, pad, mode="edge"), axis=axis, dtype=np.float32)
    sl_hi = [slice(None)] * 3
    sl_lo = [slice(None)] * 3
    sl_hi[axis] = slice(k, None)
    sl_lo[axis] = slice(None, -k)
    return (c[tuple(sl_hi)] - c[tuple(sl_lo)]) / k


def mock_layer(t, soft, st):
    """Returns the right-hand mock as a float array (or None), handling scene transitions."""
    if t < T1 or t >= TE + 0.15:
        return None
    halo = fade(t, T1, T1 + 0.8) * (1 - fade(t, TE - 0.4, TE + 0.1))
    blob(soft, st, MCX, MCY, 760, 430, grad(0.3), 0.15 * halo)
    if t < T1 + 0.75:                                   # zoom in from the logo
        p = clamp((t - T1) / 0.75)
        e = ease_out(p)
        blob(soft, st, MCX, MCY, 900, 10, (200, 170, 255), 1.2 * math.sin(math.pi * p))
        return arr(zoomed(mock_setup(t), 0.8 + 0.2 * e, MCX, MCY)) * e
    if t < T2 - 0.35:
        return arr(mock_setup(t))
    if t < T2 + 0.35:                                   # vertical push with motion blur
        p = (t - (T2 - 0.35)) / 0.7
        e = ease_io(p)
        a = vshift(arr(mock_setup(t)), -900 * e) + vshift(arr(mock_browser(t)), 900 * (1 - e))
        return mblur(a, 56 * math.sin(math.pi * p), 0)
    if t < TP - 0.35:
        return arr(mock_browser(t))
    if t < TP + 0.35:                                   # diagonal light wipe
        p = (t - (TP - 0.35)) / 0.7
        xl = -500 + (W + 1000) * ease_io(p)
        dd = st["diag"] - xl
        m = np.clip(0.5 - dd / 60, 0, 1)[..., None]
        out = arr(mock_browser(t)) * (1 - m) + arr(mock_player(t)) * m
        k = math.sin(math.pi * p)
        glow = np.exp(-(dd / 22) ** 2) * 1.0 + np.exp(-(dd / 150) ** 2) * 0.28
        return out + (glow * k)[..., None] * np.array([255, 205, 245], np.float32)
    if t < T6 - 0.35:
        a = arr(mock_player(t))
        pp = (t - TP - 10.9) / 1.1                      # whip pan to the status panel
        if 0 < pp < 1:
            a = mblur(a, 110 * math.sin(math.pi * pp), 1)
        return a
    if t < T6 + 0.35:                                   # zoom through the "Show in Songs" button
        p = (t - (T6 - 0.35)) / 0.7
        e = ease_io(p)
        px, py = to_screen(15.6, 95, 524)
        a = arr(zoomed(mock_player(t), 1 + 3.2 * e * e, px, py)) * (1 - e)
        b = arr(zoomed(mock_folder(t), 0.72 + 0.28 * ease_out(p), MCX, MCY)) * e
        blob(soft, st, lerp(px, MCX, e), lerp(py, MCY, e), 520, 520, (255, 235, 250), 0.55 * math.sin(math.pi * p))
        return a + b
    if t < TE - 0.45:
        return arr(mock_folder(t))
    p = clamp((t - (TE - 0.45)) / 0.6)                  # fall away into the end card
    e = ease_in(p)
    blob(soft, st, MCX, MCY, 1000, 10, (200, 170, 255), 1.3 * math.sin(math.pi * p))
    return arr(zoomed(mock_folder(t), 1 - 0.22 * e, MCX, MCY)) * (1 - ease_io(p))


# ---------------------------------------------------------------- frame
def render(i):
    st = statics()
    t = i / FPS
    canvas = Image.new("RGB", (W * S, H * S))
    d = ImageDraw.Draw(canvas)
    soft = np.zeros((QH, QW, 3), np.float32)

    blob(soft, st, CX - 520 + 90 * math.sin(t * 0.31), CY - 90 + 40 * math.cos(t * 0.23),
         620, 420, grad(0.0), 0.15)
    blob(soft, st, CX + 560 + 80 * math.cos(t * 0.27), CY + 130 + 40 * math.sin(t * 0.19),
         560, 380, grad(1.0), 0.085)
    pim = Image.new("RGB", (QW, QH))
    pd = ImageDraw.Draw(pim)
    for p in st["parts"]:
        x = ((p["x"] + p["dx"] * t + 14 * math.sin(t * 0.5 + p["ph"])) % W) / 4
        y = ((p["y"] - p["v"] * t) % H) / 4
        b = p["b"] * (0.55 + 0.45 * math.sin(t * 1.4 + p["ph"])) * 0.8
        pd.ellipse((x - p["r"], y - p["r"], x + p["r"], y + p["r"]), fill=col(grad(p["u"]), b))
    soft += np.asarray(pim.filter(ImageFilter.GaussianBlur(1.3)), np.float32)

    scene_open(t, canvas, d, soft, st)
    scene_logo(t, canvas, d, soft, st)
    captions(t, canvas)
    scene_end(t, canvas, d, soft, st)
    mock = mock_layer(t, soft, st)

    sh = np.asarray(canvas.reduce(S), np.float32)
    if mock is not None:
        sh = np.clip(sh + mock, 0, 255)
    small = Image.fromarray(sh.astype(np.uint8)).reduce(4)
    g1 = small.filter(ImageFilter.GaussianBlur(2.5)).resize((W, H), Image.BILINEAR)
    g2 = small.filter(ImageFilter.GaussianBlur(11)).resize((W, H), Image.BILINEAR)
    gk = 0.55 if mock is not None else 1.0              # UI shots get a gentler bloom
    light = st["bg"] + upscale(soft)
    light += gk * (0.28 * np.asarray(g1, np.float32) + 0.45 * np.asarray(g2, np.float32))
    if mock is not None:                                # windows are solid: they block the light behind them
        light *= 1 - 0.82 * np.clip(mock.max(axis=2, keepdims=True) / 16, 0, 1)
    f = sh + light * (1 - sh / 255)                     # screen: glow never washes out shapes
    f += st["grain"][i % 6]
    f *= st["vig"] * (fade(t, 0.0, 0.7) * (1 - fade(t, DUR - 1.0, DUR - 0.2)))
    f[:BAR] = 0
    f[H - BAR:] = 0
    return np.clip(f, 0, 255).astype(np.uint8).tobytes()


# ---------------------------------------------------------------- audio
def make_audio(path):
    sr = 44100
    n = int(DUR * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(3)
    tau = 2 * np.pi

    def seg(a, b, c, e):
        return np.clip((t - a) / (b - a), 0, 1) * np.clip((e - t) / (e - c), 0, 1)

    def bp(x, lo, hi):
        X = np.fft.rfft(x)
        fr = np.fft.rfftfreq(len(x), 1 / sr)
        X[(fr < lo) | (fr > hi)] = 0
        return np.fft.irfft(X, len(x))

    L = np.zeros(n)
    R = np.zeros(n)

    drone = sum(a * np.sin(tau * f * t + 0.3 * np.sin(tau * 0.1 * t))
                for f, a in ((55, .5), (82.41, .2), (110, .18), (27.5, .25)))
    drone *= seg(0, 2.5, DUR - 1.4, DUR - 0.1) * 0.26 * (1 + 0.15 * np.sin(tau * 0.07 * t))
    L += drone
    R += drone

    u = np.clip((t - 1.6) / (T_IMP - 1.6), 0, 1)
    env = u ** 3 * (t < T_IMP)
    sweep = np.sin(tau * np.cumsum(150 * 2 ** (3 * u)) / sr) * env * 0.10
    L += bp(rng.standard_normal(n), 600, 7000) * env * 0.22 + sweep
    R += bp(rng.standard_normal(n), 600, 7000) * env * 0.22 + sweep

    ti = np.maximum(t - T_IMP, 0)
    on = t >= T_IMP
    boom = np.sin(tau * np.cumsum(38 + 50 * np.exp(-ti * 9)) / sr) * np.exp(-ti * 2.2) * 0.9 * on
    for ch in (L, R):
        ch += boom
        ch += bp(rng.standard_normal(n), 100, 3000) * np.exp(-ti * 5) * 0.32 * on
        ch += bp(rng.standard_normal(n), 5000, 12000) * np.exp(-ti * 1.5) * 0.05 * on

    chords = [(T_IMP, T1, [220, 277.18, 329.63, 440, 493.88]),
              (T1, T2, [146.83, 220, 293.66, 369.99, 440]),
              (T2, TP, [185, 277.18, 369.99, 440, 554.37]),
              (TP, T4, [164.81, 246.94, 329.63, 415.30, 493.88]),
              (T4, T5, [138.59, 220, 329.63, 440, 554.37]),
              (T5, T6, [146.83, 220, 293.66, 369.99, 587.33]),
              (T6, TE, [164.81, 246.94, 329.63, 415.30, 659.25]),
              (TE, DUR, [220, 329.63, 440, 554.37, 659.25, 880])]
    for a, b, freqs in chords:
        e = seg(a - 0.1, a + 0.8, b - 0.3, min(b + 0.7, DUR - 0.05))
        for j, f in enumerate(freqs):
            ph = j * 1.7
            L += 0.026 * e * (np.sin(tau * f * 1.003 * t + ph) + np.sin(tau * f * 0.998 * t)
                              + 0.25 * np.sin(tau * 2 * f * t + ph))
            R += 0.026 * e * (np.sin(tau * f * 0.997 * t + ph) + np.sin(tau * f * 1.002 * t)
                              + 0.25 * np.sin(tau * 2 * f * t))

    def note(t0, f, g, pan=0.5, decay=5.0, dur=1.6):
        i0 = int(t0 * sr)
        m = min(int(dur * sr), n - i0)
        if i0 < 0 or m <= 0:
            return
        x = np.arange(m) / sr
        s = (np.sin(tau * f * x) * np.exp(-x * decay) + 0.4 * np.sin(tau * 2.01 * f * x) * np.exp(-x * decay * 1.6))
        s *= g * np.clip(x / 0.004, 0, 1)
        L[i0:i0 + m] += s * (1 - pan)
        R[i0:i0 + m] += s * pan

    def tick(t0, g=0.16):
        i0 = int(t0 * sr)
        m = int(0.05 * sr)
        x = np.arange(m) / sr
        s = (np.sin(tau * 2100 * x) + 0.6 * np.sin(tau * 3400 * x)) * np.exp(-x * 120) * g
        L[i0:i0 + m] += s
        R[i0:i0 + m] += s

    def thump(t0, g=0.30):
        i0 = int(t0 * sr)
        m = min(int(0.5 * sr), n - i0)
        x = np.arange(m) / sr
        s = np.sin(tau * np.cumsum(42 + 60 * np.exp(-x * 30)) / sr) * np.exp(-x * 9) * g
        L[i0:i0 + m] += s
        R[i0:i0 + m] += s

    for j, f in enumerate([880, 1108.73, 1318.51, 1479.98, 1760, 2217.46]):       # title letters
        note(5.2 + j * 0.08, f, 0.05, 0.25 + 0.09 * j)
    pat = [0, 2, 1, 3, 2, 4, 3, 2]
    step, k = 0.3, 0
    tt = T1
    while tt < TE - 0.2:                                                          # walkthrough pulse
        freqs = next(fr for a, b, fr in chords if a <= tt < b)
        swell = 0.6 + 0.4 * clamp((tt - T1) / 20)
        note(tt, freqs[pat[k % 8] % len(freqs)] * 2, 0.036 * swell, 0.3 + 0.4 * (k % 2), 8.0, 0.9)
        if k % 4 == 0:
            thump(tt, 0.26 * swell)
        tt += step
        k += 1
    for c in (T1 + 1.6, T1 + 1.85, T2 + 1.4, T2 + 2.8, T2 + 4.0, TP + 7.0, TP + 8.9, TP + 15.5):
        tick(c)
    for j in range(4):                                                            # setup check marks
        note(T1 + 3.35 + 0.48 * j, 1318.51 * (1 + 0.06 * j), 0.05, 0.6, 9.0, 0.7)
    note(T2 + 4.3, 880, 0.08, 0.4)
    note(T2 + 4.3, 1108.73, 0.07, 0.6)
    note(TP + 7.05, 987.77, 0.05, 0.6, 9.0)
    note(TP + T_DONE, 1318.51, 0.11, 0.4)                                         # download complete
    note(TP + T_DONE + 0.13, 1760, 0.11, 0.6)
    note(TE + 0.25, 880, 0.09, 0.4)
    note(TE + 0.25, 1318.51, 0.07, 0.6)

    for c, g in ((T1 - 0.1, .15), (T2, .14), (TP, .15), (T4 + 0.6, .09), (T5 + 0.55, .13), (T6, .16), (TE - 0.1, .14)):
        e = np.exp(-((t - c) / 0.24) ** 2) * g
        L += bp(rng.standard_normal(n), 400, 5000) * e
        R += bp(rng.standard_normal(n), 400, 5000) * e

    m = int(2.2 * sr)
    nfft = n + m
    out = []
    for ch in (L, R):
        ir = rng.standard_normal(m) * np.exp(-np.arange(m) / sr * 3.2)
        ir /= np.sqrt((ir ** 2).sum())
        wet = np.fft.irfft(np.fft.rfft(ch, nfft) * np.fft.rfft(ir, nfft), nfft)[:n]
        out.append(ch + 0.30 * wet)
    a = np.stack(out, -1) * seg(0, 0.05, DUR - 1.0, DUR - 0.1)[:, None]
    a = np.tanh(a / np.abs(a).max() * 1.4) / np.tanh(1.4) * 0.89
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((a * 32767).astype("<i2").tobytes())


# ---------------------------------------------------------------- main
def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--stills":
        os.makedirs(sys.argv[2], exist_ok=True)
        for s in sys.argv[3:]:
            i = int(round(float(s) * FPS))
            Image.frombytes("RGB", (W, H), render(i)).save(os.path.join(sys.argv[2], f"still_{float(s):05.2f}.png"))
        return
    out = os.path.join(HERE, "saflow-intro.mp4")
    wav = os.path.join(tempfile.mkdtemp(), "score.wav")
    make_audio(wav)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", wav,
         "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "-shortest", out],
        stdin=subprocess.PIPE)
    with Pool(max(1, min(8, cpu_count() - 1))) as pool:
        for i, frame in enumerate(pool.imap(render, range(N), chunksize=2)):
            ff.stdin.write(frame)
            if i % 150 == 0:
                print(f"frame {i}/{N}", flush=True)
    ff.stdin.close()
    if ff.wait() != 0:
        sys.exit("ffmpeg failed")
    os.remove(wav)
    print("wrote", out)


if __name__ == "__main__":
    main()
