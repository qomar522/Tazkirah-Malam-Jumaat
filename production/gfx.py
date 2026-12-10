"""Procedural cinematic graphics for "Tazkirah Malam Jumaat".

Everything here is generated (no stock footage): night-sky + moon, a mosque
at night, mosque lanterns, the opening title and the closing card.
All renderers return float32 RGB frames in [0, 1] at 1080x1920.
"""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, "fonts")

GOLD = np.array([212, 175, 55], np.float32) / 255
GOLD_LIGHT = np.array([246, 227, 161], np.float32) / 255
GOLD_DARK = np.array([154, 116, 38], np.float32) / 255
IVORY = np.array([245, 241, 232], np.float32) / 255
AMBER = np.array([255, 176, 84], np.float32) / 255


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


# ----------------------------------------------------------------- helpers
def smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def ease(x):
    """Ease-in-out (cubic) on a scalar in [0,1]."""
    x = min(max(x, 0.0), 1.0)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_out(x):
    x = min(max(x, 0.0), 1.0)
    return 1 - (1 - x) ** 3


def ramp(t, a, b):
    return min(max((t - a) / (b - a), 0.0), 1.0)


def vgrad(top, bottom, h=H, w=W, power=1.0):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None] ** power
    g = top[None, None, :] * (1 - y) + bottom[None, None, :] * y
    return np.broadcast_to(g, (h, w, 3)).copy()


def radial(cx, cy, r, h=H, w=W):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r
    return np.exp(-d * d).astype(np.float32)


def fractal_noise(h, w, seed, octaves=5, base=6):
    rng = np.random.default_rng(seed)
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = base * 2 ** o
        small = rng.random((max(2, int(n * h / w)), n)).astype(np.float32)
        out += amp * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= 0.5
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-6)


def zoom(img, s, cx=W / 2, cy=H / 2):
    if abs(s - 1) < 1e-4:
        return img
    M = np.array([[s, 0, cx - s * cx], [0, s, cy - s * cy]], np.float32)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def over(dst, rgb, a):
    """Alpha-composite rgb (HxWx3) with alpha a (HxW) onto dst in place."""
    a = a[..., None]
    dst *= (1 - a)
    dst += rgb * a
    return dst


def paste(dst, sprite_rgb, sprite_a, x, y, additive=False, opacity=1.0):
    """Paste a sprite at integer top-left (x, y) with clipping."""
    h, w = sprite_a.shape
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, dst.shape[1]), min(y + h, dst.shape[0])
    if x0 >= x1 or y0 >= y1:
        return
    sr = sprite_rgb[y0 - y:y1 - y, x0 - x:x1 - x]
    sa = sprite_a[y0 - y:y1 - y, x0 - x:x1 - x, None] * opacity
    region = dst[y0:y1, x0:x1]
    if additive:
        region += sr * sa
    else:
        region *= (1 - sa)
        region += sr * sa


def glow_sprite(r):
    s = int(r * 6) | 1
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) - s // 2
    return np.exp(-(xx ** 2 + yy ** 2) / (2 * r * r)).astype(np.float32)


def soft_disc(r, edge=0.12, rim=0.25):
    """Bokeh disc: flat body with brighter rim and soft edge."""
    s = int(r * 2 + 6)
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) - s / 2
    d = np.sqrt(xx ** 2 + yy ** 2) / r
    body = 1 - smoothstep(1 - edge, 1.0, d)
    ring = np.exp(-((d - 0.93) ** 2) / 0.004) * rim
    return np.clip(body * (0.75 + ring), 0, 1.2).astype(np.float32)


# ------------------------------------------------------------- star field
class Stars:
    def __init__(self, n, seed, ymax=1.0, drift=(-4.0, 0.0)):
        rng = np.random.default_rng(seed)
        self.x = rng.uniform(-60, W + 60, n)
        self.y = rng.uniform(0, H * ymax, n) ** 1.0
        # bias stars towards the top of the frame
        self.y = (rng.random(n) ** 1.6) * H * ymax
        self.b = rng.random(n) ** 3 * 0.9 + 0.08
        self.f = rng.uniform(0.6, 2.4, n)
        self.p = rng.uniform(0, 2 * np.pi, n)
        self.drift = drift

    def layer(self, t):
        lay = np.zeros((H, W), np.float32)
        x = (self.x + self.drift[0] * t).astype(int)
        y = (self.y + self.drift[1] * t).astype(int)
        b = self.b * (0.7 + 0.3 * np.sin(self.p + self.f * t * 2 * np.pi * 0.35))
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        np.add.at(lay, (y[ok], x[ok]), b[ok])
        core = cv2.GaussianBlur(lay, (0, 0), 0.9) * 5.0
        halo = cv2.GaussianBlur(lay, (0, 0), 3.5) * 10.0
        return np.clip(core + halo, 0, 1.5)


def moon_layers(r, phase_off=0.36):
    """Crescent moon sprite (rgb, alpha) and its glow sprite."""
    pad = int(r * 4)
    s = 2 * pad
    big = np.zeros((s * 2, s * 2), np.uint8)
    cut = np.zeros_like(big)
    cv2.circle(big, (s, s), int(r * 2), 255, -1, cv2.LINE_AA)
    cv2.circle(cut, (s + int(r * 2 * phase_off * 1.15), s - int(r * 2 * phase_off * 0.45)),
               int(r * 2 * 0.93), 255, -1, cv2.LINE_AA)
    m = (big.astype(np.float32) - cut.astype(np.float32)).clip(0, 255) / 255
    m = cv2.resize(m, (s, s), interpolation=cv2.INTER_AREA)
    # subtle surface texture
    tex = 0.88 + 0.12 * fractal_noise(s, s, 7, octaves=4, base=4)
    rgb = np.dstack([m * 0 + 1.0, m * 0 + 0.95, m * 0 + 0.84]).astype(np.float32) * tex[..., None]
    glow = cv2.GaussianBlur(m, (0, 0), r * 0.9) * 1.3 + cv2.GaussianBlur(m, (0, 0), r * 0.25) * 0.6
    return rgb, m.astype(np.float32), glow.astype(np.float32)


class Particles:
    """Floating golden dust."""

    def __init__(self, n, seed, area=(0, 0, W, H), speed=(-12, -28), size=(1.2, 3.2)):
        rng = np.random.default_rng(seed)
        x0, y0, x1, y1 = area
        self.x = rng.uniform(x0, x1, n)
        self.y = rng.uniform(y0, y1, n)
        self.vx = rng.uniform(-8, 8, n)
        self.vy = rng.uniform(min(speed), max(speed), n)
        self.sz = rng.uniform(*size, n)
        self.b = rng.uniform(0.25, 1.0, n)
        self.ph = rng.uniform(0, 6.28, n)
        self.area = area
        self.sprites = {}

    def draw(self, img, t, color=GOLD_LIGHT, opacity=1.0):
        x0, y0, x1, y1 = self.area
        hgt = y1 - y0
        for i in range(len(self.x)):
            px = self.x[i] + self.vx[i] * t + 6 * math.sin(self.ph[i] + t * 0.8)
            py = y0 + (self.y[i] - y0 + self.vy[i] * t) % hgt
            r = round(self.sz[i] * 2) / 2
            if r not in self.sprites:
                self.sprites[r] = glow_sprite(r)
            sp = self.sprites[r]
            tw = 0.55 + 0.45 * math.sin(self.ph[i] * 3 + t * 2.1)
            a = sp * self.b[i] * tw
            rgb = np.broadcast_to(color, sp.shape + (3,))
            paste(img, rgb, a, int(px) - sp.shape[1] // 2, int(py) - sp.shape[0] // 2,
                  additive=True, opacity=opacity)


# --------------------------------------------------------------- scenes
class SkyScene:
    """Langit malam & bulan sabit, awan nipis bergerak perlahan."""

    def __init__(self, seed=11, dur=3.0, moon=(0.64, 0.30), moon_r=105):
        self.dur = dur
        self.bg = vgrad(np.array([2, 4, 10], np.float32) / 255,
                        np.array([16, 22, 40], np.float32) / 255, power=1.4)
        self.bg += radial(W * 0.5, H * 1.05, 900)[..., None] * np.array([0.10, 0.06, 0.02], np.float32)
        self.stars = Stars(1100, seed, ymax=1.0)
        self.mx, self.my, r = W * moon[0], H * moon[1], moon_r
        self.moon_rgb, self.moon_a, self.moon_glow = moon_layers(r)
        cw = W + 900
        n = fractal_noise(H, cw, seed + 1, octaves=6, base=5)
        self.clouds = smoothstep(0.52, 0.85, n) * 0.55
        self.cloud_lit = radial(self.mx + 450, self.my, 420, H, cw)

    def render(self, t):
        img = self.bg.copy()
        img += self.stars.layer(t)[..., None] * np.array([0.92, 0.95, 1.0], np.float32)
        gl = self.moon_glow
        s = gl.shape[0]
        x, y = int(self.mx - s / 2 + t * -3), int(self.my - s / 2 + t * -1)
        paste(img, np.broadcast_to(np.array([1.0, 0.85, 0.55], np.float32), gl.shape + (3,)),
              gl * 0.55, x, y, additive=True)
        paste(img, self.moon_rgb, self.moon_a, x, y)
        off = int(t * 22) % 900
        c = self.clouds[:, off:off + W]
        lit = self.cloud_lit[:, off:off + W]
        ccol = np.array([0.10, 0.11, 0.15], np.float32) + lit[..., None] * np.array([0.55, 0.45, 0.30], np.float32)
        over(img, np.broadcast_to(ccol, img.shape) if ccol.ndim == 1 else ccol, c)
        return zoom(np.clip(img, 0, 1), 1.0 + 0.05 * t / self.dur, W * 0.6, H * 0.35)


def onion_dome(cx, base_y, hw, h, n=60):
    prof = [(0.0, 0.92), (0.12, 1.02), (0.32, 1.06), (0.52, 0.94), (0.72, 0.62),
            (0.88, 0.25), (1.0, 0.0)]
    ys = np.linspace(0, 1, n)
    xs = np.interp(ys, [p[0] for p in prof], [p[1] for p in prof])
    right = [(cx + hw * x, base_y - h * y) for x, y in zip(xs, ys)]
    left = [(cx - hw * x, base_y - h * y) for x, y in zip(xs[::-1], ys[::-1])]
    return np.array(right + left, np.float32)


def arch(cx, bottom, w, h):
    """Pointed (Islamic) arch window polygon."""
    pts = [(cx - w / 2, bottom), (cx - w / 2, bottom - h + w * 0.55)]
    for a in np.linspace(math.pi, math.pi * 1.5, 12):
        pts.append((cx + w * 0.5 + w * math.cos(a) * 1.0 - w * 0.0, bottom - h + w * 0.55 + w * math.sin(a) * 0.95))
    pts = [(cx - w / 2, bottom), (cx - w / 2, bottom - h * 0.62)]
    for i in range(1, 13):
        u = i / 12
        pts.append((cx - w / 2 + (w / 2) * math.sin(u * math.pi / 2),
                    bottom - h * 0.62 - h * 0.38 * (1 - (1 - u) ** 2)))
    for i in range(12, -1, -1):
        u = i / 12
        pts.append((cx + w / 2 - (w / 2) * math.sin(u * math.pi / 2),
                    bottom - h * 0.62 - h * 0.38 * (1 - (1 - u) ** 2)))
    pts.append((cx + w / 2, bottom))
    return np.array(pts, np.float32)


def crescent_mask(canvas, cx, cy, r, color=255, k=2):
    big = np.zeros_like(canvas)
    cv2.circle(big, (int(cx * k), int(cy * k)), int(r * k), color, -1, cv2.LINE_AA)
    cv2.circle(big, (int((cx + r * 0.45) * k), int((cy - r * 0.2) * k)), int(r * 0.85 * k), 0, -1, cv2.LINE_AA)
    np.maximum(canvas, big, out=canvas)


class MosqueScene:
    """Masjid pada waktu malam dengan tingkap bercahaya & pantulan kolam."""

    def __init__(self, seed=21, dur=3.0, G=1300):
        self.dur, self.G = dur, G
        k = 2  # supersample
        sil = np.zeros((H * k, W * k), np.uint8)
        win = np.zeros_like(sil)

        def poly(c, pts, v=255):
            cv2.fillPoly(c, [np.round(np.asarray(pts) * k).astype(np.int32)], v, cv2.LINE_AA)

        def rect(c, x0, y0, x1, y1, v=255):
            poly(c, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], v)

        # wings, hall, drum, domes
        rect(sil, 120, G - 210, 270, G)
        rect(sil, 810, G - 210, 960, G)
        rect(sil, 250, G - 310, 830, G)
        poly(sil, [(240, G - 310), (840, G - 310), (830, G - 322), (250, G - 322)])
        rect(sil, 385, G - 395, 695, G - 315)
        poly(sil, onion_dome(540, G - 390, 165, 250))
        for cx in (335, 745):
            rect(sil, cx - 62, G - 350, cx + 62, G - 315)
            poly(sil, onion_dome(cx, G - 345, 70, 110))
        # minarets
        for mx in (175, 905):
            rect(sil, mx - 22, G - 760, mx + 22, G)
            for by in (G - 470, G - 680):
                poly(sil, [(mx - 38, by), (mx + 38, by), (mx + 30, by + 16), (mx - 30, by + 16)])
            rect(sil, mx - 26, G - 790, mx + 26, G - 755)
            poly(sil, onion_dome(mx, G - 785, 30, 70))
            rect(sil, mx - 1.5, G - 890, mx + 1.5, G - 850)
        # finials + crescents
        rect(sil, 538.5, G - 700, 541.5, G - 630)
        for cx, top in ((335, G - 455), (745, G - 455)):
            rect(sil, cx - 1.5, top - 40, cx + 1.5, top + 2)
        cres = np.zeros_like(sil)
        crescent_mask(cres, 540, G - 715, 16, k=k)
        crescent_mask(cres, 175, G - 900, 9, k=k)
        crescent_mask(cres, 905, G - 900, 9, k=k)
        crescent_mask(cres, 335, G - 500, 8, k=k)
        crescent_mask(cres, 745, G - 500, 8, k=k)
        np.maximum(sil, cres, out=sil)
        # windows
        for i in range(7):
            poly(win, arch(312 + i * 76, G - 140, 34, 120))
        for i in range(5):
            poly(win, arch(436 + i * 52, G - 325, 20, 48))
        poly(win, arch(540, G, 92, 190))
        for cx in (165, 225, 855, 915):
            poly(win, arch(cx, G - 70, 26, 90))
        for mx in (175, 905):
            for wy in (G - 540, G - 610, G - 300, G - 380):
                poly(win, arch(mx, wy, 10, 34))
        ds = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        self.sil, self.win = ds(sil), ds(win)
        self.win *= self.sil  # windows only inside the building
        self.cres = ds(cres)

        sky = vgrad(np.array([3, 5, 12], np.float32) / 255,
                    np.array([20, 24, 40], np.float32) / 255, power=1.2)
        sky += radial(W * 0.5, G, 650)[..., None] * np.array([0.22, 0.13, 0.05], np.float32)
        self.sky = sky
        self.stars = Stars(650, seed, ymax=0.7)
        self.mx, self.my = W * 0.80, H * 0.17
        self.moon_rgb, self.moon_a, self.moon_glow = moon_layers(55)
        # rim light from moon (upper-right edges)
        shifted = np.roll(np.roll(self.sil, 3, axis=0), -3, axis=1)
        self.rim = np.clip(self.sil - shifted, 0, 1)
        self.rim = cv2.GaussianBlur(self.rim, (0, 0), 0.8)
        self.wglow = cv2.GaussianBlur(self.win, (0, 0), 14) * 1.2 + cv2.GaussianBlur(self.win, (0, 0), 60) * 1.6
        self.dust = Particles(70, seed + 3, area=(0, G - 500, W, G + 80), speed=(-6, -14), size=(1.0, 2.6))
        rng = np.random.default_rng(seed + 9)
        self.ph = rng.uniform(0, 6.28, 4)

    def render(self, t):
        G = self.G
        img = self.sky.copy()
        img += self.stars.layer(t)[..., None] * 0.85
        gl = self.moon_glow
        s = gl.shape[0]
        x, y = int(self.mx - s / 2), int(self.my - s / 2)
        paste(img, np.broadcast_to(np.array([1.0, 0.85, 0.55], np.float32), gl.shape + (3,)), gl * 0.5, x, y, additive=True)
        paste(img, self.moon_rgb, self.moon_a, x, y)
        flick = 1.0 + 0.04 * math.sin(t * 7.1 + self.ph[0]) + 0.03 * math.sin(t * 12.3 + self.ph[1])
        body = np.array([0.018, 0.020, 0.030], np.float32)
        over(img, np.broadcast_to(body, img.shape), self.sil)
        img += self.rim[..., None] * np.array([0.55, 0.42, 0.22], np.float32) * 0.8
        img += self.cres[..., None] * GOLD * 0.9
        wc = np.array([1.0, 0.64, 0.26], np.float32)
        over(img, np.broadcast_to(wc * flick, img.shape), self.win * 0.95)
        img += self.wglow[..., None] * wc * 0.30 * flick
        self.dust.draw(img, t, color=np.array([1.0, 0.78, 0.45], np.float32), opacity=0.7)
        # reflection pool
        top = img[G - (H - G):G][::-1].copy()
        rows = top.shape[0]
        yy = np.arange(rows, dtype=np.float32)
        mapx = (np.arange(W, dtype=np.float32)[None, :]
                + 3.0 * np.sin(yy[:, None] * 0.09 + t * 2.4) * (0.4 + yy[:, None] / rows))
        mapy = np.repeat(yy[:, None], W, axis=1)
        refl = cv2.remap(top, mapx, mapy.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        refl = cv2.GaussianBlur(refl, (0, 0), 2.2)
        fade = (np.linspace(0.45, 0.05, rows, dtype=np.float32) ** 1.2)[:, None, None]
        water = np.array([0.01, 0.012, 0.02], np.float32)
        img[G:] = water + refl * fade
        img[G:G + 2] += np.array([0.10, 0.07, 0.03], np.float32)
        return zoom(np.clip(img, 0, 1), 1.02 + 0.05 * t / self.dur, W * 0.5, G - 300)


def lantern_sprite(scale=1.0):
    """Hanging mosque lantern (fanous) sprite: rgb, alpha, light mask."""
    k = 2
    w, h = 320, 760
    A = np.zeros((h * k, w * k), np.uint8)   # metal (opaque)
    L = np.zeros_like(A)                     # glass (lit)
    cx = w // 2

    def poly(c, pts, v=255):
        cv2.fillPoly(c, [np.round(np.asarray(pts) * k).astype(np.int32)], v, cv2.LINE_AA)

    def line(c, p0, p1, th, v=255):
        cv2.line(c, (int(p0[0] * k), int(p0[1] * k)), (int(p1[0] * k), int(p1[1] * k)), v, int(th * k), cv2.LINE_AA)

    line(A, (cx, 0), (cx, 250), 3)
    for yy in range(20, 245, 26):
        cv2.ellipse(A, (cx * k, yy * k), (5 * k, 10 * k), 0, 0, 360, 255, 2 * k, cv2.LINE_AA)
    cv2.circle(A, (cx * k, 252 * k), 9 * k, 255, 3 * k, cv2.LINE_AA)
    poly(A, onion_dome(cx, 330, 62, 72))
    poly(A, [(cx - 92, 330), (cx + 92, 330), (cx + 92, 350), (cx - 92, 350)])
    body = [(cx - 88, 350), (cx + 88, 350), (cx + 112, 455), (cx + 88, 590), (cx - 88, 590), (cx - 112, 455)]
    poly(L, body)
    # lattice
    for dx in (-88, -44, 0, 44, 88):
        line(A, (cx + dx * 1.0, 350), (cx + dx * 1.0, 590), 5)
    line(A, (cx - 112, 455), (cx + 112, 455), 5)
    for i in range(-6, 7):
        x0 = cx + i * 32
        line(A, (x0 - 60, 350), (x0 + 60, 590), 2.2)
        line(A, (x0 + 60, 350), (x0 - 60, 590), 2.2)
    poly(A, [(cx - 92, 590), (cx + 92, 590), (cx + 92, 610), (cx - 92, 610)])
    bottom = onion_dome(cx, 610, 70, 80)
    bottom[:, 1] = 610 + (610 - bottom[:, 1])
    poly(A, bottom)
    line(A, (cx, 690), (cx, 725), 3)
    cv2.circle(A, (cx * k, 732 * k), 7 * k, 255, -1, cv2.LINE_AA)
    a = cv2.resize(A, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    l = cv2.resize(L, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    l = l * (1 - a)
    if scale != 1.0:
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        l = cv2.resize(l, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return a, l


class LanternScene:
    """Cahaya lampu masjid: tanglung tergantung & bokeh keemasan."""

    def __init__(self, seed=31, dur=3.0):
        self.dur = dur
        bg = np.zeros((H, W, 3), np.float32) + np.array([0.020, 0.014, 0.010], np.float32)
        bg += radial(W * 0.5, H * 0.45, 900)[..., None] * np.array([0.16, 0.09, 0.035], np.float32)
        self.bg = bg
        rng = np.random.default_rng(seed)
        n = 46
        self.bx = rng.uniform(-80, W + 80, n)
        self.by = rng.uniform(0, H, n)
        self.br = rng.uniform(14, 85, n)
        self.bv = rng.uniform(-18, -4, n)
        self.bo = rng.uniform(0.05, 0.22, n)
        self.bc = [np.array([1.0, rng.uniform(0.62, 0.82), rng.uniform(0.3, 0.5)], np.float32) for _ in range(n)]
        self.discs = {}
        # lanterns: (x, y_top, scale, blur, phase, brightness)
        self.lanterns = []
        for (x, y, s, b, ph, br) in ((300, -40, 0.62, 6, 0.0, 0.55), (820, -10, 0.72, 4, 1.7, 0.65),
                                     (560, 60, 1.25, 0, 0.9, 1.0)):
            a, l = lantern_sprite(s)
            if b:
                a = cv2.GaussianBlur(a, (0, 0), b)
                l = cv2.GaussianBlur(l, (0, 0), b)
            pad = int(260 * s)
            a = cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            l = cv2.copyMakeBorder(l, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
            g = cv2.GaussianBlur(l, (0, 0), 70 * s) * 3.0 + cv2.GaussianBlur(l, (0, 0), 18 * s) * 0.8
            self.lanterns.append(dict(x=x, y=y, s=s, ph=ph, br=br, a=a, l=l, g=g, pad=pad))
        self.dust = Particles(60, seed + 2, speed=(-8, -20), size=(1.0, 2.4))

    def render(self, t):
        img = self.bg.copy()
        for i in range(len(self.bx)):
            r = int(self.br[i] // 4 * 4 + 4)
            if r not in self.discs:
                self.discs[r] = soft_disc(r)
            d = self.discs[r]
            x = self.bx[i] + 10 * math.sin(t * 0.4 + i)
            y = (self.by[i] + self.bv[i] * t) % (H + 200) - 100
            paste(img, np.broadcast_to(self.bc[i], d.shape + (3,)), d * self.bo[i],
                  int(x - d.shape[1] / 2), int(y - d.shape[0] / 2), additive=True)
        for L in self.lanterns:
            ang = 1.6 * math.sin(t * 1.1 + L["ph"])
            a, l, g = L["a"], L["l"], L["g"]
            hh, ww = a.shape
            piv = (ww / 2, L["pad"])
            M = cv2.getRotationMatrix2D(piv, ang, 1.0)
            ra = cv2.warpAffine(a, M, (ww, hh))
            rl = cv2.warpAffine(l, M, (ww, hh))
            rg = cv2.warpAffine(g, M, (ww, hh))
            x0, y0 = int(L["x"] - ww / 2), int(L["y"] - L["pad"])
            fl = L["br"] * (1 + 0.05 * math.sin(t * 9 + L["ph"] * 3) + 0.03 * math.sin(t * 15.7))
            paste(img, np.broadcast_to(AMBER, rg.shape + (3,)), rg * 0.22 * fl, x0, y0, additive=True)
            glass = np.dstack([rl * 0 + 1.0, rl * 0 + 0.80, rl * 0 + 0.48])
            paste(img, glass * fl, rl, x0, y0)
            metal = np.dstack([ra * 0 + 0.20, ra * 0 + 0.14, ra * 0 + 0.07])
            paste(img, metal * L["br"], ra, x0, y0)
        self.dust.draw(img, t, opacity=0.8)
        return zoom(np.clip(img, 0, 1), 1.0 + 0.045 * t / self.dur, W * 0.5, H * 0.4)


# ------------------------------------------------------------- typography
def text_mask(text, fnt, tracking=0):
    """Render text to a float alpha mask; returns mask and per-letter x offsets."""
    letters = []
    x = 0
    asc, desc = fnt.getmetrics()
    for ch in text:
        bbox = fnt.getbbox(ch)
        adv = fnt.getlength(ch)
        letters.append((ch, x, adv))
        x += adv + tracking
    width = int(x - tracking + 4)
    img = Image.new("L", (max(width, 1), asc + desc + 8), 0)
    d = ImageDraw.Draw(img)
    for ch, lx, _ in letters:
        d.text((lx + 2, 4), ch, font=fnt, fill=255)
    return np.asarray(img, np.float32) / 255, letters


def letter_sprites(text, fnt):
    asc, desc = fnt.getmetrics()
    out = []
    for ch in text:
        adv = fnt.getlength(ch)
        if ch == " ":
            out.append((None, adv))
            continue
        im = Image.new("L", (int(adv) + 12, asc + desc + 12), 0)
        ImageDraw.Draw(im).text((6, 6), ch, font=fnt, fill=255)
        out.append((np.asarray(im, np.float32) / 255, adv))
    return out


def gold_fill(mask_h, mask_w):
    y = np.linspace(0, 1, mask_h, dtype=np.float32)[:, None]
    stops = [(0.0, GOLD_LIGHT), (0.45, np.array([0.93, 0.80, 0.42], np.float32)),
             (0.62, GOLD), (1.0, GOLD_DARK)]
    col = np.zeros((mask_h, 1, 3), np.float32)
    for c in range(3):
        col[:, 0, c] = np.interp(y[:, 0], [s[0] for s in stops], [s[1][c] for s in stops])
    return np.broadcast_to(col, (mask_h, mask_w, 3)).copy()


def draw_tracked(img, sprites, cx, y, tracking, color, opacity=1.0, blur=0.0, stagger=None,
                 gold=False, shine=None, glow=0.0):
    """Draw letter sprites centred at cx with tracking; optional per-letter alpha list."""
    total = sum(adv for _, adv in sprites) + tracking * (len(sprites) - 1)
    hgt = max(s.shape[0] for s, _ in sprites if s is not None)
    lay = np.zeros((hgt, int(total) + 40), np.float32)
    x = 20.0
    for i, (sp, adv) in enumerate(sprites):
        if sp is not None:
            a = opacity * (stagger[i] if stagger is not None else 1.0)
            if a > 0.002:
                xi = int(round(x)) - 6
                h_, w_ = sp.shape
                lay[:h_, xi:xi + w_] = np.maximum(lay[:h_, xi:xi + w_], sp * a)
        x += adv + tracking
    if blur > 0.3:
        lay = cv2.GaussianBlur(lay, (0, 0), blur)
    if gold:
        rgb = gold_fill(*lay.shape)
    else:
        rgb = np.broadcast_to(color, lay.shape + (3,)).copy()
    if shine is not None:
        hh, ww = lay.shape
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        band = np.exp(-(((xx + yy * 0.6) - shine * (ww + hh)) / 38.0) ** 2)
        rgb = rgb + band[..., None] * 0.75
    x0 = int(cx - lay.shape[1] / 2)
    if glow > 0:
        g = cv2.GaussianBlur(lay, (0, 0), 18) * glow
        paste(img, np.broadcast_to(GOLD, g.shape + (3,)), g, x0, int(y), additive=True)
    shadow = cv2.GaussianBlur(lay, (0, 0), 6) * 0.7
    paste(img, np.zeros(lay.shape + (3,), np.float32), shadow, x0 + 2, int(y) + 5)
    paste(img, np.clip(rgb, 0, 1), lay, x0, int(y))
    return lay.shape


def eight_point_star(img, cx, cy, r, color, alpha=1.0, thick=2.0, fill=False):
    k = 4
    s = int(r * 2 + 12)
    can = np.zeros((s * k, s * k), np.uint8)
    c = s * k / 2
    for rot in (0, math.pi / 4):
        pts = [(c + r * k * math.cos(rot + i * math.pi / 2 + math.pi / 4),
                c + r * k * math.sin(rot + i * math.pi / 2 + math.pi / 4)) for i in range(4)]
        pts = np.round(np.array(pts)).astype(np.int32)
        if fill:
            cv2.fillPoly(can, [pts], 255, cv2.LINE_AA)
        else:
            cv2.polylines(can, [pts], True, 255, int(thick * k), cv2.LINE_AA)
    m = cv2.resize(can, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    paste(img, np.broadcast_to(color, m.shape + (3,)), m * alpha, int(cx - s / 2), int(cy - s / 2))


def gold_line(img, cx, y, half, prog, alpha=1.0, thick=2):
    """Horizontal gold hairline growing from centre (prog 0..1), fading at ends."""
    L = int(half * prog)
    if L < 2:
        return
    xs = np.arange(-L, L, dtype=np.float32)
    fade = (1 - (np.abs(xs) / max(half, 1)) ** 2).clip(0, 1)
    a = np.repeat(fade[None, :], thick, axis=0) * alpha
    paste(img, np.broadcast_to(GOLD, a.shape + (3,)), a.astype(np.float32), int(cx - L), int(y))


def crescent_icon(img, cx, cy, r, alpha):
    k = 4
    s = int(r * 3)
    can = np.zeros((s * k, s * k), np.uint8)
    c = s * k // 2
    cv2.circle(can, (c, c), int(r * k), 255, -1, cv2.LINE_AA)
    cv2.circle(can, (int(c + r * 0.42 * k), int(c - r * 0.18 * k)), int(r * 0.86 * k), 0, -1, cv2.LINE_AA)
    m = cv2.resize(can, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    g = cv2.GaussianBlur(m, (0, 0), r * 0.5)
    paste(img, np.broadcast_to(GOLD, m.shape + (3,)), g * alpha * 0.8, int(cx - s / 2), int(cy - s / 2), additive=True)
    paste(img, gold_fill(*m.shape), m * alpha, int(cx - s / 2), int(cy - s / 2))


class Title:
    """Opening title: TAZKIRAH / MALAM JUMAAT."""

    def __init__(self, dur=5.6):
        self.dur = dur
        self.bg = MosqueScene(seed=41, dur=dur)
        self.top = letter_sprites("TAZKIRAH", font("cinzel-700.ttf", 136))
        self.bot = letter_sprites("MALAM JUMAAT", font("cinzel-600.ttf", 84))
        self.dust = Particles(140, 5, speed=(-10, -30))
        self.vig = vignette_mask(0.55)

    def render(self, t):
        bgv = cv2.GaussianBlur(self.bg.render(t), (0, 0), 7)
        bgv *= 0.34 * ease(ramp(t, 0.0, 1.6))
        img = bgv
        img *= self.vig[..., None]
        self.dust.draw(img, t, opacity=ease(ramp(t, 0.1, 1.2)))
        cy = H * 0.44
        # hairlines + star ornaments
        lp = ease_out(ramp(t, 0.7, 2.0))
        gold_line(img, W / 2, cy - 150, 330, lp, alpha=0.85)
        gold_line(img, W / 2, cy + 175, 330, lp, alpha=0.85)
        sa = ease(ramp(t, 1.4, 2.2))
        if sa > 0:
            eight_point_star(img, W / 2, cy + 176, 11, GOLD, alpha=sa, thick=1.6)
            crescent_icon(img, W / 2, cy - 225, 26, sa)
        # TAZKIRAH: tracking-in with blur-to-sharp, staggered letters
        p = ease_out(ramp(t, 1.0, 2.7))
        stag = [ease(ramp(t, 1.0 + i * 0.07, 1.7 + i * 0.07)) for i in range(len(self.top))]
        draw_tracked(img, self.top, W / 2, cy - 120, 70 * (1 - p) + 14, IVORY, opacity=1.0,
                     blur=14 * (1 - p), stagger=stag)
        # MALAM JUMAAT: rise + fade, gold gradient, shine sweep
        q = ease_out(ramp(t, 1.9, 3.0))
        if q > 0:
            shine = ramp(t, 3.0, 4.0) if 3.0 < t < 4.0 else None
            draw_tracked(img, self.bot, W / 2, cy + 50 + 26 * (1 - q), 10, GOLD, opacity=q,
                         gold=True, shine=shine, glow=0.35 * q)
        s = 1.0 + 0.03 * t / self.dur
        return np.clip(zoom(img, s, W / 2, cy), 0, 1)


class Closing:
    """Closing: optional quote, then programme identity."""

    def __init__(self, dur=7.5, quote=None):
        self.dur = dur
        self.sky = SkyScene(seed=55, dur=dur, moon=(0.80, 0.13), moon_r=60)
        self.quote = quote
        self.top = letter_sprites("TAZKIRAH", font("cinzel-700.ttf", 112))
        self.bot = letter_sprites("MALAM JUMAAT", font("cinzel-600.ttf", 70))
        self.tag = letter_sprites("SEMOGA BERMANFAAT", font("montserrat-500.ttf", 30))
        self.dust = Particles(110, 9, speed=(-8, -24))
        self.vig = vignette_mask(0.55)
        self.qlay = None
        if quote:
            self.qlay = quote_layer(quote)

    def render(self, t):
        img = self.sky.render(t) * 0.33
        img *= self.vig[..., None]
        self.dust.draw(img, t, opacity=ease(ramp(t, 0.0, 1.0)))
        if self.qlay is not None:
            q_in, q_out = 0.4, 5.6
            id0 = 6.0
        else:
            id0 = 0.6
        if self.qlay is not None:
            a = ease(ramp(t, q_in, q_in + 0.9)) * (1 - ease(ramp(t, q_out, q_out + 0.6)))
            if a > 0:
                rgb, al = self.qlay
                paste(img, rgb, al * a, int(W / 2 - al.shape[1] / 2), int(H * 0.42 - al.shape[0] / 2))
        tt = t - id0
        if tt > 0:
            cy = H * 0.43
            lp = ease_out(ramp(tt, 0.0, 1.0))
            gold_line(img, W / 2, cy - 125, 280, lp, alpha=0.85)
            gold_line(img, W / 2, cy + 150, 280, lp, alpha=0.85)
            a = ease(ramp(tt, 0.2, 1.1))
            crescent_icon(img, W / 2, cy - 195, 22, a)
            eight_point_star(img, W / 2, cy + 151, 9, GOLD, alpha=a, thick=1.5)
            p = ease_out(ramp(tt, 0.1, 1.3))
            draw_tracked(img, self.top, W / 2, cy - 100, 40 * (1 - p) + 12, IVORY, opacity=p, blur=8 * (1 - p))
            q = ease_out(ramp(tt, 0.5, 1.5))
            draw_tracked(img, self.bot, W / 2, cy + 40 + 18 * (1 - q), 9, GOLD, opacity=q, gold=True, glow=0.3 * q)
            r = ease(ramp(tt, 1.2, 2.0))
            if r > 0:
                draw_tracked(img, self.tag, W / 2, cy + 210, 9, IVORY * 0.85, opacity=r * 0.9)
        out = ease(ramp(t, self.dur - 0.9, self.dur))
        return np.clip(img * (1 - out), 0, 1)


def rich_block(text, fnt, width, lh, align_center=True):
    """Wrap LTR text where *word* is gold; returns (rgb, alpha) block."""
    toks = [(w_.strip("*"), w_.startswith("*")) for w_ in text.split()]
    space = fnt.getlength(" ")
    lines, cur, cw = [], [], 0
    for w_, g in toks:
        wl = fnt.getlength(w_)
        if cur and cw + space + wl > width:
            lines.append((cur, cw))
            cur, cw = [], 0
        cw += (space if cur else 0) + wl
        cur.append((w_, g, wl))
    if cur:
        lines.append((cur, cw))
    hgt = lh * len(lines) + 20
    m = Image.new("L", (width + 40, hgt), 0)
    gm = Image.new("L", m.size, 0)
    dm, dg = ImageDraw.Draw(m), ImageDraw.Draw(gm)
    for i, (ln, lw) in enumerate(lines):
        x = (m.size[0] - lw) / 2 if align_center else 20
        for w_, g, wl in ln:
            dm.text((x, 6 + i * lh), w_, font=fnt, fill=255)
            if g:
                dg.text((x, 6 + i * lh), w_, font=fnt, fill=255)
            x += wl + space
    a = np.asarray(m, np.float32) / 255
    g = np.asarray(gm, np.float32) / 255
    gold = np.concatenate([gold_fill(lh, a.shape[1])] * (len(lines) + 1), axis=0)[: a.shape[0]]
    rgb = IVORY[None, None, :] * (1 - g[..., None]) + gold * g[..., None]
    return rgb.astype(np.float32), a


def quote_layer(text, width=860):
    """Quote block for the closing card: gold quote mark + wrapped text."""
    f = font("cormorant-garamond-600.ttf", 70)
    rgb, a = rich_block(text, f, width, 86)
    qf = font("cormorant-garamond-700.ttf", 170)
    im = Image.new("L", (a.shape[1], 150), 0)
    ImageDraw.Draw(im).text((a.shape[1] / 2, 30), "\u201C", font=qf, fill=255, anchor="mt")
    qa = np.asarray(im, np.float32) / 255
    return (np.concatenate([gold_fill(150, a.shape[1]), rgb], 0),
            np.concatenate([qa, a], 0))


class AyatCard:
    """Full-screen Quran verse card shown over a blurred, darkened speaker shot."""

    def __init__(self, arabic, meaning, ref):
        fa = font("amiri-arabic-700.ttf", 58)
        words = arabic.split()
        L = lambda t: fa.getlength(t, direction="rtl", language="ar")
        nlines = int(-(-L(arabic) // 860))
        target = L(arabic) / nlines * 1.04
        lines, cur = [], []
        for w_ in words:
            trial = " ".join(cur + [w_])
            if cur and (L(trial) > 900 or (L(trial) > target and len(lines) < nlines - 1)):
                lines.append(" ".join(cur))
                cur = [w_]
            else:
                cur.append(w_)
        lines.append(" ".join(cur))
        lh = 128
        self.ar_lines = []
        for ln in lines:
            im = Image.new("L", (980, lh + 40), 0)
            ImageDraw.Draw(im).text((490, (lh + 40) / 2), ln, font=fa, fill=255, anchor="mm",
                                    direction="rtl", language="ar")
            self.ar_lines.append(np.asarray(im, np.float32) / 255)
        self.lh = lh
        self.ref = letter_sprites(ref, font("cinzel-600.ttf", 32))
        self.mean_rgb, self.mean_a = rich_block(meaning, font("cormorant-garamond-600.ttf", 42), 820, 52)
        self.lbl = letter_sprites("MAKSUDNYA", font("montserrat-500.ttf", 22))

    def render(self, base, t, dur):
        fade = ease(ramp(t, 0, 0.6)) * (1 - ease(ramp(t, dur - 0.6, dur)))
        if fade <= 0:
            return base
        bg = cv2.GaussianBlur(cv2.resize(base, (W // 4, H // 4)), (0, 0), 6)
        bg = cv2.resize(bg, (W, H)) * 0.22 + np.array([0.008, 0.007, 0.006], np.float32)
        img = bg.copy()
        n = len(self.ar_lines)
        block = 84 + n * self.lh + 90 + self.mean_a.shape[0]
        y = int(max(300, 790 - block / 2))
        # frame
        x0, x1, y0, y1 = 70, W - 70, y - 70, y + block + 40
        for yy in (y0, y1):
            img[yy:yy + 2, x0:x1] = img[yy:yy + 2, x0:x1] * 0.3 + GOLD * 0.7
        for xx in (x0, x1):
            img[y0:y1, xx:xx + 2] = img[y0:y1, xx:xx + 2] * 0.3 + GOLD * 0.7
        for cx, cy in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
            eight_point_star(img, cx + 1, cy + 1, 12, GOLD, alpha=1.0, thick=1.6, fill=True)
        p = ease_out(ramp(t, 0.2, 1.0))
        draw_tracked(img, self.ref, W / 2, y + 6 * (1 - p), 6, GOLD, opacity=p, gold=True)
        yy = y + 84
        for i, ln in enumerate(self.ar_lines):
            q = ease_out(ramp(t, 0.5 + i * 0.35, 1.3 + i * 0.35))
            if q > 0:
                gl = cv2.GaussianBlur(ln, (0, 0), 10) * 0.35 * q
                paste(img, np.broadcast_to(GOLD, ln.shape + (3,)), gl, int(W / 2 - 490), int(yy - 20), additive=True)
                paste(img, np.broadcast_to(IVORY, ln.shape + (3,)), ln * q, int(W / 2 - 490), int(yy - 20 + 10 * (1 - q)))
            yy += self.lh
        r = ease(ramp(t, 0.9 + n * 0.35, 1.8 + n * 0.35))
        gold_line(img, W / 2, yy + 22, 200, r, alpha=0.8)
        eight_point_star(img, W / 2, yy + 23, 8, GOLD, alpha=r, thick=1.4)
        draw_tracked(img, self.lbl, W / 2, yy + 42, 8, GOLD_LIGHT, opacity=r * 0.9)
        paste(img, self.mean_rgb, self.mean_a, int(W / 2 - self.mean_a.shape[1] / 2), int(yy + 88), opacity=r)
        return base * (1 - fade) + img * fade


def vignette_mask(strength=0.4, h=H, w=W):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 * 0.8 + ((yy - h / 2) / (h / 2)) ** 2)
    return (1 - strength * smoothstep(0.35, 1.25, d)).astype(np.float32)


def bug_layer():
    """Small programme identity shown at the top while the speaker talks."""
    f = font("cinzel-600.ttf", 30)
    sp = letter_sprites("TAZKIRAH MALAM JUMAAT", f)
    hh = 70
    img = np.zeros((hh, W, 3), np.float32)
    shape = draw_tracked(img, sp, W / 2, 10, 5, GOLD, gold=True)
    half = shape[1] / 2
    alpha = np.zeros((hh, W), np.float32)
    # derive alpha from luminance of what was drawn (black background)
    alpha = np.clip(img.max(axis=2) / 0.6, 0, 1)
    for side in (-1, 1):
        x0 = int(W / 2 + side * (half + 14))
        xs = np.arange(0, 70)
        fade = (1 - xs / 70.0)
        for i, f_ in enumerate(fade):
            x = x0 + side * i
            alpha[33:35, x] = np.maximum(alpha[33:35, x], f_ * 0.9)
            img[33:35, x] = GOLD
    return img, alpha
