"""Attention-grabbing overlay graphics (v3): subtitles, hook, badges, info panels."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw

from gfx import (GOLD, GOLD_DARK, GOLD_LIGHT, IVORY, W, H, draw_tracked, ease, ease_out,
                 eight_point_star, font, gold_fill, letter_sprites, paste, ramp)

BLACK = np.zeros(3, np.float32)


def back_out(x, s=1.7):
    x = min(max(x, 0.0), 1.0) - 1
    return 1 + (s + 1) * x ** 3 + s * x ** 2


# ------------------------------------------------------------ primitives
def mask_from(draw_fn, size):
    im = Image.new("L", size, 0)
    draw_fn(ImageDraw.Draw(im))
    return np.asarray(im, np.float32) / 255


def rounded_rect_mask(w, h, r):
    return mask_from(lambda d: d.rounded_rectangle((0, 0, w - 1, h - 1), r, fill=255), (w, h))


def rounded_border_mask(w, h, r, th):
    return mask_from(lambda d: d.rounded_rectangle((0, 0, w - 1, h - 1), r, outline=255, width=th), (w, h))


def star_mask(r, fill=True, thick=2.0, k=4):
    s = int(r * 2 + 8)
    can = np.zeros((s * k, s * k), np.uint8)
    c = s * k / 2
    for rot in (0, math.pi / 4):
        pts = np.round(np.array([(c + r * k * math.cos(rot + i * math.pi / 2 + math.pi / 4),
                                  c + r * k * math.sin(rot + i * math.pi / 2 + math.pi / 4))
                                 for i in range(4)])).astype(np.int32)
        if fill:
            cv2.fillPoly(can, [pts], 255, cv2.LINE_AA)
        else:
            cv2.polylines(can, [pts], True, 255, int(thick * k), cv2.LINE_AA)
    return cv2.resize(can, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def put(img, rgb, a, cx, cy, opacity=1.0, scale=1.0):
    """Paste an (rgb, alpha) layer centred at (cx, cy) with optional scale."""
    if opacity <= 0.002:
        return
    if abs(scale - 1) > 1e-3:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        a = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    paste(img, rgb, a, int(cx - a.shape[1] / 2), int(cy - a.shape[0] / 2), opacity=opacity)


def compose(layers, size):
    """Stack (rgb, alpha, x, y) layers into one (rgb, alpha) of given size."""
    w, h = size
    rgb = np.zeros((h, w, 3), np.float32)
    a = np.zeros((h, w), np.float32)
    for lr, la, x, y in layers:
        hh, ww = la.shape
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + ww, w), min(y + hh, h)
        if x0 >= x1 or y0 >= y1:
            continue
        sa = la[y0 - y:y1 - y, x0 - x:x1 - x]
        sr = lr[y0 - y:y1 - y, x0 - x:x1 - x]
        rgb[y0:y1, x0:x1] = rgb[y0:y1, x0:x1] * (1 - sa[..., None]) + sr * sa[..., None]
        a[y0:y1, x0:x1] = a[y0:y1, x0:x1] + sa * (1 - a[y0:y1, x0:x1])
    # un-premultiply-ish: rgb already composited over black; keep as straight colour
    safe = np.maximum(a, 1e-4)[..., None]
    return np.clip(rgb / safe, 0, 1.2), a


def solid(colour, shape):
    return np.broadcast_to(np.asarray(colour, np.float32), shape + (3,)).copy()


def text_layer(text, fnt, colour=None, gold=False, stroke=0, stroke_col=BLACK, shadow=0.0,
               tracking=0, pad=30):
    """Single-line text as (rgb, alpha), with optional stroke, shadow and gold fill."""
    asc, desc = fnt.getmetrics()
    tw = int(fnt.getlength(text) + tracking * max(len(text) - 1, 0))
    w, h = tw + 2 * pad + 2 * stroke, asc + desc + 2 * pad + 2 * stroke

    def draw(d, sw):
        x = pad + stroke
        if tracking:
            for ch in text:
                d.text((x, pad + stroke), ch, font=fnt, fill=255, stroke_width=sw, stroke_fill=255)
                x += fnt.getlength(ch) + tracking
        else:
            d.text((x, pad + stroke), text, font=fnt, fill=255, stroke_width=sw, stroke_fill=255)

    fill = mask_from(lambda d: draw(d, 0), (w, h))
    col = gold_fill(h, w) if gold else solid(colour if colour is not None else IVORY, (h, w))
    layers = []
    if shadow:
        sh = cv2.GaussianBlur(fill if not stroke else mask_from(lambda d: draw(d, stroke), (w, h)), (0, 0), 10)
        layers.append((solid(BLACK, (h, w)), np.clip(sh * 1.6, 0, 1) * shadow, 0, 6))
    if stroke:
        st = mask_from(lambda d: draw(d, stroke), (w, h))
        layers.append((solid(stroke_col, (h, w)), st, 0, 0))
    layers.append((col, fill, 0, 0))
    return compose(layers, (w, h))


# ------------------------------------------------------------ subtitles
class SubStyle:
    """Three TikTok-friendly subtitle styles. words: list of (text, is_gold)."""

    def __init__(self, style):
        self.style = style
        if style == "A":
            self.f = font("poppins-800.ttf", 70)
        elif style == "B":
            self.f = font("montserrat-700.ttf", 54)
        else:
            self.f = font("poppins-800.ttf", 68)

    def render(self, words, active=None, maxw=840):
        f = self.f
        space = f.getlength(" ") + (14 if self.style in ("A", "C") else 4)
        lines, cur, cw = [], [], 0
        for i, (w, g) in enumerate(words):
            wl = f.getlength(w)
            if cur and cw + space + wl > maxw:
                lines.append(cur)
                cur, cw = [], 0
            cw += (space if cur else 0) + wl
            cur.append((i, w, g, wl))
        if cur:
            lines.append(cur)
        asc, desc = f.getmetrics()
        lh = int((asc + desc) * (1.12 if self.style != "B" else 1.25))
        pad = 60
        bw = int(max(sum(x[3] for x in ln) + space * (len(ln) - 1) for ln in lines)) + 2 * pad
        bh = lh * len(lines) + 2 * pad
        fill = Image.new("L", (bw, bh), 0)
        goldm = Image.new("L", (bw, bh), 0)
        strk = Image.new("L", (bw, bh), 0)
        pill = Image.new("L", (bw, bh), 0)
        dF, dG, dS, dP = (ImageDraw.Draw(x) for x in (fill, goldm, strk, pill))
        sw = 6 if self.style in ("A", "C") else 0
        for li, ln in enumerate(lines):
            tw = sum(x[3] for x in ln) + space * (len(ln) - 1)
            x = (bw - tw) / 2
            y = pad + li * lh
            for i, w, g, wl in ln:
                if self.style == "C" and i == active:
                    dP.rounded_rectangle((x - 14, y + 4, x + wl + 14, y + lh - 2), 18, fill=255)
                    dG.text((x, y), w, font=f, fill=0)
                dF.text((x, y), w, font=f, fill=255)
                if sw:
                    dS.text((x, y), w, font=f, fill=255, stroke_width=sw, stroke_fill=255)
                if g and not (self.style == "C" and i == active):
                    dG.text((x, y), w, font=f, fill=255)
                x += wl + space
        A_ = lambda im: np.asarray(im, np.float32) / 255
        fill, goldm, strk, pill = A_(fill), A_(goldm), A_(strk), A_(pill)
        gold = np.concatenate([gold_fill(lh, bw)] * (len(lines) + 2), 0)[pad - 4:pad - 4 + bh]
        if gold.shape[0] < bh:
            gold = np.concatenate([gold, gold_fill(bh - gold.shape[0], bw)], 0)
        white = solid((1.0, 0.99, 0.96), (bh, bw))
        txt_rgb = white * (1 - goldm[..., None]) + gold * goldm[..., None]
        layers = []
        if self.style == "B":
            box = rounded_rect_mask(bw - 2 * pad + 112, bh - 2 * pad + 30, 22)
            brd = rounded_border_mask(*box.shape[::-1], 22, 2)
            bx, by = pad - 56, pad - 12
            layers.append((solid((0.02, 0.018, 0.015), box.shape), box * 0.72, bx, by))
            layers.append((gold_fill(*brd.shape), brd * 0.85, bx, by))
            bar = np.ones((box.shape[0] - 30, 6), np.float32)
            layers.append((gold_fill(*bar.shape), bar, bx + 16, by + 15))
            sh = cv2.GaussianBlur(fill, (0, 0), 3) * 0.6
            layers.append((solid(BLACK, sh.shape), sh, 0, 3))
        else:
            halo = np.clip(cv2.GaussianBlur(strk, (0, 0), 14) * 1.5, 0, 0.55)
            layers.append((solid(BLACK, halo.shape), halo, 0, 8))
            layers.append((solid((0.03, 0.02, 0.01), strk.shape), strk, 0, 0))
        if self.style == "C":
            layers.append((gold_fill(bh, bw), pill, 0, 0))
            dark = fill * pill
            layers.append((txt_rgb, fill * (1 - pill), 0, 0))
            layers.append((solid((0.08, 0.05, 0.01), dark.shape), dark, 0, 0))
        else:
            layers.append((txt_rgb, fill, 0, 0))
        return compose(layers, (bw, bh))


# ------------------------------------------------------------ frame dressing
class CornerFrame:
    """Gold corner brackets with 8-point stars: a TV-style frame."""

    def __init__(self, inset=46, arm=120):
        a = np.zeros((H, W), np.float32)
        th = 3
        for (x, y, dx, dy) in ((inset, inset + 250, 1, 1), (W - inset, inset + 250, -1, 1),
                               (inset, H - inset - 170, 1, -1), (W - inset, H - inset - 170, -1, -1)):
            xs = sorted((x, x + dx * arm))
            ys = sorted((y, y + dy * arm))
            a[y - 1:y + th - 1, xs[0]:xs[1]] = 1
            a[ys[0]:ys[1], x - 1:x + th - 1] = 1
            # inner thin echo
            xs2 = sorted((x + dx * 12, x + dx * (arm - 40)))
            ys2 = sorted((y + dy * 12, y + dy * (arm - 40)))
            a[y + dy * 12, xs2[0]:xs2[1]] = 0.7
            a[ys2[0]:ys2[1], x + dx * 12] = 0.7
            st = star_mask(10)
            paste_mask(a, st, x - st.shape[1] // 2, y - st.shape[0] // 2)
        self.a = cv2.GaussianBlur(a, (0, 0), 0.6)
        self.rgb = gold_fill(H, W)

    def draw(self, img, opacity):
        paste(img, self.rgb, self.a, 0, 0, opacity=opacity)


def paste_mask(dst, m, x, y):
    h, w = m.shape
    dst[y:y + h, x:x + w] = np.maximum(dst[y:y + h, x:x + w], m)


def geometric_pattern(w, h, cell=90, thick=1.2):
    """Tessellated 8-point star line pattern (alpha mask)."""
    k = 2
    can = np.zeros((h * k, w * k), np.uint8)
    for cy in range(-cell, h + cell, cell):
        for cx in range(-cell, w + cell, cell):
            r = cell * 0.42
            for rot in (0, math.pi / 4):
                pts = np.round(np.array([((cx + r * math.cos(rot + i * math.pi / 2 + math.pi / 4)) * k,
                                          (cy + r * math.sin(rot + i * math.pi / 2 + math.pi / 4)) * k)
                                         for i in range(4)])).astype(np.int32)
                cv2.polylines(can, [pts], True, 255, int(thick * k), cv2.LINE_AA)
            cv2.circle(can, (cx * k, cy * k), int(cell * 0.14 * k), 255, int(thick * k), cv2.LINE_AA)
    return cv2.resize(can, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


class Badge:
    """Slide-in topic badge (dark glass pill, gold border, star icon)."""

    def __init__(self, text, sub=None):
        f = font("montserrat-800.ttf", 30)
        tr, ta = text_layer(text, f, colour=IVORY, tracking=3, pad=0)
        sw = 0
        if sub:
            sr, sa = text_layer(sub, font("montserrat-600.ttf", 20), gold=True, tracking=4, pad=0)
            sw = sa.shape[1]
        w = max(ta.shape[1], sw) + 120
        h = 96 if sub else 74
        box = rounded_rect_mask(w, h, h // 2)
        brd = rounded_border_mask(w, h, h // 2, 2)
        st = star_mask(16)
        layers = [(solid((0.03, 0.025, 0.02), box.shape), box * 0.78, 0, 0),
                  (gold_fill(h, w), brd, 0, 0),
                  (gold_fill(*st.shape), st, 26, h // 2 - st.shape[0] // 2)]
        if sub:
            layers.append((sr, sa, 78, 14))
            layers.append((tr, ta, 78, 42))
        else:
            layers.append((tr, ta, 78, h // 2 - ta.shape[0] // 2))
        self.rgb, self.a = compose(layers, (w, h))

    def draw(self, img, t, dur, x=60, y=300):
        p = ease_out(ramp(t, 0, 0.5))
        q = 1 - ease(ramp(t, dur - 0.4, dur))
        if p * q <= 0:
            return
        xo = int(x - 60 * (1 - p))
        paste(img, self.rgb, self.a, xo, y, opacity=p * q)


def medallion(r, label_ar=None, active=False):
    """8-point star medallion with optional Arabic label."""
    s = int(r * 2.6)
    outer = star_mask(r, fill=True)
    inner = star_mask(r * 0.86, fill=True)
    ring = np.clip(outer - pad_to(inner, outer.shape), 0, 1)
    layers = []
    glow = cv2.GaussianBlur(pad_to(outer, (s, s)), (0, 0), r * 0.35)
    if active:
        layers.append((solid(GOLD, (s, s)), np.clip(glow * 1.2, 0, 0.8), 0, 0))
    o = (s - outer.shape[0]) // 2
    fillc = gold_fill(*inner.shape) if active else solid((0.05, 0.04, 0.03), inner.shape)
    io = (s - inner.shape[0]) // 2
    layers.append((fillc, inner * (1.0 if active else 0.85), io, io))
    layers.append((gold_fill(*ring.shape), ring, o, o))
    if label_ar:
        size = int(r * 0.62)
        fa = font("amiri-arabic-700.ttf", size)
        while fa.getlength(label_ar, direction="rtl", language="ar") > r * 1.05 and size > 12:
            size -= 2
            fa = font("amiri-arabic-700.ttf", size)
        m = mask_from(lambda d: d.text((s / 2, s / 2), label_ar, font=fa, fill=255, anchor="mm",
                                        direction="rtl", language="ar"), (s, s))
        col = solid((0.10, 0.06, 0.01), (s, s)) if active else gold_fill(s, s)
        layers.append((col, m, 0, 0))
    return compose(layers, (s, s))


def pad_to(m, shape):
    out = np.zeros(shape, np.float32)
    y = (shape[0] - m.shape[0]) // 2
    x = (shape[1] - m.shape[1]) // 2
    out[y:y + m.shape[0], x:x + m.shape[1]] = m
    return out


def panel_bg(w, h, pattern=True):
    box = rounded_rect_mask(w, h, 28)
    brd = rounded_border_mask(w, h, 28, 2)
    layers = [(solid((0.025, 0.02, 0.016), box.shape), box * 0.80, 0, 0)]
    if pattern:
        pat = geometric_pattern(w, h, cell=84) * box * 0.10
        layers.append((solid(GOLD, pat.shape), pat, 0, 0))
    layers.append((gold_fill(h, w), brd * 0.9, 0, 0))
    return compose(layers, (w, h))


class FourMonths:
    """'4 Bulan Haram' panel; Rejab highlighted."""

    NAMES = [("ZULKAEDAH", "ذو القعدة"), ("ZULHIJJAH", "ذو الحجة"), ("MUHARAM", "محرم"), ("REJAB", "رجب")]

    def __init__(self):
        self.w, self.h = 960, 430
        self.bg = panel_bg(self.w, self.h)
        self.title = text_layer("4 BULAN HARAM", font("cinzel-700.ttf", 46), gold=True, tracking=4, pad=10)
        self.sub = text_layer("YANG DIMULIAKAN ALLAH", font("montserrat-600.ttf", 20), colour=IVORY,
                              tracking=6, pad=6)
        self.meds = [medallion(78, ar, active=(i == 3)) for i, (_, ar) in enumerate(self.NAMES)]
        self.lbls = [text_layer(n, font("montserrat-800.ttf", 22), gold=(i == 3), colour=IVORY,
                                tracking=2, pad=6) for i, (n, _) in enumerate(self.NAMES)]

    def draw(self, img, t, dur, cy=560):
        p = ease_out(ramp(t, 0, 0.45))
        q = 1 - ease(ramp(t, dur - 0.45, dur))
        op = p * q
        if op <= 0:
            return
        cx = W / 2
        put(img, *self.bg, cx, cy + 20 * (1 - p), opacity=op * 0.97)
        top = cy - self.h / 2
        put(img, *self.title, cx, top + 62, opacity=op)
        put(img, *self.sub, cx, top + 108, opacity=op * 0.9)
        for i in range(4):
            mx = cx - 3 * 112 + i * 224
            s = back_out(ramp(t, 0.35 + i * 0.22, 0.85 + i * 0.22))
            if s > 0.01:
                put(img, *self.meds[i], mx, top + 250, opacity=op * min(1, s), scale=max(s, 0.05))
                put(img, *self.lbls[i], mx, top + 372, opacity=op * min(1, s))


class AmalanCard:
    """One numbered practice at a time + progress dots."""

    def __init__(self, items):
        self.items = items
        self.w, self.h = 960, 300
        self.bg = panel_bg(self.w, self.h)
        self.head = text_layer("AMALAN BULAN REJAB", font("montserrat-800.ttf", 24), gold=True, tracking=6, pad=6)
        self.nums = []
        for i in range(len(items)):
            med = medallion(62, None, active=True)
            num = text_layer(f"{i + 1:02d}", font("cinzel-700.ttf", 52), colour=(0.10, 0.06, 0.01), pad=4)
            s = med[1].shape[0]
            self.nums.append(compose([(med[0], med[1], 0, 0),
                                      (num[0], num[1], s // 2 - num[1].shape[1] // 2,
                                       s // 2 - num[1].shape[0] // 2 + 4)], (s, s)))
        f = font("poppins-700.ttf", 46)
        self.txt = []
        for it in items:
            words, lines, cur = it.split(), [], ""
            for w_ in words:
                tr = (cur + " " + w_).strip()
                if f.getlength(tr) > 600 and cur:
                    lines.append(cur)
                    cur = w_
                else:
                    cur = tr
            lines.append(cur)
            ls = [text_layer(l, f, colour=IVORY, pad=4) for l in lines]
            hh = sum(x[1].shape[0] for x in ls)
            ww = max(x[1].shape[1] for x in ls)
            lay, y = [], 0
            for r, a in ls:
                lay.append((r, a, 0, y))
                y += a.shape[0]
            self.txt.append(compose(lay, (ww, hh)))

    def draw(self, img, idx, t_item, t_card, dur, cy=470):
        p = ease_out(ramp(t_card, 0, 0.45))
        q = 1 - ease(ramp(t_card, dur - 0.45, dur))
        op = p * q
        if op <= 0:
            return
        cx = W / 2
        put(img, *self.bg, cx, cy, opacity=op * 0.97)
        top = cy - self.h / 2
        put(img, *self.head, cx, top + 40, opacity=op)
        s = back_out(ramp(t_item, 0, 0.45))
        put(img, *self.nums[idx], 175, cy + 22, opacity=op * min(1, s), scale=max(0.05, s))
        r, a = self.txt[idx]
        xo = int(290 + 40 * (1 - ease_out(ramp(t_item, 0, 0.4))))
        paste(img, r, a, xo, int(cy + 22 - a.shape[0] / 2), opacity=op * ease(ramp(t_item, 0.05, 0.4)))
        n = len(self.items)
        for i in range(n):
            dx = cx - (n - 1) * 17 + i * 34
            col = GOLD if i <= idx else np.array([0.35, 0.30, 0.22], np.float32)
            d = star_mask(7)
            paste(img, solid(col, d.shape), d, int(dx - d.shape[1] / 2), int(top + self.h - 34), opacity=op)


class Timeline:
    """Rejab -> Syaaban -> Ramadan journey graphic."""

    STEPS = [("REJAB", "رجب", "Permulaan perubahan"), ("SYAABAN", "شعبان", "Pengukuhan amalan"),
             ("RAMADAN", "رمضان", "Kemuncak ibadah")]

    def __init__(self):
        self.w, self.h = 980, 400
        self.bg = panel_bg(self.w, self.h)
        self.meds = [medallion(70, ar, active=(i == 2)) for i, (_, ar, _) in enumerate(self.STEPS)]
        self.names = [text_layer(n, font("cinzel-700.ttf", 34), gold=True, tracking=2, pad=6) for n, _, _ in self.STEPS]
        self.descs = [text_layer(d, font("montserrat-600.ttf", 26), colour=IVORY, pad=6) for _, _, d in self.STEPS]

    def draw(self, img, t, dur, reveal_times, cy=520):
        p = ease_out(ramp(t, 0, 0.45))
        q = 1 - ease(ramp(t, dur - 0.45, dur))
        op = p * q
        if op <= 0:
            return
        cx = W / 2
        put(img, *self.bg, cx, cy, opacity=op * 0.97)
        top = cy - self.h / 2
        xs = [cx - 310, cx, cx + 310]
        my = top + 140
        for i in range(2):
            lp = ease_out(ramp(t, reveal_times[i + 1] - 0.5, reveal_times[i + 1]))
            if lp > 0:
                x0, x1 = xs[i] + 80, xs[i] + 80 + (xs[i + 1] - xs[i] - 160) * lp
                img[int(my) - 1:int(my) + 2, int(x0):int(x1)] = img[int(my) - 1:int(my) + 2, int(x0):int(x1)] * 0.2 + GOLD * 0.8
                if lp > 0.95:
                    ar = star_mask(6)
                    paste(img, solid(GOLD, ar.shape), ar, int(x1 - 6), int(my - ar.shape[0] / 2), opacity=op)
        for i in range(3):
            s = back_out(ramp(t, reveal_times[i], reveal_times[i] + 0.5))
            if s > 0.01:
                put(img, *self.meds[i], xs[i], my, opacity=op * min(1, s), scale=max(0.05, s))
                put(img, *self.names[i], xs[i], top + 262, opacity=op * min(1, s))
                put(img, *self.descs[i], xs[i], top + 310, opacity=op * min(1, s))


class Hook:
    """Cold-open kinetic title over the speaker."""

    def __init__(self):
        self.badge = Badge("MENJELANG BULAN REJAB")
        f_big = font("poppins-900.ttf", 128) if False else font("poppins-800.ttf", 132)
        self.words = [text_layer("APAKAH", f_big, colour=IVORY, stroke=0, shadow=0.9, pad=30),
                      text_layer("PERSEDIAAN", font("poppins-800.ttf", 150), gold=True, shadow=0.9, pad=30),
                      text_layer("KITA?", f_big, colour=IVORY, shadow=0.9, pad=30)]
        yy = np.arange(H, dtype=np.float32)
        self.shade = (1 - 0.75 * np.clip(1 - (yy - 150) / 900, 0, 1) ** 1.3)[:, None, None]

    def draw(self, img, t, word_times):
        img *= self.shade
        self.badge.draw(img, t, 99, x=int(W / 2 - self.badge.a.shape[1] / 2), y=300)
        ys = [480, 632, 790]
        for i, (r, a) in enumerate(self.words):
            s = back_out(ramp(t, word_times[i], word_times[i] + 0.35), 2.2)
            if s > 0.01:
                put(img, r, a, W / 2, ys[i], opacity=min(1, s * 1.4), scale=0.6 + 0.4 * s)


def cover(speaker_img):
    """TikTok cover / thumbnail."""
    img = speaker_img.copy()
    yy = np.arange(H, dtype=np.float32)
    img *= (1 - 0.78 * np.clip(1 - (yy - 120) / 1000, 0, 1) ** 1.2)[:, None, None]
    img *= (1 - 0.6 * np.clip((yy - 1450) / 470, 0, 1) ** 1.5)[:, None, None]
    from gfx import crescent_icon, gold_line
    crescent_icon(img, W / 2, 300, 34, 1.0)
    b = Badge("TAZKIRAH MALAM JUMAAT")
    paste(img, b.rgb, b.a, int(W / 2 - b.a.shape[1] / 2), 380)
    put(img, *text_layer("PERSEDIAAN", font("poppins-800.ttf", 150), gold=True, shadow=0.9, pad=30), W / 2, 600)
    put(img, *text_layer("MENYAMBUT", font("poppins-800.ttf", 104), colour=IVORY, shadow=0.9, pad=30), W / 2, 745)
    put(img, *text_layer("BULAN REJAB", font("poppins-800.ttf", 124), colour=IVORY, shadow=0.9, pad=30), W / 2, 870)
    gold_line(img, W / 2, 960, 300, 1.0, alpha=0.9)
    eight_point_star(img, W / 2, 961, 10, GOLD, alpha=1.0, thick=1.6)
    put(img, *text_layer("4 AMALAN YANG BOLEH KITA LAKUKAN", font("montserrat-700.ttf", 30), colour=IVORY,
                         tracking=3, shadow=0.8, pad=10), W / 2, 1010)
    return img
