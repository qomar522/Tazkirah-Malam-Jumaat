"""Build the final "Tazkirah Malam Jumaat" 9:16 cinematic edit.

usage: python3 build.py SRC_DIR WORK_DIR OUT.mp4 [subtitles.json]

SRC_DIR holds c1.mp4..c4.mp4 (the four original clips in recording order).
Nothing about the speaker's face is altered: only trimming, framing (crop /
scale), a global colour grade, vignette and film grain are applied.
"""
import json
import math
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

import audio as A
import gfx
import gfx2

W, H, FPS = gfx.W, gfx.H, gfx.FPS
SW, SH = 464, 824                      # common source frame after crop
HEAD, TAIL = 0.6, 0.6                  # freeze-frame handles on the talk
OPEN_DUR, XF = 5.6, 0.8
CLOSE_DUR_PLAIN, CLOSE_DUR_QUOTE = 7.5, 11.0
AYAT = dict(clip=2, start=4.3, end=12.9, ref="SURAH AT-TAUBAH : 36",
            meaning="\u201CSesungguhnya bilangan bulan di sisi Allah ialah dua belas bulan dalam "
                    "ketetapan Allah semasa Dia menciptakan langit dan bumi, di antaranya *empat* "
                    "*bulan* *haram.* Itulah agama yang lurus, maka janganlah kamu menzalimi diri "
                    "kamu dalam bulan-bulan itu.\u201D")
HOOK = dict(clip=1, start=13.70, end=18.85, words=[0.05, 0.50, 1.15])  # "apakah persediaan kita ..."
HOOK_XF = 0.5
# overlays, in source-clip seconds
OVERLAYS = [
    dict(kind="badge", clip=1, start=0.3, end=4.9, text="BULAN REJAB", sub="TAZKIRAH MALAM JUMAAT"),
    dict(kind="months", clip=1, start=5.55, end=11.15),
    dict(kind="badge", clip=2, start=13.0, end=19.0, text="KELEBIHAN BULAN REJAB", sub="SURAH AT-TAUBAH : 36"),
    dict(kind="amalan", clip=3, start=3.6, end=13.75, items=[3.93, 5.81, 8.53, 11.40]),
    dict(kind="badge", clip=4, start=2.45, end=5.7, text="INGATLAH", sub="PESANAN"),
    dict(kind="timeline", clip=4, start=5.8, end=14.1, reveal=[6.06, 8.88, 11.33]),
    dict(kind="badge", clip=4, start=14.2, end=23.9, text="DOA PENUTUP", sub="SEMOGA DIPERKENANKAN"),
]
AMALAN = ["Menjaga solat lima waktu", "Memperbanyakkan istighfar dan selawat",
          "Membaca serta mentadabbur al-Quran", "Puasa sunat Isnin dan Khamis"]
FACE = (278, 424)                      # framing target for close-ups (source px)

# Edit decision list (source-clip seconds). Cuts remove over-long pauses and
# dead air at clip heads/tails only. Each tuple: clip, in, out, framing changes.
SEGS = [
    (1, 0.000, 11.200, [("wide", 0.000)]),
    (1, 11.467, 18.833, [("close", 11.467)]),
    (1, 19.233, 19.967, [("wide", 19.233)]),
    (2, 1.433, 20.433, [("wide", 1.433), ("close", 9.533)]),
    (3, 0.667, 15.067, [("wide", 0.667), ("close", 8.200)]),
    (4, 0.867, 24.067, [("wide", 0.867), ("close", 13.900), ("wide", 20.033)]),
]
BROLL = ["mosque", "lantern", "sky"]   # one cutaway over each clip junction


def fr(x):
    return round(x * FPS) / FPS


def run(cmd):
    print("+", " ".join(cmd[:8]), "...", flush=True)
    subprocess.run(cmd, check=True)


# ------------------------------------------------------------- timeline
def build_timeline():
    segs, t = [], HEAD
    for clip, a, b, fram in SEGS:
        a, b = fr(a), fr(b)
        segs.append(dict(clip=clip, a=a, b=b, t0=t, t1=t + (b - a),
                         fram=[(m, fr(s)) for m, s in fram]))
        t += b - a
    sp_dur = t + TAIL
    shots = []
    for s in segs:
        for i, (mode, src) in enumerate(s["fram"]):
            end_src = s["fram"][i + 1][1] if i + 1 < len(s["fram"]) else s["b"]
            shots.append(dict(mode=mode, t0=s["t0"] + src - s["a"], t1=s["t0"] + end_src - s["a"]))
    shots[0]["t0"] = 0.0
    shots[-1]["t1"] = sp_dur
    junctions = [s["t0"] for i, s in enumerate(segs) if i and s["clip"] != segs[i - 1]["clip"]]
    broll = [dict(scene=BROLL[i % len(BROLL)], t0=j - 1.3, t1=j + 1.5) for i, j in enumerate(junctions)]
    return segs, shots, broll, sp_dur


def src_to_speaker(segs, clip, t):
    for s in segs:
        if s["clip"] == clip and s["a"] - 0.05 <= t <= s["b"] + 0.05:
            return s["t0"] + min(max(t, s["a"]), s["b"]) - s["a"]
    # time falls in a removed pause: snap to the following segment
    nxt = [s for s in segs if s["clip"] == clip and s["a"] > t]
    return nxt[0]["t0"] if nxt else None


# ------------------------------------------------------------- stage 1
def prepare(src, work, segs):
    grade = open(os.path.join(os.path.dirname(__file__), "grade.txt")).read().strip()
    inputs, fc, cat = [], [], ""
    clips = sorted({s["clip"] for s in segs})
    for c in clips:
        inputs += ["-i", os.path.join(src, f"c{c}.mp4")]
    for i, s in enumerate(segs):
        k = clips.index(s["clip"])
        d = s["b"] - s["a"]
        fc.append(f"[{k}:v]trim={s['a']}:{s['b']},setpts=PTS-STARTPTS,fps={FPS},"
                  f"crop={SW}:{SH}:(iw-{SW})/2:(ih-{SH})/2,setsar=1[v{i}]")
        fc.append(f"[{k}:a]atrim={s['a']}:{s['b']},asetpts=PTS-STARTPTS,aresample=48000,"
                  f"afade=t=in:d=0.015,afade=t=out:st={d - 0.015:.3f}:d=0.015[a{i}]")
        cat += f"[v{i}][a{i}]"
    fc.append(f"{cat}concat=n={len(segs)}:v=1:a=1[cv][ca]")
    fc.append(f"[cv]{grade},tpad=start_duration={HEAD}:start_mode=clone:"
              f"stop_duration={TAIL}:stop_mode=clone[vo]")
    ms = int(HEAD * 1000)
    fc.append(f"[ca]adelay={ms}|{ms},apad=pad_dur={TAIL}[ao]")
    run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", ";".join(fc),
         "-map", "[vo]", "-c:v", "libx264", "-crf", "8", "-preset", "medium", "-pix_fmt", "yuv444p",
         os.path.join(work, "speaker_native.mp4"),
         "-map", "[ao]", "-c:a", "pcm_s16le", "-ac", "2", os.path.join(work, "voice_raw.wav")])
    # Voice clean-up: rumble cut, gentle denoise, de-mud, presence, compression.
    chain = ("highpass=f=75,afftdn=nf=-32:nr=8:tn=1,"
             "equalizer=f=250:t=q:w=1.2:g=-2.5,equalizer=f=3200:t=q:w=1.0:g=2,"
             "equalizer=f=9500:t=q:w=1.0:g=1,"
             "acompressor=threshold=-22dB:ratio=3:attack=8:release=120:makeup=2,"
             "loudnorm=I=-16:TP=-2:LRA=9,aresample=48000")
    run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(work, "voice_raw.wav"), "-af", chain,
         "-ac", "2", "-c:a", "pcm_f32le", os.path.join(work, "voice.wav")])


# ------------------------------------------------------------- subtitles
WORD_RE = re.compile(r"\*([^*]+)\*")


class Subs:
    """Phrase subtitles in style 2A (Poppins ExtraBold, gold keywords, pop-in)."""

    def __init__(self, cues, segs, t_offset):
        self.style = gfx2.SubStyle("A")
        self.items = []
        for c in cues:
            a = src_to_speaker(segs, c["clip"], c["start"])
            b = src_to_speaker(segs, c["clip"], c["end"])
            if a is None or b is None:
                continue
            words = [(w.strip("*"), w.startswith("*")) for w in c["text"].split()]
            self.items.append((a + t_offset, b + t_offset, self.style.render(words)))

    def draw(self, img, t):
        for a, b, (rgb, al) in self.items:
            if a - 0.01 <= t <= b:
                s = gfx2.back_out(gfx.ramp(t, a, a + 0.22), 1.4)
                fo = 1 - gfx.ease(gfx.ramp(t, b - 0.10, b))
                op = min(1.0, gfx.ramp(t, a, a + 0.12)) * fo
                sc = 0.86 + 0.14 * s
                gfx2.put(img, rgb, al, W * 0.48, 1585 - al.shape[0] / 2, opacity=op, scale=sc)


# ------------------------------------------------------------- stage 2
class SpeakerReader:
    def __init__(self, path, seek=0.0):
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{seek:.3f}", "-i", path, "-f", "rawvideo",
                                   "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
        self.idx, self.last = -1, None

    def get(self, i):
        while self.idx < i:
            buf = self.p.stdout.read(SW * SH * 3)
            if len(buf) < SW * SH * 3:
                break
            self.last = np.frombuffer(buf, np.uint8).reshape(SH, SW, 3)
            self.idx += 1
        return self.last


def frame_speaker(src, t, shots, vig, grain):
    shot = next((s for s in shots if s["t0"] <= t < s["t1"]), shots[-1])
    u = (t - shot["t0"]) / max(shot["t1"] - shot["t0"], 1e-3)
    if shot["mode"] == "close":
        z = 1.30 + 0.03 * u
        cx, cy = FACE
    else:
        z = 1.0 + 0.035 * u
        cx = SW / 2 + (FACE[0] - SW / 2) * (z - 1) * 4
        cy = SH / 2 + (FACE[1] - 60 - SH / 2) * (z - 1) * 4
    S = max(W / SW, H / SH) * z
    hw, hh = W / S / 2, H / S / 2
    cx = min(max(cx, hw), SW - hw)
    cy = min(max(cy, hh), SH - hh)
    M = np.array([[S, 0, W / 2 - S * cx], [0, S, H / 2 - S * cy]], np.float32)
    img = cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    img = img.astype(np.float32) / 255
    blur = cv2.GaussianBlur(img, (0, 0), 1.3)
    img = img + 0.30 * (img - blur)            # light global sharpening after upscale
    img *= vig[..., None]
    img += grain[int(t * FPS) % len(grain)][..., None]
    return img


def timing(segs, sp_dur, quote):
    h0 = src_to_speaker(segs, HOOK["clip"], HOOK["start"])
    h1 = src_to_speaker(segs, HOOK["clip"], HOOK["end"])
    HK = (h1 - h0) + 0.25                      # hook length
    TT0 = HK - HOOK_XF                         # title start
    T0 = TT0 + OPEN_DUR - XF                   # talk start
    TC = T0 + sp_dur - XF                      # closing start
    total = TC + (CLOSE_DUR_QUOTE if quote else CLOSE_DUR_PLAIN)
    return dict(h0=h0, h1=h1, HK=HK, TT0=TT0, T0=T0, TC=TC, total=total)


def render(work, out_video, segs, shots, broll, sp_dur, subs_path, quote):
    tm = timing(segs, sp_dur, quote)
    HK, TT0, T0, TC, total = tm["HK"], tm["TT0"], tm["T0"], tm["TC"], tm["total"]
    n_frames = int(round(total * FPS))
    title = gfx.Title(OPEN_DUR)
    closing = gfx.Closing(total - TC, quote=quote)
    scenes = {"mosque": gfx.MosqueScene(dur=3.0), "lantern": gfx.LanternScene(dur=3.0),
              "sky": gfx.SkyScene(dur=3.0)}
    vig = gfx.vignette_mask(0.42)
    rng = np.random.default_rng(0)
    grain = [cv2.GaussianBlur(rng.standard_normal((H, W)).astype(np.float32), (0, 0), 0.7) * 0.016
             for _ in range(8)]
    bug_rgb, bug_a = gfx.bug_layer()
    corner = gfx2.CornerFrame()
    hook = gfx2.Hook()
    hook_shots = [dict(mode="close", t0=0, t1=HK)]
    yy = np.arange(H, dtype=np.float32)
    top_shade = (1 - 0.55 * np.clip(1 - yy / 460, 0, 1) ** 1.6)[:, None, None]
    ayat_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ayat_ar.txt")
    ayat = None
    if os.path.exists(ayat_path):
        ayat = gfx.AyatCard(open(ayat_path, encoding="utf-8").read().strip(), AYAT["meaning"], AYAT["ref"])
        a_t0 = src_to_speaker(segs, AYAT["clip"], AYAT["start"])
        a_t1 = src_to_speaker(segs, AYAT["clip"], AYAT["end"])
    ovs = []
    for o in OVERLAYS:
        o = dict(o)
        o["t0"] = src_to_speaker(segs, o["clip"], o["start"])
        o["t1"] = src_to_speaker(segs, o["clip"], o["end"])
        if o["kind"] == "badge":
            o["obj"] = gfx2.Badge(o["text"], o.get("sub"))
        elif o["kind"] == "months":
            o["obj"] = gfx2.FourMonths()
        elif o["kind"] == "amalan":
            o["obj"] = gfx2.AmalanCard(AMALAN)
            o["it"] = [src_to_speaker(segs, o["clip"], x) for x in o["items"]]
        elif o["kind"] == "timeline":
            o["obj"] = gfx2.Timeline()
            o["rv"] = [src_to_speaker(segs, o["clip"], x) - o["t0"] for x in o["reveal"]]
        ovs.append(o)
    subs = None
    if subs_path and os.path.exists(subs_path):
        subs = Subs(json.load(open(subs_path, encoding="utf-8")), segs, T0)
    sp_path = os.path.join(work, "speaker_native.mp4")
    hook_reader = SpeakerReader(sp_path, seek=tm["h0"])
    reader = SpeakerReader(sp_path)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                            "-preset", "slow", "-crf", "14", "-pix_fmt", "yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                            out_video], stdin=subprocess.PIPE)
    step = int(os.environ.get("SAMPLE", "1"))
    for n in range(0, n_frames, step):
        t = n / FPS
        frame = None
        if t < HK:                                           # ---- cold-open hook
            hf = frame_speaker(hook_reader.get(int(round(t * FPS))), t, hook_shots, vig, grain)
            hook.draw(hf, t, HOOK["words"])
            corner.draw(hf, gfx.ease(gfx.ramp(t, 0.2, 0.9)))
            frame = hf
        if TT0 <= t < TT0 + OPEN_DUR:                        # ---- title
            tf = title.render(t - TT0)
            if frame is not None:
                a = gfx.ease(gfx.ramp(t, TT0, HK))
                frame = frame * (1 - a) + tf * a
            else:
                frame = tf
        if T0 <= t < TC + XF:                                # ---- talk
            ts = t - T0
            sp = frame_speaker(reader.get(int(round(ts * FPS))), ts, shots, vig, grain)
            in_broll = False
            for b in broll:
                if b["t0"] <= ts < b["t1"]:
                    lt = ts - b["t0"]
                    al = gfx.ease(gfx.ramp(lt, 0, 0.45)) * (1 - gfx.ease(gfx.ramp(lt, b["t1"] - b["t0"] - 0.45,
                                                                               b["t1"] - b["t0"])))
                    sp = sp * (1 - al) + scenes[b["scene"]].render(lt) * al
                    in_broll = True
            if ayat is not None and a_t0 <= ts < a_t1:
                sp = ayat.render(sp, ts - a_t0, a_t1 - a_t0)
            ba = gfx.ease(gfx.ramp(t, T0 + XF + 0.4, T0 + XF + 1.3)) * (1 - gfx.ease(gfx.ramp(t, TC - 0.7, TC)))
            if ba > 0:
                sp *= 1 - (1 - top_shade) * ba
                gfx.paste(sp, bug_rgb, bug_a, 0, 205, opacity=0.9 * ba)
                corner.draw(sp, 0.9 * ba)
            for o in ovs:
                if o["t0"] <= ts < o["t1"]:
                    lt, d = ts - o["t0"], o["t1"] - o["t0"]
                    k = o["kind"]
                    if k == "badge":
                        o["obj"].draw(sp, lt, d, x=60, y=300)
                    elif k == "months":
                        o["obj"].draw(sp, lt, d)
                    elif k == "amalan":
                        idx = max([i for i, x in enumerate(o["it"]) if x <= ts + 0.05] or [0])
                        o["obj"].draw(sp, idx, ts - o["it"][idx], lt, d)
                    elif k == "timeline":
                        o["obj"].draw(sp, lt, d, o["rv"])
            if subs:
                subs.draw(sp, t)
            if frame is not None:
                a = gfx.ease(gfx.ramp(t, T0, T0 + XF))
                frame = frame * (1 - a) + sp * a
            else:
                frame = sp
        if t >= TC:                                          # ---- closing
            cl = closing.render(t - TC)
            if frame is not None:
                a = gfx.ease(gfx.ramp(t, TC, TC + XF))
                frame = frame * (1 - a) + cl * a
            else:
                frame = cl
        if step > 1:
            cv2.imwrite(os.path.join(work, f"s_{n:05d}.jpg"),
                        (np.clip(frame, 0, 1)[::2, ::2, ::-1] * 255).astype(np.uint8))
        enc.stdin.write((np.clip(frame, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes())
        if n % 150 == 0:
            print(f"  frame {n}/{n_frames}", flush=True)
    enc.stdin.close()
    enc.wait()
    return tm


# ------------------------------------------------------------- stage 3
def mix(work, tm, broll, closing_has_quote):
    from scipy.io import wavfile
    HK, TT0, T0, TC, total = tm["HK"], tm["TT0"], tm["T0"], tm["TC"], tm["total"]
    sr, voice = wavfile.read(os.path.join(work, "voice.wav"))
    assert sr == A.SR
    voice = voice.astype(np.float64)
    n = int(total * A.SR)
    buf = np.zeros((n, 2))
    A.place(buf, voice, T0, 1.0)
    # hook: the speaker's own line, lifted from the talk
    i0, i1 = int(tm["h0"] * A.SR), int(tm["h1"] * A.SR)
    hk = voice[i0:i1].copy()
    f = int(0.03 * A.SR)
    hk[:f] *= np.linspace(0, 1, f)[:, None]
    hk[-int(0.25 * A.SR):] *= np.linspace(1, 0, int(0.25 * A.SR))[:, None]
    A.place(buf, hk, 0.0, 1.0)
    vr = A.rms(voice[np.abs(voice).max(axis=1) > 0.02])
    db = lambda d: 10 ** (d / 20)
    music = A.ambient_pad(total + 1)[:n]
    t = np.arange(n) / A.SR
    speech_lvl, open_lvl = db(-26), db(-9)
    env = np.interp(t, [0, 0.4, HK - 0.4, HK + 0.2, T0 - 0.2, T0 + 1.2, TC - 1.0, TC + 0.8, total - 2.5, total],
                    [0, speech_lvl, speech_lvl, open_lvl, open_lvl, speech_lvl, speech_lvl, open_lvl, open_lvl, 0])
    buf += music * (vr / A.rms(music)) * env[:, None]
    g = lambda x, d: x * (vr / (np.abs(x).max() + 1e-9)) * db(d)   # peak-referenced to voice rms
    # hook accents
    A.place(buf, g(A.sfx_boom(seed=60), -6), 0.02, 1)
    for i, wt in enumerate(HOOK["words"]):
        A.place(buf, g(A.sfx_whoosh(dur=0.45, seed=61 + i), -16), wt - 0.15, 1)
    A.place(buf, g(A.sfx_riser(seed=64), -8), HK - 1.4, 1)
    # title
    A.place(buf, g(A.sfx_boom(), 2), TT0 + 1.05, 1)
    A.place(buf, g(A.sfx_shimmer(), -6), TT0 + 1.95, 1)
    A.place(buf, g(A.sfx_shimmer(base=1760, seed=8), -12), TT0 + 3.05, 1)
    A.place(buf, g(A.sfx_whoosh(), -4), T0 - 0.35, 1)
    for i, b in enumerate(broll):
        A.place(buf, g(A.sfx_whoosh(seed=20 + i), -20), T0 + b["t0"] - 0.3, 1)
        A.place(buf, g(A.sfx_shimmer(seed=30 + i, base=1568), -24), T0 + b["t0"], 1)
    segs = build_timeline()[0]
    for i, o in enumerate(OVERLAYS):
        ot = T0 + src_to_speaker(segs, o["clip"], o["start"])
        A.place(buf, g(A.sfx_whoosh(dur=0.6, seed=70 + i), -22), ot - 0.2, 1)
        A.place(buf, g(A.sfx_shimmer(seed=80 + i, base=1397), -26), ot + 0.1, 1)
    A.place(buf, g(A.sfx_whoosh(seed=40), -6), TC - 0.35, 1)
    id0 = 6.0 if closing_has_quote else 0.6
    ayat_t0 = src_to_speaker(segs, AYAT["clip"], AYAT["start"])
    A.place(buf, g(A.sfx_shimmer(seed=50, base=1175), -14), T0 + ayat_t0, 1)
    if closing_has_quote:
        A.place(buf, g(A.sfx_shimmer(seed=41), -10), TC + 0.4, 1)
    A.place(buf, g(A.sfx_boom(seed=42), -2), TC + id0, 1)
    A.place(buf, g(A.sfx_shimmer(seed=43), -8), TC + id0 + 0.5, 1)
    fade = np.clip((total - t) / 1.2, 0, 1)
    buf *= fade[:, None]
    wavfile.write(os.path.join(work, "mix.wav"), A.SR, buf.astype(np.float32))


def finalize(work, video, out):
    wav = os.path.join(work, "mix.wav")
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", wav, "-af",
                        "loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    m = json.loads(r.stderr[r.stderr.rfind("{"):])
    ln = (f"loudnorm=I=-14:TP=-1.5:LRA=11:measured_I={m['input_i']}:measured_TP={m['input_tp']}:"
          f"measured_LRA={m['input_lra']}:measured_thresh={m['input_thresh']}:"
          f"offset={m['target_offset']}:linear=true,aresample=48000")
    run(["ffmpeg", "-v", "error", "-y", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a",
         "-c:v", "copy", "-af", ln, "-c:a", "aac", "-b:a", "320k", "-ar", "48000",
         "-movflags", "+faststart", "-shortest", out])


def main():
    src, work, out = sys.argv[1:4]
    subs_path = sys.argv[4] if len(sys.argv) > 4 else None
    quote = None
    if subs_path and os.path.exists(subs_path):
        qp = os.path.join(os.path.dirname(subs_path), "quote.txt")
        if os.path.exists(qp):
            quote = open(qp, encoding="utf-8").read().strip() or None
    os.makedirs(work, exist_ok=True)
    segs, shots, broll, sp_dur = build_timeline()
    if "--skip-prep" not in sys.argv:
        prepare(src, work, segs)
    video = os.path.join(work, "video.mp4")
    tm = render(work, video, segs, shots, broll, sp_dur, subs_path, quote)
    mix(work, tm, broll, quote is not None)
    finalize(work, video, out)
    print(f"done: {out}  ({tm['total']:.2f}s)")


if __name__ == "__main__":
    main()
