"""Align a known transcript to the speech in each clip (no ASR needed).

Speech chunks come from ffmpeg silencedetect. Words are assigned to chunks by
dynamic programming (syllable-rate fit, preferring pauses at punctuation),
then timed proportionally to syllables inside each chunk.

usage: python3 align.py SRC_DIR transcript.json subtitles.json
transcript.json: {"1": "text of clip 1", "2": ...}; *word* marks gold highlight.
"""
import json
import re
import subprocess
import sys

SPOKEN = {"SWT": "subhanahu wa taala", "36": "tiga puluh enam"}


def syllables(word):
    w = SPOKEN.get(word.strip("*.,?!:;"), word).lower()
    return max(1, len(re.findall(r"[aeiou]+", w)))


def speech_chunks(path, noise="-33dB", d=0.18):
    out = subprocess.run(["ffmpeg", "-i", path, "-af", f"silencedetect=n={noise}:d={d}", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    dur = float(re.search(r"Duration: (\d+):(\d+):([\d.]+)", out).groups()[2]) + \
        60 * float(re.search(r"Duration: (\d+):(\d+)", out).groups()[1])
    chunks, cur = [], 0.0
    for kind, v in re.findall(r"silence_(start|end): ([\d.]+)", out):
        v = float(v)
        if kind == "start":
            if v - cur > 0.12:
                chunks.append([cur, v])
        else:
            cur = v
    if dur - cur > 0.12 and (not chunks or chunks[-1][1] < cur):
        chunks.append([cur, dur])
    return chunks


def align(words, chunks):
    syl = [syllables(w) for w in words]
    N, K = len(words), len(chunks)
    durs = [b - a for a, b in chunks]
    rate = sum(syl) / sum(durs)
    pre = [0]
    for s in syl:
        pre.append(pre[-1] + s)
    punct = [bool(re.search(r"[.,?!:;]\**$", w)) for w in words]
    INF = float("inf")
    dp = [[INF] * (N + 1) for _ in range(K + 1)]
    bk = [[0] * (N + 1) for _ in range(K + 1)]
    dp[0][0] = 0
    for j in range(1, K + 1):
        for n in range(N + 1):
            for m in range(n + 1):
                if dp[j - 1][m] == INF:
                    continue
                pred = (pre[n] - pre[m]) / rate
                c = (pred - durs[j - 1]) ** 2 / max(durs[j - 1], 0.3)
                if n > m and 0 < n < N and not punct[n - 1]:
                    c += 0.5          # pause not at punctuation
                if dp[j - 1][m] + c < dp[j][n]:
                    dp[j][n] = dp[j - 1][m] + c
                    bk[j][n] = m
    bounds, n = [], N
    for j in range(K, 0, -1):
        m = bk[j][n]
        bounds.append((m, n))
        n = m
    bounds.reverse()
    times = [None] * N
    for (m, n), (a, b) in zip(bounds, chunks):
        if n == m:
            continue
        tot = pre[n] - pre[m]
        t = a
        for i in range(m, n):
            d = (b - a) * syl[i] / tot
            times[i] = (t, t + d)
            t += d
    return times


def cues_from(words, times, max_chars=34):
    """Split at clause punctuation, then balance long clauses into even parts."""
    plain = lambda idx: " ".join(words[k] for k in idx).replace("*", "")
    clauses, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if re.search(r"[.?!:;]\**$", w) or (re.search(r",\**$", w) and len(plain(cur)) > 14):
            clauses.append(cur)
            cur = []
    if cur:
        clauses.append(cur)
    cues = []
    for c in clauses:
        n = -(-len(plain(c)) // max_chars)
        if n <= 1:
            cues.append(c)
            continue
        best, best_cost = None, 1e9
        # choose split points minimising variance of part lengths
        import itertools
        for cut in itertools.combinations(range(1, len(c)), n - 1):
            parts = [c[a:b] for a, b in zip((0,) + cut, cut + (len(c),))]
            ls = [len(plain(p)) for p in parts]
            cost = max(ls) - min(ls) + (100 if max(ls) > max_chars + 6 else 0)
            if cost < best_cost:
                best, best_cost = parts, cost
        cues.extend(best)
    return cues


def main():
    src, tpath, opath = sys.argv[1:4]
    trans = json.load(open(tpath, encoding="utf-8"))
    result = []
    for clip, text in trans.items():
        words = text.split()
        chunks = speech_chunks(f"{src}/c{clip}.mp4")
        times = align(words, chunks)
        cues = cues_from(words, times)
        for ci, c in enumerate(cues):
            st = times[c[0]][0]
            en = times[c[-1]][1] + 0.3
            if ci + 1 < len(cues):
                en = min(en, times[cues[ci + 1][0]][0] - 0.04)
            en = max(en, st + 0.8)
            txt = " ".join(words[k] for k in c)
            result.append(dict(clip=int(clip), start=round(st, 3), end=round(en, 3), text=txt))
            print(f"c{clip} {st:6.2f}-{en:6.2f}  {txt}")
    json.dump(result, open(opath, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
