"""Use subtitles that already exist (any language) as a guide: they give the cues, their timing and a human's
understanding of the scene, while the recognisers give the words that were really said."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from .align import norm
from .asr import words
from .media import ISO3, lang_of, probe
from .project import Cue, clock

TEXT = {"subrip", "webvtt", "ass", "ssa", "mov_text", "text"}  # the rest are pictures
NEAR = 0.8  # seconds a word may lie outside a subtitle and still belong to it


def find(p) -> tuple[str, str, str] | None:
    """(ffmpeg input, map, description) of the best text subtitles: spoken language, then English, then any."""
    if p.guide == "none":
        return None
    if p.guide != "auto":
        if not Path(p.guide).exists():
            raise SystemExit(f"no such subtitle file: {p.guide}")
        return p.guide, "0:s:0", p.guide
    want = [[c, *ISO3.get(c, "").split()] for c in (p.source, "en")]
    rank = lambda lang: next((k for k, w in enumerate(want) if lang in w), 2)
    found = []
    for s in probe(p.media)["streams"]:
        forced = s.get("disposition", {}).get("forced") or "forced" in s.get("tags", {}).get("title", "").lower()
        if s["codec_type"] == "subtitle" and s["codec_name"] in TEXT and not forced:
            found.append((rank(lang_of(s)), 0, p.media, f"0:{s['index']}", f"track {s['index']} ({lang_of(s)})"))
    film = Path(p.media)
    for f in film.parent.iterdir():  # film.srt, film.en.srt ...
        tail = f.name.removeprefix(film.stem)
        if tail != f.name and re.fullmatch(r"(\.[A-Za-z-]+)?\.(srt|vtt|ass)", tail):
            lang = tail.split(".")[1].split("-")[0].lower() if tail.count(".") == 2 else "und"
            if lang != p.target_code:  # possibly our own earlier output
                found.append((rank(lang), 1, str(f), "0:s:0", f.name))
    return min(found)[2:] if found else None


def clean(text: str) -> str:
    """Subtitle text -> script notation; empty for sound descriptions such as [door slams]."""
    text = re.sub(r"<[^>]+>|\{[^}]*\}", "", text).replace("|", "/")
    song = bool(re.search("[♪♫#]", text))
    ls = [re.sub(r"\[[^]]*\]|\([^)]*\)|[♪♫#]", "", x).strip() for x in text.split("\n")]
    ls = [x for x in ls if x.strip("-–— ")]
    said = [re.match(r"[-–—]\s*(?=\S)", x) for x in ls]
    if len(ls) == 2 and all(said):
        return " // ".join(x[m.end():] for x, m in zip(ls, said))
    s = re.sub(r"^[-–—]\s*", "", " ".join(ls))
    return ("~" if song and s else "") + s


def load(p) -> list[Cue]:
    src = find(p)
    if not src:
        return []
    out = p.path("guide.srt")
    if not out.exists():
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", src[0], "-map", src[1], "-c:s", "srt",
                            str(out)], capture_output=True, text=True)
        if r.returncode:
            out.unlink(missing_ok=True)
            raise SystemExit(f"cannot read the subtitles {src[2]}: {r.stderr.strip()[-300:]}")
    print(f"  guided by existing subtitles: {src[2]}")
    return parse(out.read_text(encoding="utf-8-sig"))


def parse(raw: str) -> list[Cue]:
    """Tolerant, unlike srt.read: these files come from anywhere."""
    at = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"
    hits, cues = list(re.finditer(rf"^{at} --> {at}.*$", raw, re.M)), []
    for m, nxt in zip(hits, [*hits[1:], None]):
        g = [int(x) for x in m.groups()]
        a, b = (h * 3600 + mi * 60 + s + ms / 1000 for h, mi, s, ms in (g[:4], g[4:]))
        body = raw[m.end() : nxt.start() if nxt else len(raw)]
        if nxt:
            body = re.sub(r"\n\d+\s*$", "", body)  # the number of the next cue
        if b > a and (t := clean(body.strip())):
            cues.append(Cue(a, b, "", ref=t))
    return sorted(cues, key=lambda c: c.t)


def sync(cues, ws, duration) -> tuple[float, float]:
    """(scale, shift) that lays the subtitles best over the speech: other editions start later or run at 25 fps."""
    n = int(duration * 10) + 1
    voice = np.zeros(n)
    for a, b, *_ in ws:
        voice[int(a * 10) : int(min(b, a + 1) * 10) + 1] = 1
    f = np.fft.rfft(voice - voice.mean(), 2 * n)
    best = None
    for k in (1.0, 25 / 23.976, 23.976 / 25, 24 / 23.976, 23.976 / 24, 25 / 24, 24 / 25):
        on = np.zeros(n)
        for c in cues:
            on[int(c.t * k * 10) : int(c.end * k * 10)] = 1
        r = np.fft.irfft(f * np.conj(np.fft.rfft(on - on.mean(), 2 * n)))
        r = np.r_[r[-1200:], r[:1201]] / (on.std() or 1)  # up to two minutes either way
        i = int(r.argmax())
        if best is None or r[i] > best[0] * 1.02:
            best = (r[i], k, (i - 1200) / 10)
    return best[1], best[2]


def lag(cues, ws, around=40) -> list[float]:
    """How late each subtitle is, as the median over its neighbours: compares where speech resumes after a pause
    with where subtitles do. Corrects small offsets and slow drift."""
    on = np.array([b[0] for a, b in zip(ws, ws[1:]) if b[0] - a[1] > 1])
    at, late = [], []
    for a, b in zip(cues, cues[1:]):
        if len(on) and b.t - a.end > 1 and abs(d := on[np.abs(on - b.t).argmin()] - b.t) < 1.5:
            at.append(b.t)
            late.append(-d)
    if len(at) < 20:
        return [0.0] * len(cues)
    at, late = np.array(at), np.array(late)
    return [float(np.median(late[np.argsort(np.abs(at - c.t))[:around]])) for c in cues]


def assign(ws, cues):
    """Give each word to the subtitle on screen when it is said: (words per cue, words that belong to none)."""
    got, rest, k = [[] for _ in cues], [], 0
    for w in ws:
        m = (w[0] + min(w[1], w[0] + 1)) / 2
        while k < len(cues) and cues[k].end + NEAR < m:
            k += 1
        near = [(max(cues[i].t - m, m - cues[i].end, 0), i) for i in range(k, min(k + 3, len(cues)))]
        d, i = min(near, default=(99, 0))
        (got[i] if d <= NEAR else rest).append(w)
    return got, rest


def confirmed(cue, others) -> bool:
    """Inventions over music rarely come out the same twice: another recogniser must have most of the words."""
    mine = norm(cue.src)
    for ws in others:
        said = {t for w in ws if cue.t - 2 < w[0] < cue.end + 2 for t in norm(w[2])}
        if mine and sum(t in said for t in mine) >= 0.6 * len(mine):
            return True
    return False


def cues_from(p, guide, merged) -> list[Cue]:
    from .draft import text, to_cues

    k, shift = sync(guide, words(p, "B") or merged, p.duration)
    if k != 1 or abs(shift) > 1.2:
        print(f"  subtitles were out of step: scaled by {k:.4f}, moved by {shift:+.1f} s")
        for c in guide:
            c.t, c.end = max(0, c.t * k + shift), max(0.1, c.end * k + shift)
    late = lag(guide, words(p, "P") or merged)  # Parakeet marks the start of a word best
    if late:
        print(f"  fine timing: subtitles {np.median(late):+.2f} s late ({min(late):+.2f} to {max(late):+.2f})")
    for c, x in zip(guide, late):
        c.t, c.end = max(0, c.t - x), max(0.1, c.end - x)
    for a, b in zip(guide, guide[1:]):
        b.t = max(a.t, b.t)
    guide = [c for c in guide if c.t < p.duration]
    got, rest = assign(merged, guide)
    for c, ws in zip(guide, got):
        c.src = re.sub(r"\s+", " ", text(ws)).replace("|", " ")
    others = [x for x in (words(p, "B"), words(p, "P")) if x]
    new = []
    for c in to_cues(rest, timed=True):
        before = max((g.end for g in guide if g.t <= c.t), default=0)
        after = min((g.t for g in guide if g.t > c.t), default=p.duration)
        c.t, c.end = max(c.t, before + 0.1), min(c.end + 0.5, after - 0.1)
        if c.end - c.t > 0.5 and (not others or confirmed(c, others)):
            new.append(c)
    print(f"  {len(guide)} subtitles, {sum(not c.src for c in guide)} of them with no speech heard; "
          f"{len(new)} spoken lines they leave out")
    p.path("left-out.txt").write_text("# Heard, but absent from the existing subtitles\n"
                                      + "".join(f"{clock(c.t)} | {c.src}\n" for c in new))
    return sorted(guide + new, key=lambda c: c.t)


def readings(p, cues) -> list[str]:
    """Every different version of what was heard during each cue, best guess first."""
    out = [[c.src] if c.src else [] for c in cues]
    timed = [Cue(c.t, c.end if c.end is not None else c.t + 2, "") for c in cues]
    for kind in "ABP":
        for seen, ws in zip(out, assign(words(p, kind), timed)[0]):
            s = re.sub(r"\s+", " ", "".join(w[2] for w in ws)).replace("|", " ").strip()
            if s and norm(s) not in [norm(x) for x in seen]:
                seen.append(s)
    return [" ~~ ".join(x) or "(nothing)" for x in out]


def detect(p, threads, model="large-v3") -> str:
    """Spoken language by majority over samples of the film; track tags are often wrong."""
    import soundfile as sf
    from faster_whisper import WhisperModel

    from .media import SR

    m, votes = WhisperModel(model, device="auto", compute_type="int8", cpu_threads=threads), {}
    for k in range(1, 8):
        a = int(p.duration * k / 8 * SR)
        x, _ = sf.read(p.path("norm.wav"), start=a, stop=a + 30 * SR, dtype="float32")
        if len(x):
            lang, prob, _ = m.detect_language(x, vad_filter=True)
            votes[lang] = votes.get(lang, 0) + prob
    print(f"  spoken language: {json.dumps({k: round(v, 1) for k, v in votes.items()})}")
    return max(votes, key=votes.get)
