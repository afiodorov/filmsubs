"""Lay finished subtitles over a film they were not made for: only the time stamps change, never the text."""
import re
import subprocess
from pathlib import Path

import numpy as np

from .guide import TEXT, lag, parse, sync
from .media import SR
from .project import Cue
from .srt import stamp

AT = r"(\d+):(\d\d):(\d\d)[,.](\d{3})"
LINE = re.compile(rf"^{AT}[ \t]*-->[ \t]*{AT}", re.M)


def decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig",):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass
    return raw.decode("cp1252", errors="replace")


def move(raw: str, scale: float, shift: float) -> str:
    def new(m):
        g = [int(x) for x in m.groups()]
        a, b = (h * 3600 + mi * 60 + s + ms / 1000 for h, mi, s, ms in (g[:4], g[4:]))
        return f"{stamp(max(0, a * scale + shift))} --> {stamp(max(0, b * scale + shift))}"

    return LINE.sub(new, raw)


def track(media, info) -> list[Cue]:
    """The film's own full text subtitles, whatever their language: the track with most cues."""
    best = []
    for s in info["streams"]:
        if s["codec_type"] == "subtitle" and s["codec_name"] in TEXT:
            r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(media), "-map", f"0:{s['index']}",
                                "-f", "srt", "-"], capture_output=True)
            best = max(best, parse(r.stdout.decode("utf-8", "replace")), key=len)
    return best if len(best) >= 50 else []  # fewer are signs only


def voices(media, stream: int) -> list[list]:
    """Where somebody speaks: voice detection only, a minute or so for a film."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(media), "-map", f"0:{stream}", "-ac", "1",
                        "-ar", str(SR), "-f", "s16le", "-"], capture_output=True, check=True)
    x = np.frombuffer(r.stdout, "<i2").astype("f4") / 32768
    found = get_speech_timestamps(x, VadOptions(min_silence_duration_ms=300, speech_pad_ms=0))
    return [[s["start"] / SR, s["end"] / SR, "", 1] for s in found]


def fit(cues: list[Cue], ref: list[list], duration: float) -> tuple[float, float, list[float]]:
    """(scale, shift, what is still off along the film) that lays the cues over the reference intervals."""
    # sync looks at the first second of each interval, as if it were a word
    pieces = [[t, min(t + 1, b), "", 1] for a, b, *_ in ref for t in np.arange(a, b, 1.0)]
    k, s = sync(cues, pieces, duration)
    moved = lambda: [Cue(c.t * k + s, c.end * k + s, "") for c in cues]
    s -= float(np.median(lag(moved(), ref)))
    return k, s, lag(moved(), ref)


def align(media, subs, info, stream: int) -> str:
    raw = decode(Path(subs).read_bytes())
    cues = parse(raw)
    if not cues:
        raise SystemExit(f"no subtitles found in {subs}")
    duration = float(info["format"]["duration"])
    own, speech = track(media, info), voices(media, stream)
    ref = [[c.t, c.end, "", 1] for c in own] or speech
    k, s, left = fit(cues, ref, duration)
    print(f"matched to {'the subtitle track of the film' if own else 'the voices'}: "
          f"scaled by {k:.4f}, moved by {s:+.2f} s")
    print(f"still off along the film: {min(left):+.2f} to {max(left):+.2f} s")
    if max(left) - min(left) > 0.6:
        print("warning: the offset changes along the film, probably another cut; one shift cannot fix that")
    if own:
        vk, vs, _ = fit(cues, speech, duration)
        mid = duration / 2
        d = (mid * vk + vs) - (mid * k + s)
        print(f"check against the voices alone: scaled by {vk:.4f}, moved by {vs:+.2f} s")
        if abs(d) > 0.7 or vk != k:
            print("warning: the voices disagree with the subtitle track, which may be out of step itself")
    return move(raw, k, s)
