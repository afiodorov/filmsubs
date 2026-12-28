"""ffmpeg work: probe, pick the audio track, extract the three mixes the models listen to, mux."""
import json
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
ISO3 = dict(en="eng", es="spa", fr="fre fra", de="ger deu", it="ita", pt="por", ru="rus", ja="jpn", ko="kor",
            zh="chi zho", nl="dut nld", pl="pol", uk="ukr", sv="swe", da="dan", no="nor", fi="fin", tr="tur",
            ar="ara", hi="hin", el="gre ell", cs="cze ces", hu="hun", ro="rum ron", he="heb", ca="cat")


def probe(media) -> dict:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(media)],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"ffprobe cannot read {media}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def lang_of(stream) -> str:
    return stream.get("tags", {}).get("language", "und")


def pick_audio(info: dict, source: str) -> dict:
    """The track in the spoken language, avoiding commentary; otherwise the first one."""
    tracks = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not tracks:
        raise SystemExit("no audio track found")

    def rank(s):
        title = s.get("tags", {}).get("title", "").lower()
        return ("comment" in title or "descri" in title,
                source != "auto" and lang_of(s) not in [source, *ISO3.get(source, "").split()],
                s["index"])

    return min(tracks, key=rank)


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def extract(p):
    """full.wav (plain), norm.wav (levelled, so quiet lines are heard), centre.wav (dialogue isolated)."""
    names = ["full.wav", "norm.wav", "centre.wav"]
    if all(p.path(n).exists() for n in names):
        return
    stream = next(s for s in probe(p.media)["streams"] if s["index"] == p.audio_stream)
    src = ["-i", p.media, "-map", f"0:{p.audio_stream}"]
    level = "highpass=f=70,dynaudnorm=f=250:g=15:m=20"
    tmp = p.path("tmp.wav")
    _ffmpeg(*src, "-ac", 1, "-ar", SR, "-c:a", "pcm_s16le", p.path("full.wav"))
    _ffmpeg("-i", p.path("full.wav"), "-af", level, "-ar", SR, "-c:a", "pcm_s16le", p.path("norm.wav"))
    ch, layout = stream.get("channels", 1), stream.get("channel_layout", "")
    if ch >= 5 or layout.startswith("3."):  # a real centre channel: dialogue lives there
        p.centre = "fc"
        _ffmpeg(*src, "-af", f"pan=mono|c0=FC,{level}", "-ar", SR, "-c:a", "pcm_s16le", tmp)
    elif ch == 2:
        p.centre = "stereo"
        _ffmpeg(*src, "-ar", SR, "-c:a", "pcm_s16le", p.path("stereo.wav"))
        x, _ = sf.read(p.path("stereo.wav"), dtype="float32")
        sf.write(p.path("mid.wav"), extract_centre(x), SR)
        _ffmpeg("-i", p.path("mid.wav"), "-af", level, "-ar", SR, "-c:a", "pcm_s16le", tmp)
        p.path("stereo.wav").unlink()
        p.path("mid.wav").unlink()
    else:
        p.centre = "mono"
        _ffmpeg("-i", p.path("norm.wav"), "-c", "copy", tmp)
    tmp.rename(p.path("centre.wav"))
    p.save()


def extract_centre(x: np.ndarray, block=SR * 60) -> np.ndarray:
    """Keep the time-frequency bins where left and right agree (dialogue), damp the wide ones (music)."""
    n, hop = 1024, 256
    w = np.hanning(n + 1)[:n].astype("f4")
    scale = (w**2).reshape(4, hop).sum(0).max()
    out = np.zeros(len(x), "f4")
    for a in range(0, len(x), block):  # in blocks: a whole film does not fit in memory as spectra
        lo, hi = max(0, a - n), min(len(x), a + block + n)
        pad = np.pad(x[lo:hi], ((n, 2 * n), (0, 0)))
        fr = [np.fft.rfft(np.lib.stride_tricks.sliding_window_view(pad[:, c], n)[::hop] * w) for c in (0, 1)]
        mid, side = (fr[0] + fr[1]) / 2, (fr[0] - fr[1]) / 2
        gain = np.clip(1 - 1.5 * abs(side) / (abs(mid) + 1e-7), 0.03, 1) ** 1.5
        y = np.fft.irfft(mid * gain, n=n).astype("f4") * w
        o = np.zeros(hop * len(y) + n, "f4")
        for k in range(4):
            z = y[k::4].reshape(-1)
            o[k * hop : k * hop + len(z)] += z
        end = min(len(x), a + block)
        out[a:end] = o[n + a - lo : n + end - lo] / scale
    return out


def split_points(wav, parts: int) -> list[float]:
    """Cut into equal parts, each cut moved to the quietest second within 45 s."""
    x, _ = sf.read(wav, dtype="float32")
    n = len(x) // SR
    rms = np.sqrt((x[: n * SR].reshape(n, SR) ** 2).mean(1)) if n else np.zeros(0)
    cuts = [0.0]
    for k in range(1, parts):
        c = n * k // parts
        lo, hi = max(int(cuts[-1]) + 1, c - 45), min(n, c + 45)
        if hi > lo:
            cuts.append(lo + int(rms[lo:hi].argmin()) + 0.5)
    return [*cuts, len(x) / SR]


def stored_late(film) -> dict[int, list[float]]:
    """Per subtitle track, how many seconds of picture past its moment each cue is stored. Players read a file in
    order: a cue stored more than about a second late is never shown, though its time stamp is right."""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "packet=stream_index,codec_type,pts_time,pos", "-of",
                        "json", str(film)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"ffprobe cannot read {film}: {r.stderr.strip()}")
    shown, late = 0.0, {}
    packets = [k for k in json.loads(r.stdout)["packets"] if "pos" in k and "pts_time" in k]
    for k in sorted(packets, key=lambda k: int(k["pos"])):
        if k["codec_type"] == "video":
            shown = max(shown, float(k["pts_time"]))
        elif k["codec_type"] == "subtitle":
            late.setdefault(k["stream_index"], []).append(shown - float(k["pts_time"]))
    return dict(sorted(late.items()))


def mux(p, srt: Path, out: Path):
    if out.exists():
        raise SystemExit(f"{out} already exists; not overwriting it")
    k = sum(s["codec_type"] == "subtitle" for s in probe(p.media)["streams"])
    lang = ISO3.get(p.target_code, "und").split()[0]
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-n", "-i", p.media, "-i", str(srt), "-map", "0", "-map",
                    "1", "-c", "copy", f"-c:s:{k}", "srt", f"-metadata:s:s:{k}", f"language={lang}",
                    f"-metadata:s:s:{k}", f"title={p.target}",
                    f"-metadata:s:{p.audio_stream}", f"language={ISO3.get(p.source, p.source).split()[0]}",
                    "-disposition:s", "0", f"-disposition:s:{k}", "default",
                    # by default ffmpeg stops waiting for sparse subtitles after 10 s and stores them minutes late in
                    # the file, where players read them too late to show them
                    "-max_interleave_delta", "0", str(out)],
                   check=True)
