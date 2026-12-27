"""Print what is said next to what the subtitles say, for a few windows of the film: a check of timing and meaning."""
import subprocess

import numpy as np

from .media import SR
from .project import Cue, clock

LENGTH = 28.0  # Whisper hears 30 s at a time


def windows(cues: list[Cue], count: int) -> list[float]:
    """Starts of the busiest window in each of `count` equal parts of the subtitles, first to last."""
    if not cues:
        return []
    a, b = cues[0].t, max(cues[-1].t, cues[0].t + 1)
    step, out = (b - a) / count, []
    for i in range(count):
        part = [c.t for c in cues if a + i * step <= c.t <= a + (i + 1) * step]
        if part:
            busy = max(part, key=lambda t: sum(t <= u < t + LENGTH for u in part))
            out.append(max(0.0, busy - 1))
    return out


def rows(t: float, heard: list[tuple[float, str]], cues: list[Cue]) -> list[str]:
    """Speech and cues of one window in order of time."""
    both = [(a, 0, x) for a, x in heard] + [(c.t, 1, c.ref) for c in cues if t <= c.t < t + LENGTH]
    return [f"{clock(a)} {('heard', '  sub')[k]}  {' / '.join(x.split(chr(10)))}" for a, k, x in sorted(both)]


def compare(media, stream: int, cues: list[Cue], at: list[float], source: str, model: str, threads: int):
    import ctranslate2
    from faster_whisper import WhisperModel

    gpu = ctranslate2.get_cuda_device_count() > 0
    m = WhisperModel(model, device="cuda" if gpu else "cpu", compute_type="float16" if gpu else "int8",
                     cpu_threads=threads)
    for t in at:
        r = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(t), "-t", str(LENGTH), "-i", str(media),
                            "-map", f"0:{stream}", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                           capture_output=True, check=True)
        x = np.frombuffer(r.stdout, "<i2").astype("f4") / 32768
        if not len(x):
            print(f"\n== {clock(t)} is past the end of the film")
            continue
        # detected for each window: a film may change language from scene to scene
        seg, info = m.transcribe(x, language=None if source == "auto" else source, word_timestamps=True,
                                 condition_on_previous_text=False)
        heard = [(t + s.words[0].start, s.text.strip()) for s in seg if s.words]
        print(f"\n== {clock(t)} ({info.language})")
        print("\n".join(rows(t, heard, cues)), flush=True)
