"""Speech recognition. Every job is a separate process writing one file, so runs resume and parallelise."""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from .media import SR, split_points

FRAME = 0.08  # seconds per CTC frame
TDT = {"en": "nemo-parakeet-tdt-0.6b-v2"}
TDT_V3 = set("bg hr cs da nl et fi fr de el hu it lv lt mt pl pt ro sk sl es sv ru uk".split())


def has_ctc(p) -> bool:
    return p.source == "en"


def _onnx(model, threads):
    import onnx_asr
    import onnxruntime as rt

    o = rt.SessionOptions()
    o.intra_op_num_threads = threads
    return onnx_asr.load_model(model, quantization="int8", sess_options=o)


def whisper(p, wav, a, b, vad, out, threads, model):
    import ctranslate2
    from faster_whisper import WhisperModel

    gpu = ctranslate2.get_cuda_device_count() > 0
    m = WhisperModel(model, device="cuda" if gpu else "cpu", compute_type="float16" if gpu else "int8",
                     cpu_threads=threads)
    x, _ = sf.read(p.path(wav), start=int(a * SR), stop=int(b * SR), dtype="float32")
    seg, _ = m.transcribe(x, language=p.source, beam_size=5, word_timestamps=True,
                          condition_on_previous_text=False, vad_filter=vad,
                          hallucination_silence_threshold=None if vad else 2.0)
    words = [[round(w.start + a, 2), round(w.end + a, 2), w.word, round(w.probability, 2)]
             for s in seg for w in s.words or []]
    _save(out, words)


def parakeet(p, wav, out, threads):
    """Overlapping windows; tokens near a window edge are taken from the neighbouring window."""
    m = _onnx(TDT.get(p.source, "nemo-parakeet-tdt-0.6b-v3"), threads).with_timestamps()
    x, _ = sf.read(p.path(wav), dtype="float32")
    w, m_, s, toks = 24, 4, 0.0, []
    while s < len(x) / SR:
        y = x[int(s * SR) : int((s + w) * SR)]
        if len(y) < SR // 10:
            break
        r = m.recognize(y, sample_rate=SR)
        lo, hi = (s if s == 0 else s + m_), s + w - m_
        toks += [(s + t, k) for t, k in zip(r.timestamps, r.tokens) if lo <= s + t < hi]
        s += w - 2 * m_
    words = []
    for t, k in toks:
        if words and not k.startswith(" ") and t - words[-1][1] < 1.5:
            words[-1][1], words[-1][2] = round(t + FRAME, 2), words[-1][2] + k
        else:
            words.append([round(t, 2), round(t + FRAME, 2), k if k.startswith(" ") else " " + k, 1.0])
    _save(out, words)


def ctc(p, wav, out, threads):
    """Frame-level log-probabilities: used to time every line and to score competing readings by sound alone."""
    b = _onnx("nemo-parakeet-ctc-0.6b", threads).asr
    x, _ = sf.read(p.path(wav), dtype="float32")
    hop, total = int(FRAME * SR), len(x) // int(FRAME * SR)
    p.path("vocab.json").write_text(json.dumps({int(k): v for k, v in b._vocab.items()}))
    res, w, m = None, 300, 50
    for s in range(0, total, w - 2 * m):
        y = x[s * hop : (s + w) * hop]
        if len(y) < SR // 10:
            break
        f, n = b._preprocessor(y[None], np.array([len(y)]))
        e, el = b._encode(f, n)
        e = e[0, : el[0]]
        if res is None:
            res = np.full((total, e.shape[1]), -20, np.float16)
            res[:, b._blank_idx] = 0
        lo, hi = (0 if s == 0 else m), min(len(e), total - s)
        res[s + lo : s + hi] = e[lo:hi]
    tmp = Path(str(out) + ".tmp.npy")
    np.save(tmp, res)
    tmp.rename(out)


def _save(out, data):
    tmp = Path(str(out) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.rename(out)


def jobs(p, model, cores, gpu):
    parts = 1 if gpu or p.duration < 900 else 3
    cuts = split_points(p.path("norm.wav"), parts)
    n = len(cuts) - 1
    per = max(1, cores // n)
    waves = [
        [(f"A{i}.json", ["whisper", "norm.wav", cuts[i], cuts[i + 1], 0, model], per) for i in range(n)],
        [(f"B{i}.json", ["whisper", "full.wav", cuts[i], cuts[i + 1], 1, model], per) for i in range(n)],
    ]
    last = []
    if p.source in TDT or p.source in TDT_V3:
        last.append(("P.json", ["parakeet", "centre.wav"], max(1, cores // 2)))
    if has_ctc(p):
        last.append(("ctc.npy", ["ctc", "centre.wav"], max(1, cores // 2)))
    return [*waves, last]


def transcribe(p, model="large-v3"):
    import ctranslate2

    gpu = ctranslate2.get_cuda_device_count() > 0
    cores = max(1, (os.cpu_count() or 2) - 1)
    for wave in jobs(p, model, cores, gpu):
        todo = [j for j in wave if not p.path(j[0]).exists()]
        t0, procs = time.time(), []
        for out, args, threads in todo:
            log = open(p.path(out + ".log"), "w")
            cmd = [sys.executable, "-m", "filmsubs.asr", str(p.dir), out, str(threads), *map(str, args)]
            env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
            procs.append((out, subprocess.Popen(cmd, stdout=log, stderr=log, env=env)))
        try:
            failed = [out for out, q in procs if q.wait()]
        except BaseException:
            for _, q in procs:
                q.terminate()
            raise
        if failed:
            tail = p.path(failed[0] + ".log").read_text()[-1500:]
            raise SystemExit(f"transcription job(s) failed: {', '.join(failed)}\n{tail}")
        if todo:
            print(f"  {', '.join(j[0] for j in todo)}  {time.time() - t0:.0f}s", flush=True)


def words(p, kind: str) -> list[list]:
    """All words of one pass: A (levelled audio), B (raw audio, VAD) or P (Parakeet, dialogue channel)."""
    files = sorted(p.dir.glob(f"{kind}[0-9]*.json")) if kind in "AB" else [p.path("P.json")]
    out = []
    for w in (w for f in files if f.exists() for w in json.loads(f.read_text())):
        if out and not w[2].startswith(" ") and w[0] - out[-1][1] < 0.5:  # "son" "-in" "-law"
            out[-1] = [out[-1][0], w[1], out[-1][2] + w[2], min(out[-1][3], w[3])]
        else:
            out.append(w)
    return out


if __name__ == "__main__":
    from .project import Project

    d, out, threads, kind, wav, *rest = sys.argv[1:]
    p, threads = Project.load(d), int(threads)
    if kind == "whisper":
        a, b, vad, model = rest
        whisper(p, wav, float(a), float(b), vad == "1", p.path(out), threads, model)
    else:
        dict(parakeet=parakeet, ctc=ctc)[kind](p, wav, p.path(out), threads)
