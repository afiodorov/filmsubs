"""CTC forced alignment of a known text, and acoustic scoring of alternative readings."""
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .asr import FRAME


def norm(s: str) -> list[str]:
    return re.sub(r"[^\w' ]+", " ", s.lower().replace("’", "'").replace("-", " ")).replace("_", " ").split()


class Acoustic:
    def __init__(self, post: np.ndarray, vocab: dict[int, str]):
        self.post, self.vocab, self.blank = post, vocab, post.shape[1] - 1
        self.ids = {v: k for k, v in vocab.items()}

    @classmethod
    def load(cls, p) -> "Acoustic | None":
        if not p.path("ctc.npy").exists():
            return None
        vocab = {int(k): v for k, v in json.loads(p.path("vocab.json").read_text()).items()}
        return cls(np.load(p.path("ctc.npy"), mmap_mode="r"), vocab)

    def tok(self, word: str) -> list[int]:
        """Fewest vocabulary pieces that spell the word."""
        w = " " + word
        best = [None] * (len(w) + 1)
        best[0] = []
        for i in range(len(w)):
            if best[i] is None:
                continue
            for j in range(i + 1, len(w) + 1):
                if w[i:j] in self.ids and (best[j] is None or len(best[i]) + 1 < len(best[j])):
                    best[j] = best[i] + [self.ids[w[i:j]]]
        return best[-1] or []

    def tokens(self, text: str) -> list[int]:
        return [t for w in norm(text) for t in self.tok(w)]

    def score(self, a: float, b: float, text: str) -> float:
        """Log-likelihood of exactly this text between a and b, whatever a language model would prefer."""
        lp = np.asarray(self.post[max(0, int(a / FRAME)) : int(b / FRAME)], dtype=float)
        e = [self.blank]
        for c in self.tokens(text):
            e += [c, self.blank]
        e, n = np.array(e), len(e)
        if len(lp) < n // 2 + 1:
            return -1e9
        if n == 1:
            return float(lp[:, self.blank].sum())
        s = np.full(n, -1e9)
        s[:2] = lp[0, e[:2]]
        skip = np.zeros(n, bool)
        skip[3::2] = e[3::2] != e[1:-2:2]
        for row in lp[1:]:
            one = np.logaddexp(s, np.r_[-1e9, s[:-1]])
            s = np.where(skip, np.logaddexp(one, np.r_[-1e9, -1e9, s[:-2]]), one) + row[e]
        return float(np.logaddexp(s[-1], s[-2]))

    def align(self, cues: list[tuple[float, str]], t0: float, t1: float) -> list[tuple[float, float, float]]:
        """Viterbi path through all cues in order; (start, end, mean log-prob) for each.

        Unscripted sound may pass between words, and straying from a cue's rough time costs extra.
        """
        a = max(0, int(t0 / FRAME))
        lp = np.asarray(self.post[a : int(t1 / FRAME)], dtype=np.float32)
        ch, cue, first = [], [], []
        for k, (_, text) in enumerate(cues):
            for w in norm(text) or ["hmm"]:
                for j, c in enumerate(self.tok(w)):
                    ch.append(c)
                    cue.append(k)
                    first.append(j == 0)
        if not ch:
            return [(t, t + 0.5, -99.0) for t, _ in cues]
        ch, cue = np.array(ch), np.array(cue)
        at = np.array([t for t, _ in cues])[cue]
        n = 2 * len(ch) + 1
        em = np.full(n, self.blank)
        em[1::2] = ch
        filler = np.zeros(n, bool)
        filler[0:-1:2] = first
        filler[-1] = True
        same = np.zeros(n, bool)
        same[3::2] = ch[1:] == ch[:-1]
        d = np.full(n, -1e9)
        d[0] = 0
        back = np.zeros((len(lp), n), np.int8)
        for i, row in enumerate(lp):
            e = row[em].astype(float)
            e[filler] = np.maximum(e[filler], -1.5)
            now = a * FRAME + i * FRAME
            late, early = np.maximum(0, now - at - 7), np.maximum(0, at - now - 3)
            e[1::2] = np.maximum(e[1::2], -11) - np.minimum(late + early, 60) * 2.0
            two = np.r_[-1e9, -1e9, d[:-2]]
            two[0::2] = -1e9
            two[same] = -1e9
            opt = np.stack([d, np.r_[-1e9, d[:-1]], two])
            g = opt.argmax(0)
            back[i] = g
            d = opt[g, np.arange(n)] + e
        s = n - 1 if d[-1] > d[-2] else n - 2
        path = np.zeros(len(lp), int)
        for i in range(len(lp) - 1, -1, -1):
            path[i] = s
            s -= int(back[i][s])
        out = []
        for k, (t, _) in enumerate(cues):
            st = 2 * np.where(cue == k)[0] + 1
            fr = np.where((path >= st[0]) & (path <= st[-1]) & (path % 2 == 1))[0] if len(st) else []
            if not len(fr):
                out.append((t, t + 0.5, -99.0))
                continue
            q = float(np.mean([lp[i][em[path[i]]] for i in fr]))
            out.append(((a + fr[0]) * FRAME, (a + fr[-1] + 2) * FRAME, q))
        return out


def _job(args):
    from .project import Project

    d, cues = args
    return Acoustic.load(Project.load(d)).align(cues, cues[0][0] - 4, cues[-1][0] + 10)


def align_cues(p, cues) -> list[tuple[float, float, float]]:
    """Timing for every script line. Lines with an end time keep the times written in the script."""
    if not p.path("ctc.npy").exists():
        return [(c.t, c.end if c.end is not None else c.t + max(1.0, len(c.src) / 15), 0.0) for c in cues]
    batches, cur = [], []
    for c in cues:
        if cur and (len(cur) >= 90 or len(cur) > 25 and c.t - cur[-1][0] > 10):
            batches.append((str(p.dir), cur))
            cur = []
        cur.append((c.t, c.src))
    if cur:
        batches.append((str(p.dir), cur))
    with ProcessPoolExecutor(6) as ex:
        found = [x for b in ex.map(_job, batches) for x in b]
    return [(c.t, c.end, 0.0) if c.end is not None else f for c, f in zip(cues, found)]
