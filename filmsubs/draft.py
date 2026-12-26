"""Merge the recognisers into one transcript, and list only the places that need judgement."""
import difflib
import re

from .align import Acoustic, norm
from .asr import words
from .project import Cue, clock, write_script

SURE = 4.0  # log-likelihood margin above which the acoustic winner is taken without a note
KEEP = 2.0  # head start for the base text, so near-ties do not cause pointless changes
HEARD = 4.0  # head start for any words over silence: short replies are easily missed by the models
END = re.compile(r"[.?!…][\"'”’)]*$")
SAME = {"gonna": "going to", "wanna": "want to", "gotta": "got to", "alright": "all right", "ok": "okay",
        "mmhmm": "mm hmm", "cuz": "because", "cause": "because", "'cause": "because", "yeah": "yes", "yah": "yes"}


def canon(ws):
    """Spelling variants of the same sounds count as the same reading."""
    return " ".join(SAME.get(t, t) for t in norm(text(ws)))


def text(ws):
    return "".join(w[2] for w in ws).strip()


def flat(ws):
    """One entry per normalised token: (token, word index)."""
    return [(t, i) for i, w in enumerate(ws) for t in norm(w[2])]


def opcodes(fa, fb):
    return difflib.SequenceMatcher(None, [t for t, _ in fa], [t for t, _ in fb], autojunk=False).get_opcodes()


def pick(ws, f, lo, hi):
    return [ws[i] for i in sorted({i for _, i in f[lo:hi]})]


def merge(A, B, P, ac: Acoustic | None):
    """Returns (words, doubts). A is the base text; wherever it disagrees with a second opinion, the
    readings are put to a vote and scored against the sound."""
    other, third = (P, B) if P else (B, [])
    fa, fo, ft = flat(A), flat(other), flat(third)
    to_t = {}
    for tag, a0, a1, b0, _ in opcodes(fa, ft):
        if tag == "equal":
            to_t.update({a0 + k: b0 + k for k in range(a1 - a0)})
    out, doubts, used = [], [], -1
    for tag, a0, a1, b0, b1 in opcodes(fa, fo):
        wa = [A[i] for i in sorted({i for _, i in fa[a0:a1] if i > used})]
        used = max([used, *(i for _, i in fa[a0:a1])])
        if tag == "equal":
            for k, w in enumerate(wa):  # Whisper sometimes drops punctuation for a while; borrow it
                if len(wa) == a1 - a0 and w[2].rstrip()[-1:].isalnum():
                    near = [other[fo[b0 + k][1]][2]] + ([third[ft[to_t[a0 + k]][1]][2]] if a0 + k in to_t else [])
                    mark = next((o.strip()[-1] for o in near if END.search(o.strip())), "")
                    w = [*w[:2], w[2].rstrip() + mark, w[3]]
                out.append(w)
            continue
        lo, hi = to_t.get(a0 - 1, -1 if a0 == 0 else None), to_t.get(a1, len(ft) if a1 == len(fa) else None)
        wt = pick(third, ft, lo + 1, hi) if third and lo is not None and hi is not None else None
        after = [w for w in pick(A, fa, a1, a1 + 2)]
        for ga, go, gt in clusters(wa, pick(other, fo, b0, b1), wt):
            choice, note = decide(ga, go, gt, ac, out[-2:], after)
            out.extend(choice)
            if note:
                doubts.append(note)
    return out, doubts


def clusters(a, o, t, gap=2.0, long=10.0):
    """A disagreement can span minutes (music, noise): split long ones where nobody hears anything."""
    ev = sorted(((w[0], w[1], k, w) for k, ws in enumerate((a, o, t or [])) for w in ws), key=lambda e: e[:3])
    if not ev:
        return
    if ev[-1][0] - ev[0][0] < long:
        yield a, o, t
        return
    cur, end = ([], [], []), None
    for s, e, k, w in ev:
        if end is not None and s - end > gap:
            yield cur[0], cur[1], cur[2] if t is not None else None
            cur = ([], [], [])
            end = None
        cur[k].append(w)
        end = max(end or 0, min(e, s + 1))
    yield cur[0], cur[1], cur[2] if t is not None else None


def decide(a, o, t, ac, before, after):
    span = a + o + (t or [])
    t0, t1 = min(w[0] for w in span), max(min(w[1], w[0] + 1.5) for w in span)
    cands = {}
    for ws in (a, o) if t is None else (a, o, t):
        cands.setdefault(canon(ws), []).append(ws)
    if len(cands) == 1:
        return a or o, None
    base = canon(a)
    prior = {k: 1.5 * (len(v) - 1) + KEEP * (k == base) + HEARD * bool(k) for k, v in cands.items()}
    if ac is None:
        scores = {k: 2 * len(v) + (k == base) for k, v in cands.items()}
        margin = 1.5
    else:
        # a word or two of context on each side, so that the edges of the window do not decide
        pre = [w for w in before if 0 <= t0 - w[0] < 2.0]
        post = [w for w in after if 0 <= w[0] - t1 < 1.5]
        lo = min([t0, *(w[0] for w in pre)]) - 0.3
        hi = max([t1, *(w[1] for w in post)]) + 0.3
        scores = {k: ac.score(lo, hi, f"{text(pre)} {text(v[0])} {text(post)}") + prior[k]
                  for k, v in cands.items()}
        margin = SURE
    ranked = sorted(scores, key=scores.get, reverse=True)
    best = ranked[0]
    if scores[best] - scores[ranked[1]] > margin:
        return cands[best][0], None
    show = " || ".join(f"{scores[k] - scores[best]:.0f} {text(cands[k][0]) or '(nothing)'}" for k in ranked)
    return cands[best][0], (t0, show)


def retime(ws, ac: Acoustic):
    """Recogniser word times drift by up to seconds around pauses; the aligner fixes them."""
    out, cur = [], []

    def run():
        t = 0.0
        ts = [t := max(t, w[0]) for w in cur]
        for w, (s, e, q) in zip(cur, ac.align([(a, w[2]) for a, w in zip(ts, cur)], ts[0] - 3, ts[-1] + 4)):
            out.append([s, e, w[2], w[3]] if q > -8 else w)

    for w in ws:
        if cur and (len(cur) >= 300 or len(cur) > 60 and w[0] - cur[-1][1] > 1.5):
            run()
            cur = []
        cur.append(w)
    if cur:
        run()
    for k, w in enumerate(out):
        if k:
            prev = out[k - 1]
            # the recogniser heard it straight after the last word: a leap means it was matched to other sound
            if w[0] - prev[1] > 1.5 and ws[k][0] - ws[k - 1][1] < 0.5:
                w[0], w[1] = prev[1], prev[1] + 0.3
            w[0] = max(w[0], prev[0])
            w[1] = max(w[1], w[0])
    return out


def to_cues(ws, timed: bool, max_chars=74, max_dur=6.0):
    cues, cur = [], []

    def flush(n=None):
        nonlocal cur
        n = n or len(cur)
        x, cur = cur[:n], cur[n:]
        if x:
            s = re.sub(r"\s+", " ", text(x)).replace("|", " ")
            end = min(x[-1][1], x[-1][0] + 2)
            if not cues or END.search(cues[-1].src):
                s = s[:1].upper() + s[1:]
            cues.append(Cue(x[0][0], max(end, x[0][0] + 0.3) if timed else None, s))

    for w in ws:
        if not norm(w[2]):
            continue
        if cur:
            gap, prev = w[0] - min(cur[-1][1], cur[-1][0] + 2), text(cur)
            if END.search(prev) or gap > (0.9 if len(prev) > 25 else 1.6):
                flush()
            elif len(prev) + len(w[2]) > max_chars or w[1] - cur[0][0] > max_dur:
                # too long: break after the last comma, or the widest pause, in the second half
                half = range(max(1, len(cur) // 3), len(cur))
                comma = [i for i in half if cur[i - 1][2].rstrip()[-1:] in ",;:—"]
                pause = max(half, key=lambda i: cur[i][0] - cur[i - 1][1], default=len(cur))
                flush(comma[-1] if comma else pause)
        cur.append(w)
    while cur:
        flush()
    return cues


def draft(p):
    if p.path("script.txt").exists():
        print("  script.txt exists, keeping it (delete it to redo the draft)")
        return
    A, B, P = (words(p, k) for k in "ABP")
    ac = Acoustic.load(p)
    ws, doubts = merge(A, B, P, ac)
    if ac:
        ws = retime([list(w) for w in ws if norm(w[2])], ac)
    from . import guide

    old = guide.load(p)
    cues = guide.cues_from(p, old, ws) if old else to_cues(ws, timed=ac is None)
    write_script(p, cues)
    p.path("doubts.txt").write_text(
        "# Places where the recognisers disagree and the sound does not settle it.\n"
        "# time | readings, best first, with how much worse each one fits (0 = the one in script.txt)\n"
        + "".join(f"{clock(t)} | {s}\n" for t, s in doubts))
    print(f"  {len(cues)} lines, {len(doubts)} doubtful passages (doubts.txt)")
