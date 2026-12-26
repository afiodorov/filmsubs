"""Cue timing, line breaking, SRT reading/writing and the checks."""
import re
from dataclasses import dataclass

from .align import align_cues, norm
from .asr import words
from .project import clock, read_script

WEAK = set(
    "a al ante con de del el la las los lo un una unos unas y e o u que en por para su sus mi mis tu tus se me te "
    "le les nos no es muy más si sin como cuando donde and or the an of to in on at for with my your his her our "
    "is are was that i you he she we they it if but because le du des et à au aux ce der die das und zu il di da "
    "os as um uma do dos em".split())


@dataclass
class Out:
    start: float
    end: float
    lines: list[str]


def plain(s: str) -> str:
    return re.sub(r"<[^>]+>", "", s)


def wrap(s: str, n: int) -> list[str] | None:
    """One line, or two broken at the most natural point; None if it does not fit."""
    if len(s) <= n:
        return [s]
    best = None
    for m in re.finditer(" ", s):
        a, b = s[: m.start()], s[m.end() :]
        if len(a) > n or len(b) > n:
            continue
        cost = abs(len(a) - len(b)) * 0.5 + (2 if len(a) > len(b) else 0)
        cost -= 16 if a[-1] in ".?!»…" else 10 if a[-1] in ",;:" else 0
        cost += 14 if a.split()[-1].lower().strip("¿¡«\"'(") in WEAK else 0
        if best is None or cost < best[0]:
            best = (cost, [a, b])
    return best[1] if best else None


def layout(t: str, n: int) -> list[str] | None:
    song = t.startswith("~")
    parts = [x.strip().lstrip("~").strip() for x in t.split("//")]
    if len(parts) > 2:
        return None
    if len(parts) == 2:
        lines = ["- " + x for x in parts]
        if max(map(len, lines)) > n:
            return None
    else:
        lines = wrap(parts[0], n)
    return italic(lines) if lines and song else lines


def italic(lines: list[str]) -> list[str]:
    return ("<i>" + "\n".join(lines) + "</i>").split("\n")


def loose(t: str, n: int) -> list[str]:
    """Like layout, but never refuses: for the source transcript, which must not be condensed."""
    for k in (n, n + 10, n + 25):
        if lines := layout(t, k):
            return lines
    lines = ["- " + x.strip() for x in t.lstrip("~").split("//")] if "//" in t else [t.lstrip("~")]
    return italic(lines) if t.startswith("~") else lines


def chars(t: str) -> int:
    """Visible characters, as counted for reading speed."""
    return sum(len(x.strip().lstrip("~")) for x in t.split("//")) + (4 if "//" in t else 0)


def timing(spans, texts, p) -> list[tuple[float, float]]:
    """Start just before the voice, stay long enough to read, never overlap; borrow time from neighbours."""
    n = len(spans)
    need = [max(p.min_dur, chars(t) / p.cps + 0.02) for t in texts]
    s = [max(0.0, a - 0.12) for a, _ in spans]
    e = [b + 0.25 for _, b in spans]
    for i in range(1, n):
        s[i] = max(s[i], s[i - 1] + 0.7)
    for i in range(n):
        limit = s[i + 1] - p.gap if i + 1 < n else p.duration
        e[i] = min(limit, max(e[i], s[i] + need[i]))
        if e[i] - s[i] > 7:
            e[i] = max(s[i] + 7, min(e[i], spans[i][1] + 0.25))
    for i in range(n):
        lack = need[i] - (e[i] - s[i])
        if lack > 0.001 and i + 1 < n:
            x = min(lack, 0.45, (e[i + 1] - s[i + 1]) - need[i + 1])
            if x > 0:
                s[i + 1] += x
                e[i] = s[i + 1] - p.gap
                lack = need[i] - (e[i] - s[i])
        if lack > 0.001:
            floor = s[i - 1] + need[i - 1] + p.gap if i else 0.0
            x = min(lack, 0.6, s[i] - floor)
            if x > 0:
                s[i] -= x
                if i:
                    e[i - 1] = min(e[i - 1], s[i] - p.gap)
    return list(zip(s, e))


def stamp(x: float) -> str:
    ms = round(x * 1000)
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def write(path, cues: list[Out]):
    path.write_text("".join(f"{i}\n{stamp(c.start)} --> {stamp(c.end)}\n" + "\n".join(c.lines) + "\n\n"
                            for i, c in enumerate(cues, 1)), encoding="utf-8")


def read(path) -> list[Out]:
    out = []
    raw = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    for i, block in enumerate(re.split(r"\n\n+", raw), 1):
        ls = block.split("\n")
        m = re.fullmatch(r"(\d+):(\d\d):(\d\d),(\d{3}) --> (\d+):(\d\d):(\d\d),(\d{3})", ls[1] if len(ls) > 1 else "")
        if ls[0] != str(i) or not m:
            raise SystemExit(f"{path}: block {i} is not valid SRT: {block[:80]!r}")
        g = [int(x) for x in m.groups()]
        out.append(Out(*(h * 3600 + mi * 60 + s + ms / 1000 for h, mi, s, ms in (g[:4], g[4:])), ls[2:]))
    return out


def build(p) -> list[tuple[int, int, str]]:
    """script.txt -> <target>.srt and <source>.srt. Returns (script index, allowed characters, problem)."""
    cues = read_script(p)
    spans = align_cues(p, cues)
    done = any(c.dst for c in cues)
    texts = [(c.dst or c.src or c.ref) if done else c.src or c.ref for c in cues]
    times = timing([(a, b) for a, b, _ in spans], texts, p)
    write(p.path(f"{p.source}.srt"), [Out(a, b, loose(c.src or c.ref, p.max_line)) for (a, b), c in zip(times, cues)])
    issues = []
    if not done:
        return issues
    out = []
    for i, ((a, b), c) in enumerate(zip(times, cues)):
        room = int(min((b - a) * p.cps, 2 * p.max_line))
        if not c.dst:
            issues.append((i, room, "not translated"))
        elif layout(c.dst, p.max_line) is None:
            issues.append((i, room, f"does not fit two lines of {p.max_line}"))
        elif chars(c.dst) > (b - a) * p.cps + 0.5:
            issues.append((i, room, f"{chars(c.dst)} characters, {room} readable in {b - a:.1f}s"))
        out.append(Out(a, b, loose(c.dst or c.src or c.ref, p.max_line)))
    write(p.path(f"{p.target_code}.srt"), out)
    return issues


def names(t: str) -> bool:
    """A credit such as a company's name reads the same in every language."""
    return all(w[:1].isupper() for w in t.split())


def check(p) -> list[str]:
    """Independent of build: reads the finished file back."""
    f = p.path(f"{p.target_code}.srt")
    cues, script, bad, asked = read(f), read_script(p), [], False
    for i, c in enumerate(cues):
        t, d, e = plain(" ".join(c.lines)), c.end - c.start, []
        if c.end > p.duration + 0.01:
            e.append("ends after the film")
        if i + 1 < len(cues) and c.end > cues[i + 1].start:
            e.append("overlaps the next cue")
        if not 1 <= len(c.lines) <= 2 or not all(plain(x).strip() for x in c.lines):
            e.append(f"{len(c.lines)} lines")
        if max((len(plain(x)) for x in c.lines), default=0) > p.max_line:
            e.append("line too long")
        if sum(len(plain(x)) for x in c.lines) > d * p.cps + 1:
            e.append(f"{sum(len(plain(x)) for x in c.lines) / d:.1f} characters/s")
        if d < p.min_dur * 0.9:
            e.append(f"only {d:.2f}s")
        if len(norm(t)) > 3 and i < len(script) and norm(t) in (norm(script[i].src), norm(script[i].ref)) and not names(t):
            e.append("same as the source")
        joined = " ".join(c.lines)
        if joined.count("<i>") != joined.count("</i>"):
            e.append("unbalanced italics")
        # a sentence may run over two cues: then only one half carries each sign
        whole = not t[:1].islower() and not t.startswith("...") and t.rstrip("\"»)")[-1:] in ".?!" and t[-3:] != "..."
        whole = whole and not asked
        asked = t.count("¿") > t.count("?")  # the next cue ends the question
        if p.target_code == "es" and whole and (t.count("¿") != t.count("?") or t.count("¡") != t.count("!")):
            e.append("¿? or ¡! not paired")
        if e:
            bad.append(f"{i + 1} {clock(c.start)} {', '.join(e)}: {t}")
    return bad


def gaps(p, least=20.0) -> list[str]:
    """Long stretches without subtitles, with whatever any recogniser heard there."""
    f = p.path(f"{p.target_code}.srt")
    cues = read(f if f.exists() else p.path(f"{p.source}.srt"))
    edges = [(0.0, 0.0), *((c.start, c.end) for c in cues), (p.duration, p.duration)]
    heard, out = {k: words(p, k) for k in "ABP"}, []
    for (_, a), (b, _) in zip(edges, edges[1:]):
        if b - a >= least:
            said = [f"{k}: {s}" for k, ws in heard.items()
                    if (s := "".join(w[2] for w in ws if a + 0.3 < w[0] < b - 0.5).strip()[:150])]
            out.append(f"{clock(a)}-{clock(b)} ({b - a:.0f}s) {' | '.join(said) or 'nothing heard'}")
    return out
