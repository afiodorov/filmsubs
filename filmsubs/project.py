"""A project is a folder next to the film holding every intermediate file, so each step can resume."""
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DEFAULTS = dict(max_line=42, cps=17.0, min_dur=1.0, gap=0.04)


@dataclass
class Project:
    dir: Path
    media: str
    source: str  # ISO 639-1 code of the spoken language
    target: str  # free text for the translator, e.g. "Latin American Spanish"
    target_code: str
    duration: float
    audio_stream: int = 0
    centre: str = "stereo"  # how the dialogue channel was obtained: fc | stereo | mono
    engine: str = "auto"
    guide: str = "auto"  # existing subtitles to follow: auto | none | a file
    max_line: int = DEFAULTS["max_line"]
    cps: float = DEFAULTS["cps"]
    min_dur: float = DEFAULTS["min_dur"]
    gap: float = DEFAULTS["gap"]

    def path(self, name: str) -> Path:
        return self.dir / name

    def save(self):
        d = asdict(self)
        d.pop("dir")
        self.path("project.json").write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, d) -> "Project":
        d = Path(d)
        f = d / "project.json"
        if not f.exists():
            raise SystemExit(f"{d} is not a filmsubs project (no project.json); run `filmsubs init` first")
        raw = json.loads(f.read_text())
        return cls(dir=d, **{k.name: raw[k.name] for k in fields(cls) if k.name in raw})


@dataclass
class Cue:
    """One line of script.txt: `m:ss.s[-m:ss.s]|source|translation[|existing subtitle]`.

    ` // ` separates two speakers, a leading `~` marks lyrics (italics), and an end time
    fixes the timing instead of letting the aligner find it. `ref` is what subtitles that already
    existed say there, in whatever language they are.
    """

    t: float
    end: float | None
    src: str
    dst: str = ""
    ref: str = ""


def clock(t: float) -> str:
    t = round(t, 1)
    return f"{int(t // 60)}:{t % 60:04.1f}"


def seconds(s: str) -> float:
    m, _, r = s.strip().partition(":")
    return int(m) * 60 + float(r)


def parse_script(text: str) -> list[Cue]:
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("|")
        if len(f) not in (2, 3, 4) or not re.fullmatch(r"\d+:\d\d(\.\d+)?(-\d+:\d\d(\.\d+)?)?", f[0].strip()):
            raise SystemExit(f"script.txt line {n} is malformed: {line!r}")
        a, _, b = f[0].partition("-")
        c = Cue(seconds(a), seconds(b) if b else None, f[1].strip(), *(x.strip() for x in f[2:]))
        if out and c.t < out[-1].t:
            raise SystemExit(f"script.txt line {n} goes back in time: {line!r}")
        out.append(c)
    return out


def format_script(cues: list[Cue]) -> str:
    return "".join(
        f"{clock(c.t)}{'-' + clock(c.end) if c.end is not None else ''}|{c.src}|{c.dst}{'|' + c.ref if c.ref else ''}\n" for c in cues
    )


def read_script(p: Project) -> list[Cue]:
    return parse_script(p.path("script.txt").read_text())


def write_script(p: Project, cues: list[Cue]):
    p.path("script.txt").write_text(format_script(cues))
