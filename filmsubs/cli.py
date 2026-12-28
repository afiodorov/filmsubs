import argparse
import os
import sys
import time
from pathlib import Path

from . import __version__, media
from .project import Project


def cmd_init(a):
    f = Path(a.media).resolve()
    if not f.exists():
        raise SystemExit(f"no such file: {f}")
    d = Path(a.dir) if a.dir else f.with_suffix(".subs")
    if (d / "project.json").exists():
        print(f"{d} already exists, continuing with it")
        return Project.load(d)
    info = media.probe(f)
    tr = media.pick_audio(info, a.source)
    if a.audio_stream is not None:
        tr = next((s for s in info["streams"] if s["index"] == a.audio_stream and s["codec_type"] == "audio"), None)
        if not tr:
            raise SystemExit(f"stream {a.audio_stream} is not an audio track")
    d.mkdir(parents=True, exist_ok=True)
    if a.subs not in ("auto", "none"):
        a.subs = str(Path(a.subs).resolve())
    p = Project(d, str(f), a.source, a.target, a.target_code, float(info["format"]["duration"]), tr["index"],
                engine=a.engine, guide=a.subs)
    p.save()
    print(f"project: {d}\naudio: stream {tr['index']}, {media.lang_of(tr)}, {tr.get('channel_layout', '?')}")
    for s in info["streams"]:
        if s["codec_type"] == "subtitle":
            print(f"note: the file already has a subtitle track {s['index']} ({media.lang_of(s)}, {s['codec_name']})")
    return p


def step(name, fn):
    t = time.time()
    print(f"[{name}]", flush=True)
    r = fn()
    print(f"[{name}] done in {time.time() - t:.0f}s", flush=True)
    return r


def do_draft(p, model):
    from . import asr, draft, guide

    step("extract audio", lambda: media.extract(p))
    if p.source == "auto":
        p.source = step("detect language", lambda: guide.detect(p, os.cpu_count() or 2, model))
        p.save()
    step("transcribe", lambda: asr.transcribe(p, model))
    step("draft", lambda: draft.draft(p))


def do_translate(p):
    from . import llm

    step("translate", lambda: llm.translate(p))
    step("fit", lambda: llm.fit(p))


def report(p) -> bool:
    from . import srt

    bad = srt.check(p)
    print(f"{p.path(p.target_code + '.srt')}: {len(srt.read(p.path(p.target_code + '.srt')))} cues, "
          f"{len(bad)} problems")
    print("\n".join(bad))
    print("gaps over 20 s (check that nothing spoken is missing):")
    print("\n".join(srt.gaps(p)) or "none")
    return not bad


def deliver(p):
    """Copy the result next to the film, where players look for it, unless a file that is not ours is there."""
    src, out, ours = p.path(f"{p.target_code}.srt"), Path(p.media).with_suffix(f".{p.target_code}.srt"), p.path("delivered")
    if out.exists() and not (ours.exists() and ours.read_text() == out.read_text()):
        print(f"{out} exists and was not written by this project, or was edited: left alone. The new one is {src}")
        return
    for f in (ours, out):
        f.write_text(src.read_text())
    print(f"delivered: {out}")


def cmd_align(a):
    from . import retime

    film, subs = Path(a.media).resolve(), Path(a.subtitles).resolve()
    for f in (film, subs):
        if not f.exists():
            raise SystemExit(f"no such file: {f}")
    out = Path(a.output).resolve() if a.output else film.with_suffix(f".{a.code}.srt")
    mkv = film.with_suffix(f".{a.code}.mkv")
    for f in (out, *([mkv] if a.mux else [])):
        if f.exists():
            raise SystemExit(f"{f} already exists; not overwriting it")
    info = media.probe(film)
    tr = media.pick_audio(info, a.source)
    out.write_text(retime.align(film, subs, info, tr["index"]), encoding="utf-8")
    print(out)
    if a.mux:
        p = Project(out.parent, str(film), media.lang_of(tr), a.title or subs.stem, a.code,
                    float(info["format"]["duration"]), tr["index"])
        media.mux(p, out, mkv)
        print(mkv)


def cmd_compare(a):
    from . import compare
    from .guide import parse
    from .project import seconds
    from .retime import decode

    film, subs = Path(a.media).resolve(), Path(a.subtitles).resolve()
    for f in (film, subs):
        if not f.exists():
            raise SystemExit(f"no such file: {f}")
    cues = parse(decode(subs.read_bytes()))
    if not cues:
        raise SystemExit(f"no subtitles found in {subs}")
    tr = media.pick_audio(media.probe(film), a.source)
    at = [seconds(t) for t in a.at] if a.at else compare.windows(cues, a.count)
    compare.compare(film, tr["index"], cues, at, a.source, a.model, max(1, (os.cpu_count() or 2) - 1))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and Path(argv[0]).is_file():  # `filmsubs film.mkv` is short for `filmsubs run film.mkv`
        argv.insert(0, "run")
    ap = argparse.ArgumentParser(prog="filmsubs", description="Film in, translated subtitles out.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in [("init", "create the project folder"), ("run", "everything: init, draft, translate, "
                                                               "review, check")]:
        s = sub.add_parser(name, help=text)
        s.add_argument("media")
        s.add_argument("--source", default="auto", help="spoken language, ISO code (default: detected)")
        s.add_argument("--subs", default="auto", help="existing subtitles to use as a guide, in any language: a file, "
                       "auto (a track of the film, or a file next to it) or none")
        s.add_argument("--target", default="Latin American Spanish", help='as told to the translator')
        s.add_argument("--target-code", default="es", help="ISO code for file names and track tags")
        s.add_argument("--audio-stream", type=int, help="ffprobe stream index, if the automatic choice is wrong")
        s.add_argument("--dir", help="project folder (default: next to the film, <film>.subs)")
        s.add_argument("--engine", default="auto", help="codex, claude, codex:MODEL, claude:MODEL or a shell command")
        if name == "run":
            s.add_argument("--model", default="large-v3", help="Whisper model")
            s.add_argument("--mux", action="store_true", help="also write film.<code>.mkv with the subtitles inside")
    for name, text in [("draft", "extract audio, transcribe, merge -> script.txt, doubts.txt"),
                       ("translate", "translate the untranslated lines of script.txt and make them fit"),
                       ("review", "one pass over the whole film for consistency"),
                       ("build", "script.txt -> .srt files, listing lines that do not fit"),
                       ("check", "validate the .srt and list long gaps"),
                       ("score", "compare readings against the sound"), ("mux", "add the subtitles to a copy")]:
        s = sub.add_parser(name, help=text)
        s.add_argument("project")
        if name == "draft":
            s.add_argument("--model", default="large-v3")
        if name == "score":
            s.add_argument("start")
            s.add_argument("end")
            s.add_argument("reading", nargs="+")
        if name == "mux":
            s.add_argument("output")
    s = sub.add_parser("align", help="retime finished subtitles to a film; nothing is transcribed or translated")
    s.add_argument("media")
    s.add_argument("subtitles", help=".srt file, left untouched")
    s.add_argument("-o", "--output", help="default: <film>.<code>.srt next to the film")
    s.add_argument("--code", default="es", help="ISO code of the subtitles, for file names and track tags")
    s.add_argument("--source", default="auto", help="audio language to listen to, if the film has several")
    s.add_argument("--mux", action="store_true", help="also write film.<code>.mkv with the subtitles inside")
    s.add_argument("--title", help="name of the muxed track (default: name of the subtitle file)")
    s = sub.add_parser("compare", help="print speech next to subtitles for a few windows, to judge finished subtitles")
    s.add_argument("media", help="the film, or only its audio track")
    s.add_argument("subtitles", help=".srt file")
    s.add_argument("--at", nargs="+", metavar="TIME", help="window starts, such as 12:34 (default: spread over the film)")
    s.add_argument("--count", type=int, default=8, help="number of windows, if --at is not given")
    s.add_argument("--source", default="auto", help="spoken language (default: detected for each window)")
    s.add_argument("--model", default="large-v3", help="Whisper model")
    s = sub.add_parser("stored", help="find subtitles stored so late in a film file that players skip them")
    s.add_argument("media")
    a = ap.parse_args(argv)
    if a.cmd == "stored":
        late = media.stored_late(a.media)
        for k, x in late.items():
            print(f"track {k}: {len(x)} cues, {sum(d > 1 for d in x)} stored late, worst {max(x):.1f} s")
        if not late:
            print("no subtitle tracks")
        sys.exit(1 if any(d > 1 for x in late.values() for d in x) else 0)
    if a.cmd == "compare":
        cmd_compare(a)
        return
    if a.cmd == "align":
        cmd_align(a)
        return
    if a.cmd == "init":
        cmd_init(a)
        return
    if a.cmd == "run":
        from . import llm

        p = cmd_init(a)
        do_draft(p, a.model)
        do_translate(p)
        if not p.path("review.log").exists():  # so that a second run keeps corrections made by hand
            step("review", lambda: llm.review(p))
        step("fit", lambda: llm.fit(p))
        ok = report(p)
        deliver(p)
        if a.mux:
            out = Path(p.media).with_suffix(f".{p.target_code}.mkv")
            media.mux(p, p.path(f"{p.target_code}.srt"), out)
            print(out)
        sys.exit(0 if ok else 1)
    p = Project.load(a.project)
    if a.cmd == "draft":
        do_draft(p, a.model)
    elif a.cmd == "translate":
        do_translate(p)
    elif a.cmd == "review":
        from . import llm

        step("review", lambda: llm.review(p))
        step("fit", lambda: llm.fit(p))
    elif a.cmd == "build":
        from .project import clock, read_script
        from .srt import build

        cues, issues = read_script(p), build(p)
        for i, _, why in issues:
            print(f"{clock(cues[i].t)} {why}: {cues[i].dst or cues[i].src}")
        print(f"{len(cues)} cues, {len(issues)} problems")
        sys.exit(1 if issues else 0)
    elif a.cmd == "check":
        sys.exit(0 if report(p) else 1)
    elif a.cmd == "score":
        from .align import Acoustic
        from .project import seconds

        ac = Acoustic.load(p)
        if ac is None:
            raise SystemExit("scoring needs the CTC model, which only covers English")
        r = sorted(((ac.score(seconds(a.start), seconds(a.end), x), x) for x in a.reading), reverse=True)
        for s, x in r:
            print(f"{s - r[0][0]:7.1f}  {x}")
    elif a.cmd == "mux":
        media.mux(p, p.path(f"{p.target_code}.srt"), Path(a.output))
        print(f"{a.output} ({os.path.getsize(a.output) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
