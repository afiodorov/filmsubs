import json

import numpy as np
import pytest

from filmsubs import cli, compare, draft, guide, llm, media, retime, srt
from filmsubs.align import Acoustic, norm
from filmsubs.project import Cue, Project, clock, format_script, parse_script


@pytest.fixture
def p(tmp_path):
    p = Project(tmp_path, "film.mkv", "en", "Castilian Spanish", "es", 60.0)
    p.save()
    return p


def w(t, s, d=0.3):
    return [t, t + d, " " + s, 0.9]


def seq(s, t=0.0):
    return [w(t + i * 0.4, x) for i, x in enumerate(s.split())]


def test_script_round_trip():
    cues = [Cue(1.0, None, "Hi. // Hey.", "Hola. // Eh."), Cue(65.25, 70.0, "~La la", "~La la")]
    again = parse_script(format_script(cues))
    assert [(c.src, c.dst) for c in again] == [(c.src, c.dst) for c in cues]
    assert again[1].end == 70.0 and clock(119.97) == "2:00.0"


@pytest.mark.parametrize("bad", ["1:00|a|b|c|d", "x|a|b", "1:00|a|b\n0:30|c|d"])
def test_script_errors(bad):
    with pytest.raises(SystemExit):
        parse_script(bad)


def test_wrap_prefers_sentence_break_and_refuses_overflow():
    assert srt.wrap("No me lo creo. Eres tú quien lo ha hecho todo mal.", 42)[0] == "No me lo creo."
    assert srt.wrap("x" * 50, 42) is None
    assert srt.layout("~la la", 42) == ["<i>la la</i>"]
    assert srt.layout("uno // dos", 42) == ["- uno", "- dos"]
    assert srt.layout("a // b // c", 42) is None


def test_timing_never_overlaps(p):
    rng = np.random.default_rng(1)
    t = np.cumsum(rng.uniform(0.3, 3, 25))
    spans = [(float(a), float(a) + 0.4) for a in t]
    out = srt.timing(spans, ["una frase de prueba"] * 25, p)
    assert all(a[1] <= b[0] + 1e-9 for a, b in zip(out, out[1:]))
    assert all(b > a for a, b in out) and out[-1][1] <= p.duration


def test_build_and_check(p):
    p.path("script.txt").write_text(
        "0:01.0-0:03.0|Good morning.|Buenos días.\n"
        "0:04.0-0:04.5|Too fast.|Esta frase es demasiado larga para leerla a tiempo.\n"
        "0:05.0-0:07.0|Bye now everyone here.|Bye now everyone here.\n")
    assert [i for i, _, _ in srt.build(p)] == [1]
    bad = srt.check(p)
    assert any("characters/s" in b for b in bad) and any("same as the source" in b for b in bad)
    assert len(srt.read(p.path("es.srt"))) == 3
    assert not any("0:01" in b for b in bad)


def test_merge_votes_without_ctc():
    A, B, P = seq("I did not hid her"), seq("I did not hit her"), seq("I did not hit her")
    assert "hit" in draft.text(draft.merge(A, B, P, None)[0])


def test_merge_keeps_agreeing_text_and_borrows_punctuation():
    out, doubts = draft.merge(seq("hello there my friend"), [], seq("Hello there. My friend."), None)
    assert norm(draft.text(out)) == "hello there my friend".split() and not doubts
    assert draft.text(out) == "hello there. my friend."


def test_long_disagreement_is_split_in_time():
    a, b = seq("one two", 0), seq("three four", 40)
    assert len(list(draft.clusters(a, b, None))) == 2


def test_cues_break_at_sentences_and_pauses():
    c = draft.to_cues(seq("Hi there. How are you?") + seq("late words", 9), timed=False)
    assert [x.src for x in c] == ["Hi there.", "How are you?", "Late words"]


def acoustic():
    vocab = {0: " ", 1: "a", 2: "b", 3: " a", 4: " b"}
    post = np.full((50, 6), -12.0, np.float32)
    post[:, 5] = -0.01
    for f, k in ((10, 3), (12, 2), (30, 4)):  # says "ab" at 0.8 s and "b" at 2.4 s
        post[f] = -12
        post[f, k] = -0.01
    return Acoustic(post, vocab)


def test_ctc_scoring_and_alignment():
    ac = acoustic()
    assert ac.score(0, 4, "ab b") > ac.score(0, 4, "ab a") > -1e8
    (s0, _, _), (s1, _, _) = ac.align([(0.5, "ab"), (2.0, "b")], 0, 4)
    assert s0 == pytest.approx(0.8) and s1 == pytest.approx(2.4)


def test_answer_parsing_ignores_chatter():
    got = llm.lines_of("Sure!\n1|Hola | tú\n 2 |Adiós\n9|no\n3|\n", {1, 2, 3})
    assert got == {1: "Hola / tú", 2: "Adiós"}
    assert llm.lines_of("1|~*Dime*", {1}) == {1: "~Dime"}


def test_translate_with_a_stub_engine(p):
    p.path("script.txt").write_text("0:01.0-0:03.0|Hello.|\n0:04.0-0:06.0|Kept.|Ya estaba.\n")
    p.path("glossary.md").write_text("none\n")
    p.engine = r"sed -n 's/^\([0-9]*\)|[0-9]*|Hello\.$/\1|Hola./p'"
    llm.translate(p)
    assert "Hello.|Hola." in p.path("script.txt").read_text()
    assert "Kept.|Ya estaba." in p.path("script.txt").read_text()


def test_audio_track_choice():
    s = lambda i, lang, title="": dict(index=i, codec_type="audio", tags=dict(language=lang, title=title))
    info = dict(streams=[s(1, "spa"), s(2, "eng", "Commentary"), s(3, "eng")])
    assert media.pick_audio(info, "en")["index"] == 3


def test_centre_extraction_keeps_dialogue_and_drops_wide_sound():
    t = np.arange(media.SR * 2) / media.SR
    voice, wide = np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 2000 * t)
    y = media.extract_centre(np.stack([voice + wide, voice - wide], 1).astype("f4") * 0.3, block=media.SR)
    f = abs(np.fft.rfft(y))
    assert f[600] > 20 * f[4000]
    assert np.allclose(y[4000:-4000], 0.3 * voice[4000:-4000], atol=0.02)


def test_project_file_has_no_folder_path(p):
    assert "dir" not in json.loads(p.path("project.json").read_text())


def test_joined_lines(p):
    p.path("script.txt").write_text("0:01.0-0:01.5|Okay?|\n0:01.6-0:02.0|Okay.|\n0:04.0-0:06.0|Bye.|\n")
    p.path("glossary.md").write_text("none\n")
    p.engine = "echo '0+1|¿Vale? // Vale.'; echo '2|Adiós.'"
    llm.translate(p)
    assert p.path("script.txt").read_text() == (
        "0:01.0-0:02.0|Okay? // Okay.|¿Vale? // Vale.\n0:04.0-0:06.0|Bye.|Adiós.\n")


def test_pairs_must_be_neighbours_and_not_overlap():
    assert llm.pairs_of("1+2|a\n2+3|b\n5+7|c", {1, 2, 3, 5, 7}) == {1: "a"}


def test_question_may_span_two_cues(p):
    p.path("script.txt").write_text("0:01.0-0:03.0|Where|¿Dónde está\n0:03.0-0:05.0|is it?|mi dinero?\n"
                                    "0:06.0-0:08.0|What?|Qué?\n")
    srt.build(p)
    assert len(srt.check(p)) == 1


GUIDE = """1
00:00:01,000 --> 00:00:03,000
-Good morning.
-Hello.

2
00:00:05,000 --> 00:00:07,000
<i>Where are you
going?</i>

3
00:00:20,000 --> 00:00:22,000
[door slams]
"""


def test_guide_parsing():
    c = guide.parse(GUIDE)
    assert [(x.t, x.end, x.ref) for x in c] == [(1, 3, "Good morning. // Hello."), (5, 7, "Where are you going?")]
    assert guide.clean("♪ La la ♪") == "~La la" and guide.clean("- Hi there") == "Hi there"
    assert parse_script(format_script(c)) == c


def test_guided_draft_and_translation(p):
    p.source, said = "cs", seq("dobré ráno", 1.2) + seq("kam jdeš", 5.2) + seq("to vynechali úplně", 12)
    p.path("A0.json").write_text(json.dumps(said + seq("vymyšleno nad hudbou", 40)))
    p.path("B0.json").write_text(json.dumps(said))
    (p.dir / "film.srt").write_text(GUIDE)
    p.media, p.guide = str(p.dir / "film.mkv"), str(p.dir / "film.srt")
    draft.draft(p)
    c = parse_script(p.path("script.txt").read_text())
    assert [x.src for x in c] == ["dobré ráno", "kam jdeš", "To vynechali úplně"]  # the invention is gone
    assert c[1].ref == "Where are you going?" and c[2].ref == ""
    p.path("glossary.md").write_text("none\n")
    p.engine = "echo '0|Buenos días. // Hola.'; echo '1|¿Adónde vas?'; echo '2|-'"
    llm.translate(p)
    assert [x.dst for x in parse_script(p.path("script.txt").read_text())] == ["Buenos días. // Hola.", "¿Adónde vas?"]
    assert not srt.build(p) and not srt.check(p)


def test_a_subtitled_line_is_never_dropped(p):
    p.path("script.txt").write_text("0:01.0-0:03.0|x||Hello.\n0:04.0-0:05.0|y|Ya.|Yes.\n")
    p.path("glossary.md").write_text("none\n")
    p.engine = "echo '0|-'"
    llm.translate(p)
    assert len(srt.build(p)) == 1


@pytest.mark.parametrize("scale,shift", [(1.0, 0.0), (1.0, 12.0), (25 / 23.976, -4.0)])
def test_sync(scale, shift):
    t = np.cumsum(np.random.default_rng(3).uniform(2, 12, 500))
    cues = [Cue(a, a + 1.5, "") for a in t]
    ws = [[a * scale + shift, a * scale + shift + 1, " x", 1] for a in t if a * scale + shift > 0]
    k, s = guide.sync(cues, ws, ws[-1][1] + 10)
    assert k == pytest.approx(scale) and s == pytest.approx(shift, abs=0.5)


def test_delivery_never_overwrites_other_files(p, tmp_path):
    p.media, out = str(tmp_path / "film.mkv"), tmp_path / "film.es.srt"
    p.path("es.srt").write_text("one")
    cli.deliver(p)
    p.path("es.srt").write_text("two")
    cli.deliver(p)
    assert out.read_text() == "two"
    out.write_text("edited by hand")
    cli.deliver(p)
    assert out.read_text() == "edited by hand"


def test_small_lag_that_drifts_is_found():
    t = np.arange(100) * 6.0
    late = guide.lag([Cue(a + 0.2 + a / 2000, a + 2, "") for a in t], [[a, a + 1, " x", 1] for a in t])
    assert late[0] == pytest.approx(0.2, abs=0.08) and late[-1] == pytest.approx(0.5, abs=0.08)


def test_question_that_ends_with_another_speaker(p):
    p.path("script.txt").write_text("0:01.0-0:03.0|a|Mamá, ¿sabías que\n0:03.0-0:06.0|b|un hombre voló? // Bien, bien.\n"
                                    "0:07.0-0:09.0||Total HelpArt Film Company|Total HelpArt Film Company\n")
    srt.build(p)
    assert not srt.check(p)


def test_review_cannot_break_a_line_that_fits(p):
    p.path("script.txt").write_text("0:01.0-0:05.0|x|Uno. // Dos.\n")
    p.path("glossary.md").write_text("none\n")
    p.engine = "echo '0|Uno. // Dos. // Y tres.'"
    llm.review(p)
    assert parse_script(p.path("script.txt").read_text())[0].dst == "Uno. // Dos."


@pytest.mark.parametrize("scale,shift", [(1.0, -5.78), (25 / 23.976, 3.3)])
def test_retime_finds_the_offset(scale, shift):
    t = 10 + np.cumsum(np.random.default_rng(3).uniform(2, 12, 500))
    cues = [Cue(a, a + 1.5, "") for a in t]
    ref = [[a * scale + shift, (a + 1.5) * scale + shift, "", 1] for a in t]
    k, s, left = retime.fit(cues, ref, ref[-1][1] + 10)
    assert k == pytest.approx(scale) and s == pytest.approx(shift, abs=0.05) and max(map(abs, left)) < 0.1


def test_retime_changes_only_the_stamps():
    raw = "1\n00:00:10,000 --> 00:00:12,500\n<i>¿Qué?</i>\n- No [ríe]\n"
    assert retime.move(raw, 1.0, -5.78) == raw.replace("10,000", "04,220").replace("12,500", "06,720")
    assert retime.decode("¿Qué?".encode("cp1252")) == "¿Qué?"


def test_compare_windows_cover_the_film_and_prefer_dialogue():
    cues = [Cue(t, t + 1, "", ref="x") for t in [10, 100, 102, 104, 300, 500, 502, 900, 1000, 1002, 1004]]
    at = compare.windows(cues, 2)
    assert at == [99, 999]
    assert compare.windows([], 3) == [] and compare.windows(cues[:1], 3) == [9]


def test_compare_rows_are_in_order_of_time():
    cues = [Cue(9, 10, "", ref="antes"), Cue(12, 13, "", ref="Hola.\nAdiós."), Cue(50, 51, "", ref="luego")]
    assert compare.rows(10, [(11.6, "Hello. Bye.")], cues) == ["0:11.6 heard  Hello. Bye.", "0:12.0   sub  Hola. / Adiós."]


def test_muxed_subtitles_are_stored_next_to_their_picture(p, tmp_path):
    def subs(name, at):
        srt.write(tmp_path / name, [srt.Out(t, t + 1, ["x"]) for t in at])
        return str(tmp_path / name)

    film, out = tmp_path / "in.mkv", tmp_path / "out.mkv"
    media._ffmpeg("-f", "lavfi", "-i", "testsrc=s=64x64:r=5:d=300", "-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
                  "-i", subs("sparse.srt", [1, 280]), "-map", 0, "-map", 1, "-map", 2, "-t", 300, "-c:v", "mpeg4", film)
    p.media, p.audio_stream = str(film), 1
    media.mux(p, tmp_path / subs("new.srt", [1, 60, *range(100, 290, 3)]), out)
    late = media.stored_late(out)[3]
    assert len(late) == 66 and max(late) < 1
