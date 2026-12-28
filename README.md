# filmsubs

Film in, translated `.srt` out.

```bash
filmsubs film.mkv
```

That writes `film.es.srt` next to the film, where players find it by themselves. The spoken language is detected and
the target defaults to Latin American Spanish; for another, add `--target "Brazilian Portuguese" --target-code pt`. With
`--mux` you also get `film.es.mkv`, a copy with the subtitles inside, switched on by default.

Speech recognition, timing and checking run on your own machine and cost no tokens. A language model is used only
to translate, to shorten lines that cannot be read in time, and for one review of the whole film. It is called
through `codex` or `claude`, whichever you are logged in to.

## Films that already have subtitles

Subtitles in any language, as a text track of the film or a file next to it (`film.srt`, `film.en.srt`), are used as a
guide, not as the source. A Czech film with English subtitles is translated from the Czech that is spoken: the English
ones supply the cues, the timing and the sense of each scene, and tell the translator which hearing is right. Speech
they left out is added when a second recogniser confirms it (listed in `left-out.txt`). Files that are out of step, or
made for another frame rate, are shifted to match the voices.

`--subs FILE` names the guide, and `--subs none` ignores existing subtitles. Picture subtitles (Blu-ray, DVD) cannot
be read.

## Only fixing the timing

If you already have finished subtitles that are out of step, this moves them and changes nothing else:

```bash
filmsubs align film.mkv subtitles.srt --mux
```

It finds the shift, and the scale if they were made for another frame rate, from the film's own text subtitles, or from
where people speak if there are none. It writes `film.es.srt` (`--code` for another language) and, with `--mux`,
`film.es.mkv`. No tokens, no transcription, about a minute. Subtitles for a different cut need more than one shift; it
warns about those.

To judge finished subtitles before keeping them, print what is said next to what they say:

```bash
filmsubs compare film.mkv film.es.srt                      # 8 windows of 28 s, spread over the film
filmsubs compare film.mkv film.es.srt --at 12:34 63:10     # or where you choose
```

This runs Whisper on those windows only and costs no tokens. The language is detected for each window, so films that
switch languages work. The first argument can also be just the audio track, which is quicker to copy to a faster machine.

## Subtitles that are in the file but do not show

```bash
filmsubs stored film.mkv
```

Players read a film in order, so subtitles stored long after their picture are skipped, though their number and times
look right. This counts them per track. Plain `ffmpeg` can cause it when it adds subtitles to a film with sparse tracks:
pass `-max_interleave_delta 0`, as `--mux` does.

## What it does

| Step | Result | Tokens |
|---|---|---|
| **Extract** | Picks the audio track in the spoken language and makes three mixes: plain, levelled, and dialogue only (the centre channel of a 5.1 track, or what left and right share in stereo) | none |
| **Transcribe** | Whisper large-v3 twice (levelled audio, and raw audio with voice detection), plus Parakeet on the dialogue mix | none |
| **Draft** | Compares the three transcripts word by word. Disagreements are scored against the sound itself, which exposes plausible inventions. Writes `script.txt`, and lists what stays uncertain in `doubts.txt` | none |
| **Translate** | Makes a glossary from the full transcript, then translates in blocks, each line with the number of characters that can be read in its time. Joins rapid exchanges into two-speaker cues | yes |
| **Fit** | Aligns every line to the voice, breaks lines, and rewrites only the lines that do not fit | few |
| **Review** | One reader sees the whole film and returns corrections, logged in `review.log` | yes |
| **Check** | Reads the finished file back: overlaps, line length, reading speed, untranslated lines, long gaps and what was heard in them | none |

Every step saves its result in `film.subs/` and skips work already done, so an interrupted run continues where it
stopped.

## Install

Needs Python 3.11+, `ffmpeg`, and `codex` or `claude`, logged in.

```bash
uv tool install git+https://github.com/afiodorov/filmsubs
```

The first run downloads about 4 GB of speech models. An NVIDIA GPU is used for Whisper if CTranslate2 finds one.
On a 12-core CPU, transcribing a 100-minute film takes about 40 minutes.

## Correcting

`script.txt` is the only file to edit. One cue per line:

```
12:34.5|What are you doing here?|¿Qué haces aquí?
12:36.0|Nothing. // Liar.|Nada. // Mentiroso.
40:02.1-40:06.0|~La la la|~La, la, la
41:10.0-41:12.5|Kam jdeš?|¿Adónde vas?|Where are you going?
```

The optional last column is what the existing subtitles said.
` // ` separates two speakers, `~` marks song lyrics (italics), and an end time fixes the timing by hand. Then:

```bash
filmsubs build film.subs      # rebuild the .srt files, list lines that do not fit
filmsubs check film.subs
filmsubs score film.subs 12:34 12:37 "what are you doing here" "what are you hearing"
```

`score` compares readings by sound alone; 0 is the best fit, and a gap of more than about 5 is strong evidence.

To steer the translation, run the steps separately and edit `glossary.md` in between, or write it yourself first:

```bash
filmsubs init film.mkv          # takes the same options as above
filmsubs draft film.subs
filmsubs translate film.subs    # keeps an existing glossary.md, and any line already translated
filmsubs review film.subs
```

## Options

- `--engine` or `FILMSUBS_ENGINE`: `codex`, `claude`, `codex:MODEL`, `claude:MODEL`, or any shell command that reads
  a prompt on stdin and prints the answer.
- `film.subs/tokens.log` holds the tokens Codex reported for each call.
- `max_line` (42), `cps` (17 characters per second), `min_dur` and `gap`: in `film.subs/project.json`.

## Limits

- The scoring and alignment model covers **English** speech. For other languages the drafts are merged by vote and
  timed by the recognisers, which is less exact, unless existing subtitles guide them. Parakeet covers 25 European languages; for the rest, only the two
  Whisper passes are compared.
- Nobody listens to the film. Shouting, crowds and singing over loud music are where the errors will be: look at
  `doubts.txt`. On the one film it was measured on, the merged draft had 5.3% word errors against a hand-corrected
  transcript, and the best single model 7.1%. The merge was tuned on that same film, so expect somewhat worse.
- Speakers are not identified from the sound: the translator infers them from the dialogue when it joins short lines.
- The transcript and the film's file name are sent to the translation engine you choose. The audio never leaves your
  machine. With Codex, the glossary step may search the web to check names; every other call has no web, shell or
  browser.
- A two-hour Czech film guided by its English subtitles took 40 minutes to transcribe on a 12-core CPU, 10 minutes to
  translate and review, and about 290,000 Codex tokens. A reader who then compared the lines with what was heard still
  changed about a dozen of 1,000, so read the result if you care about the film.
- Subtitles of a film are a derivative work: check what you may do with them before sharing them.

## Development

```bash
uv venv && uv pip install -e . pytest ruff
.venv/bin/pytest && .venv/bin/ruff check .
```

MIT licence.
