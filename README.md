# filmsubs

Film in, translated `.srt` out.

```bash
filmsubs run film.mkv --source en --target "Castilian Spanish" --target-code es
filmsubs mux film.subs film.es.mkv
```

Speech recognition, timing and checking run on your own machine and cost no tokens. A language model is used only
to translate, to shorten lines that cannot be read in time, and for one review of the whole film. It is called
through `codex` or `claude`, whichever you are logged in to.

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
```

` // ` separates two speakers, `~` marks song lyrics (italics), and an end time fixes the timing by hand. Then:

```bash
filmsubs build film.subs      # rebuild the .srt files, list lines that do not fit
filmsubs check film.subs
filmsubs score film.subs 12:34 12:37 "what are you doing here" "what are you hearing"
```

`score` compares readings by sound alone; 0 is the best fit, and a gap of more than about 5 is strong evidence.

To steer the translation, run the steps separately and edit `glossary.md` in between, or write it yourself first:

```bash
filmsubs init film.mkv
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
  timed by the recognisers, which is less exact. Parakeet covers 25 European languages; for the rest, only the two
  Whisper passes are compared.
- Nobody listens to the film. Shouting, crowds and singing over loud music are where the errors will be: look at
  `doubts.txt`. On the one film it was measured on, the merged draft had 5.3% word errors against a hand-corrected
  transcript, and the best single model 7.1%. The merge was tuned on that same film, so expect somewhat worse.
- Speakers are not identified from the sound: the translator infers them from the dialogue when it joins short lines.
- The transcript is sent to the translation engine you choose. The audio never leaves your machine.
- Subtitles of a film are a derivative work: check what you may do with them before sharing them.

## Development

```bash
uv venv && uv pip install -e . pytest ruff
.venv/bin/pytest && .venv/bin/ruff check .
```

MIT licence.
