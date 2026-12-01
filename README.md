# Vocalis — AI-Assisted Vocal Learning

> A local, privacy-conscious application that turns an English song into an
> editable lead-vocal score, timed lyrics, and beginner-friendly singing
> guidance.

**Final Year Project — Lai Lok Ze**

## The problem

Learning from a recorded song normally means switching between a lyric video,
audio player, score, and generic vocal advice. Vocalis brings those activities
into one guided workflow. It isolates the lead vocal, produces a reviewable
transcription, aligns confirmed lyrics to time, and shows concise coaching next
to the relevant lyric.

## What users can do

1. Upload an English audio file.
2. Receive isolated vocal and accompaniment stems.
3. Review and correct machine-generated lyrics before downstream analysis.
4. Download lead-vocal MIDI and MusicXML with corrected lyrics.
5. Follow karaoke-style lyric highlighting during playback.
6. Open small coaching marks on lyric words or spans for practical singing
   guidance.
7. Reopen earlier analyses without reusing their outputs in a new analysis.

## End-to-end workflow

```text
Upload English song
  → canonical audio + vocal separation
  → note candidates, beat/key analysis, lyric draft
  → user review and lyric confirmation
  → word alignment + MusicXML/MIDI score generation
  → technique/register evidence + emotion context + vocal dynamics
  → conservative learner guidance in Guided Lyrics
```

The review step is intentional: automatic singing transcription is useful, but
confirmed lyrics are a safer basis for alignment, interpretation, and coaching.

## Technical contribution

| Area | Implementation |
| --- | --- |
| Workflow engineering | Project-based local pipeline with artifacts, workflow states, provenance, retries, and duplicate-job prevention. |
| Technique analysis | Custom PyTorch CNN using log-mel vocal-audio features and nine independently scored outputs. |
| Multi-dataset learning | VocalSet and English GTSinger data combined with partial-label masking, so absent labels are not treated as negative examples. |
| Music understanding | Vocal isolation, note post-processing, beat/key analysis, lyric-to-note alignment, and MusicXML/MIDI creation. |
| Learner guidance | Deterministic, constrained recommendations that combine lyric quality, contextual emotion signals, musical feasibility, vocal evidence, and safety rules. |
| Local product | React/TypeScript frontend; Python 3.11 backend; versioned score exports; Windows-safe atomic persistence. |

## AI and audio stack

- **HTDemucs** — lead-vocal/accompaniment separation.
- **Spotify Basic Pitch** — initial pitch and note candidates, refined by custom
  filtering and quantisation.
- **Faster-Whisper + WhisperX** — editable lyric draft followed by word-level
  alignment of user-confirmed lyrics.
- **Custom PyTorch CNN** — analysis of separated vocal audio for belt, breathy,
  straight tone, vibrato, vocal fry, mixed voice, falsetto, pharyngeal quality,
  and glissando.
- **GoEmotions** — local contextual emotion evidence for confirmed lyric
  phrases; used as auxiliary evidence rather than literary truth.
- **music21 + MusicXML** — downloadable lead-vocal notation and MIDI.

## Validation and responsible design

- The technique model used singer-independent splits where dataset identity
  information allowed it. Combined held-out macro-F1: **0.5185**. Performance
  varies across classes, so the product uses per-class thresholds and can
  withhold weak predictions.
- Initial UAT with three testers averaged **4.69 / 5**: **4.90 / 5** for
  interface/usability and **4.48 / 5** for functionality/usefulness.
- User lyric correction, uncertainty states, conservative recommendation rules,
  and vocal-safety warnings are deliberate parts of the product design.

## Repository notes

This public portfolio edition intentionally excludes copyrighted songs, lyric
transcripts, processed user projects, research datasets, local environments,
third-party model caches, and secrets. The included calibrated CNN checkpoint
is project-owned and supplied only to demonstrate the architecture; the larger
third-party models download separately during local setup.

Vocalis is an educational prototype, not professional vocal-health advice or a
replacement for a qualified vocal coach.

## Local setup

This project was tested on Windows 11 with Python 3.11, Node.js 22+, FFmpeg,
and an NVIDIA RTX 3060 Ti (8 GB). A GPU is strongly recommended.

1. Install Python 3.11, Node.js, and FFmpeg.
2. Create the main environment and install the pinned dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu126 -r requirements-current-pc.txt
   ```

3. Create the isolated WhisperX environment:

   ```powershell
   py -3.11 -m venv .venv-whisperx
   .\.venv-whisperx\Scripts\python.exe -m pip install --upgrade pip
   .\.venv-whisperx\Scripts\python.exe -m pip install torch==2.8.0+cu126 torchaudio==2.8.0+cu126 --index-url https://download.pytorch.org/whl/cu126
   .\.venv-whisperx\Scripts\python.exe -m pip install -r requirements-whisperx.txt
   ```

4. Install frontend dependencies:

   ```powershell
   Set-Location frontend
   npm.cmd install
   Set-Location ..
   ```

5. Launch locally:

   ```powershell
   .\start-vocalis-local.bat
   ```

   Open `http://localhost:3000`.

The first analysis needs internet access to download applicable third-party
weights. Use only audio and lyrics you are permitted to process.

## Portfolio summary

> **Vocalis** is a local AI-assisted vocal-learning application I built for my
> Final Year Project. It transforms an English song into reviewable lyrics,
> lead-vocal notation, and lyric-centred singing guidance by combining source
> separation, automatic transcription, a custom vocal-technique CNN,
> contextual emotion evidence, and conservative coaching rules.

