# Stage 6B — Fresh analysis workflow

## Production entry point

Vocalis now starts on **Analyse a new song**. It does not select, load, or
display any stored project at startup. Previous results are available only from
the explicit **Previous analyses** view.

The upload flow is:

```text
upload audio
→ create unique project directory
→ create empty workflow manifest
→ create analysis provenance
→ run core processing from the uploaded audio
→ review and confirm machine lyrics
→ run score, technique, emotion and learner-guidance stages
```

## Fresh analysis contract

Production uploads send `fresh_analysis=true`. The local service currently
rejects a production upload that attempts to disable this setting. Each upload
uses a timestamp plus a random nonce, so identical filenames, titles, lyrics,
or audio hashes still create separate project IDs and directories.

Fresh analysis guarantees:

- no previous project output is copied;
- no previous corrected lyric is copied;
- no previous alignment, score, MIDI, emotion, technique, or guidance artifact
  is copied;
- no semantic annotation database is queried;
- no Stage 5E experimental output is used;
- an incomplete project is never resumed implicitly;
- shared pretrained checkpoints remain reusable.

An identical audio hash can produce a non-blocking duplicate notice. This
notice never enables result reuse.

## Storage and history

Projects remain under `data/projects/`. Storage retains earlier analyses; it is
not an analysis cache. Opening an old project requires the user to choose
**Open result** in **Previous analyses**.

Deletion requires confirmation in the interface. The backend validates that
the resolved directory is an immediate child of `data/projects/` and refuses
to delete an analysis while its processing job is active.

## Provenance

Every new production upload creates:

```text
data/projects/<project_id>/analysis_provenance.json
```

It records:

- project ID, creation time, original filename and audio SHA-256;
- the fresh-analysis and no-reuse guarantees;
- duplicate-audio notices without reuse;
- configured model backends and checkpoints;
- every recorded pipeline stage and its status;
- project-local source paths and hashes for final artifacts;
- whether lyrics are machine-generated, machine-confirmed, or user-corrected.

The provenance record is separate from `project.json` and
`working/pipeline_status.json`, preserving the existing project and workflow
formats.

## Preserved behaviour

This redesign does not change source separation, Basic Pitch, Whisper,
GoEmotions, CNN inference, recommendation scoring, score generation, Stage 5F
guidance rules, audio playback, static MusicXML rendering, phrase seeking, or
download behaviour.

