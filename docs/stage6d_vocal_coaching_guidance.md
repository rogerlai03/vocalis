# Stage 6D — grounded vocal coaching guidance

## Scope

Stage 6D is a production presentation layer. It converts existing analysis into concise learner actions; it does not retrain a model, change a checkpoint, rescore a Stage 5B recommendation, alter lyrics, or edit the score. Its output is generated after Stage 5F at:

`working/analysis/guidance/vocal_coaching_v1/vocal_coaching_v1.json`

The accompanying audit is `vocal_coaching_quality_report.json` in the same directory.

## Existing vocal-technique model

The current CNN encoder was trained on mel-spectrogram segments from VocalSet and English GTSinger. Training uses a nine-output, partially labelled objective: labels absent from a source corpus are masked instead of being treated as negative examples. VocalSet supplies belt, breathy, straight-tone, vibrato and vocal-fry evidence. GTSinger supplies mixed voice, falsetto, breathy, pharyngeal, vibrato and glissando evidence. Evaluation and calibrated per-class display thresholds are stored with `vocal_multidataset_calibrated.pt`.

At inference, overlapping windows from the separated vocal stem are aggregated into aligned phrase boundaries. The model emits evidence for:

- belt;
- breathy tone;
- straight tone;
- vibrato;
- vocal fry;
- mixed voice;
- falsetto;
- pharyngeal quality;
- glissando.

These labels identify acoustic patterns, not healthy production, exact internal vocal-fold behaviour, or teacher-verified technique. Commercial-song source separation remains out of domain relative to the training recordings.

## Detection is not recommendation

`Detected in the reference vocal` reports only sufficiently supported CNN labels. Weak or review-required evidence is presented as `No clear vocal technique detected`. At most two compatible detected labels are shown; conflicting labels are retained in technical evidence but are not listed to a beginner.

`Suggested learner approach` is selected independently. It must originate from an active Stage 5B recommendation or equivalent explicitly approved evidence and pass the Stage 6D musical and safety gate. A reference singer's detected belt, fry, falsetto or mixed voice therefore does not automatically become learner advice. If no candidate passes, the system gives foundational pitch, rhythm, breath, diction or vowel guidance.

Falsetto and head voice are not treated as identical. The recommendation label `head_or_falsetto_dominant` describes the intended audible lightness while preserving this limitation. Belt is not mapped to chest voice.

## Versioned knowledge base

`app/config/vocal_coaching_v1.json` is the single versioned rule source. Each technique record contains:

- learner-facing name and technique family;
- applicable phrase locations;
- required evidence;
- minimum useful duration;
- pitch-movement requirement;
- compatible emotional directions;
- execution principles;
- common errors;
- practice components;
- safety level;
- contraindicating evidence;
- advanced flag and fallback.

The knowledge base covers straight tone, vibrato, delayed vibrato, breathy tone, two balanced onsets, crescendo, decrescendo, controlled glide/glissando, mixed voice, head- or falsetto-dominant production, belt, brief vocal fry, focused pharyngeal quality, plus foundational natural delivery. No class is globally disabled in Stage 6D.

## Compositional wording

The generator does not choose one complete paragraph. It composes each field from independently selected properties:

1. technique execution principle;
2. actual phrase target or structural location;
3. sustain, pitch-transition, pitch-range or melisma detail;
4. a technique-specific error;
5. a practice component adapted to the aligned word;
6. a safety component when applicable.

Variation is deterministic from the phrase and technique IDs, so reruns remain reproducible. `How to do it` is limited to approximately 35 words. Stage 6C melisma candidates add vowel-shape and connected-note guidance; rejected melismas are ignored. Short vocalisations receive only musical and vocal guidance, never invented lyrical meaning.

## Advanced safeguards

- **Belt:** requires a selected/approved recommendation, sufficient emotion intensity, high musical feasibility, stable duration, verified pitch-region suitability, known user range and no contradictory register evidence. Instructions describe focused clear intensity—not shouting—and prohibit forced chest weight or throat squeezing.
- **Vocal fry:** requires reliable detection or explicit approval, a brief onset/transition location and a target no longer than the configured brief duration. Sustained-fry advice is blocked.
- **Pharyngeal quality:** requires detector support, adequate feasibility and no constriction warning. The learner instruction describes a bright, focused audible result and explicitly rejects deliberate throat narrowing.
- **Mixed voice and head/falsetto-dominant production:** require matching register evidence and feasibility. Wording describes the audible outcome and avoids unmeasured anatomical claims.
- **Vibrato/delayed vibrato:** require eligible sustain duration.
- **Glissando/portamento:** require a reliable Stage 5B pitch-transition candidate.
- **Crescendo/decrescendo:** require enough phrase duration to make a gradual change.

Safety notes appear for advanced work and for effects with elevated airflow, intensity or register demands. They advise reducing intensity and stopping for pain or throat squeezing, without diagnosing a condition. The application does not replace a qualified vocal teacher.

## Learner output and technical evidence

The normal card exposes only:

- Detected in the reference vocal;
- Suggested learner approach;
- Where to apply it;
- How to do it;
- What to avoid;
- Quick practice;
- Safety note, when needed.

The aggregate API deliberately strips model probabilities, thresholds, scores, MIDI values, note IDs, timing calculations, rejection rules and acoustic features. The full Stage 6D phrase record—including evidence references, internal confidence, warnings and blocked-candidate reasons—is available only through the expandable technical-evidence request for assessment and debugging.

## Limitations

- CNN evidence is phrase-level and experimental; it does not verify vocal health or exact production.
- Word timing is stronger than true syllable/phoneme timing in many projects.
- User range evidence may be absent, correctly preventing advanced register advice.
- The current Stage 5B production taxonomy may not actively select fry or pharyngeal advice even though Stage 6D can safely handle equivalent approved evidence.
- A rule-based coach cannot listen to the learner's attempted performance or detect discomfort.
- Advice should be reviewed by a qualified singing teacher before it is treated as prescriptive pedagogy.
