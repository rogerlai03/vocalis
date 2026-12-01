# Lyric-centred guidance UX

Vocalis presents learner guidance as timed lyrics rather than as a large
phrase-analysis dashboard. The analysis pipeline remains unchanged; the API
adapts its existing alignment, recommendation, coaching, and technique outputs
into a smaller rendering model.

## Data flow

```text
confirmed lyrics + WhisperX word alignment
                 + grounded learner guidance
                 + detected vocal approach
                 + conservative vocal dynamics
                              |
                              v
                  aggregate analysis API v2
                              |
                lyric_rendering.words[]
                lyric_rendering.guidance_marks[]
                              |
                              v
                 guided lyric frontend
```

Each phrase retains its phrase ID, text, start/end time, quality state, and all
existing secondary evidence. `lyric_rendering.words` exposes the aligned word
ID, display text, timestamps, alignment status, and review flag. Internal model
probabilities are not included in the learner-facing rendering object.

Each guidance mark contains:

- an existing technique or detected approach;
- a target scope: `word`, `span`, or `phrase`;
- aligned word IDs when an exact target is present in the lyric;
- compact `approach`, `what_to_do`, `where_to_apply`, and `why_it_fits` text.

The optional `vocal_dynamics_v1` stage reads the separated vocal stem and
aligned phrase/word timings. It emits a crescendo or decrescendo mark only when
a sufficiently long, continuous voiced segment has a smooth, strong loudness
trend without an internal reset. It first validates the whole phrase before it
may narrow the target to one word or a connected word span. Ambiguous and short
segments are withheld. The learner response contains only the grounded mark and
short coaching text; measured contours and thresholds remain in the technical
evidence response.

## Grounding and target selection

The adapter never creates a recommendation. It only reshapes current learner
guidance and vocal-coaching outputs. A textual target is attached to a word or
contiguous span only when it exactly matches aligned lyric tokens. Musical
targets such as MIDI notes, broad phrase targets, and unmatched text remain at
phrase level. Blocked phrases receive no coaching marks.

This conservative fallback avoids implying word-level precision that the
backend does not provide.

## Interaction contract

- Playback time highlights the aligned word currently being sung.
- Selecting a lyric line or opening a guidance mark never seeks or starts audio.
- `Play from here` is the only lyric-area action that seeks and starts playback.
- Desktop hover and keyboard focus reveal a transient coaching tooltip. A
  short handoff delay lets the pointer move between the mark and its portal
  tooltip without flicker; leaving both closes a hover-only tooltip.
- Clicking a mark pins its tooltip for touch and pointer users. Clicking the
  same mark toggles it closed, clicking another mark switches the pin, and an
  outside click or `Escape` closes it. Project changes and removed marks clear
  both transient and pinned state.
- Tooltips render in a document-level portal, flip above or below their mark,
  and clamp to the viewport instead of being clipped by the lyric panel.
- Detailed coaching and evidence remain available in a collapsed secondary
  panel below the lyrics.
- Repeated inline limited-evidence and provisional-status messages are omitted
  from the lyric flow. Their underlying review state remains available through
  the collapsed technical-evidence panel; technique safety guidance remains in
  learner coaching.
- Before explicit confirmation, lyric review shows one notice: “AI-generated
  lyrics may contain mistakes. Please review and correct the transcription
  before confirming.” The notice disappears after confirmation.
- The static MusicXML viewer, downloads, audio mixer, project routes, and fresh
  analysis workflow are unchanged.

## Transcription workspace

The Transcription Workspace contains the static `Score`, aligned `Lyrics`, and
separated `Stems` views. Automatic technique analysis is intentionally not a
separate workspace tab: its grounded learner presentation appears through
Guided Lyrics coaching marks and tooltips, while manual overrides and technical
evidence remain available from the same lyric-centred workflow. A legacy saved
`Techniques` tab selection safely opens `Score` instead.

## Limitations

Word highlighting depends on the current WhisperX alignment. Review-marked or
missing word timings remain visible but cannot be highlighted precisely. Broad
guidance remains a line-level mark until a grounded word or syllable target is
available. Marks describe detected or recommended approaches from existing
outputs. Crescendo and decrescendo marks are conservative acoustic estimates,
not trained technique-classifier predictions; source separation, compression,
backing-vocal leakage, or subtle expressive changes may cause the detector to
withhold a valid dynamic shape.

## Stage 6M readability system

The learner interface uses a shared responsive type and control scale rather
than shrinking individual labels to fit. At normal browser zoom the baseline is
16px body text, 14px supporting text, 13px metadata, 15px buttons, 16px form
fields, 28–32px section headings, 36–48px page headings, and 28–34px guided
lyrics. Important controls have a minimum 44px target height. Guidance marks
are 34px, tooltip headings are 18px, and tooltip body copy is 15px.

Guided lyrics occupy the full available width in normal mode. A collapsed
secondary panel is rendered only when the selected phrase has useful coaching
content. During editing, the lyric column and a minimum 380px editor share the
desktop workspace; they stack before either becomes cramped. On small screens,
lyrics remain at least 24px and actions become full-width where useful. Long
lyrics and artifact names wrap without creating normal-page horizontal scroll.

Muted text now uses a brighter secondary palette so timestamps, instructions,
workflow labels, help text, and status copy remain readable while retaining
hierarchy. Keyboard focus uses a high-contrast three-pixel outline. The UI
respects reduced-motion preferences, and the responsive stacking rules support
large text without changing karaoke timing, lyric selection, tooltip state,
manual annotation, playback, score rendering, downloads, or workflow behavior.
