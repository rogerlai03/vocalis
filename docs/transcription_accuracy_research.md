# Vocal transcription accuracy research

## Local failure analysis

The first Talking to the Moon run contained three independent problems:

1. The accompaniment beat tracker selected 143.555 BPM, an eighth-note pulse,
   instead of the slower quarter-note pulse at 73.828 BPM.
2. Basic Pitch is instrument-agnostic and polyphonic. Its output therefore
   contained overlapping pitch candidates even though lead singing should be
   decoded as a monophonic sequence.
3. Note starts and ends were rounded independently to a sixteenth-note grid.
   This can create overlaps, gaps, and implausible notation even when the raw
   pitch direction is correct.

The original production output contained 442 notes and 32 adjacent overlaps.
After half/double-tempo resolution, stricter monophonic decoding, lyric-aware
same-pitch merging, and overlap-safe quantisation, it contains 282 notes and no
MIDI overlaps.

The original MusicXML was not empty: it parsed successfully, but had 130
measures and a long rest-only opening caused by the double-tempo grid. The new
export has 65 measures, begins pitched notation in measure 3, and is validated
after export. It currently contains 310 pitched MusicXML note elements; the
count is higher than the 282 source events because MusicXML ties notes across
measure boundaries.

## What current research suggests

- Basic Pitch is a useful candidate generator, but Spotify states that it works
  best on one instrument at a time. It is not a singing-specific boundary model.
  <https://github.com/spotify/basic-pitch>
- VOCANO/Omnizart separates vocal pitch extraction from note segmentation and
  provides a pretrained vocal transcription model. This is the most practical
  open-source comparison baseline for the FYP.
  <https://github.com/Music-and-Culture-Technology-Lab/omnizart>
- Phoneme-informed singing transcription improves note-onset detection by using
  phonetic posterior features. This supports using aligned lyrics as boundary
  evidence rather than relying only on spectral onsets.
  <https://arxiv.org/abs/2304.05917>
- ROSVOT combines multi-scale note segmentation with an attention-based pitch
  decoder and reports robustness on clean and noisy inputs. Its design is a
  better long-term target than threshold-tuning Basic Pitch.
  <https://arxiv.org/abs/2405.09940>
- SongTrans jointly predicts lyrics, word durations, note counts, pitches, and
  note durations. Its central lesson is that lyric-note correspondence should
  be learned jointly rather than added after independent transcription.
  <https://arxiv.org/abs/2409.14619>
- VocalParse also models lyrics, melody, and word-note correspondence jointly,
  but its released checkpoint is primarily Mandarin, does not predict physical
  note durations, and expects long songs to be segmented. It is therefore a
  research reference rather than the primary English production model.
  <https://huggingface.co/pymaster/VocalParse>

## Lessons from commercial products

Songscription, Klangio Sing2Notes, and Melody Scanner all provide editable
notation or piano-roll workflows instead of treating automatic output as final.
Their public pages do not disclose reproducible note-level accuracy metrics or
enough model detail for scientific comparison. They should therefore be used as
black-box product benchmarks, not as evidence that a specific architecture is
accurate.

- <https://www.songscription.ai/faq>
- <https://sing2notes.klang.io/>
- <https://melodyscanner.com/>

## Recommended implementation order

1. Keep the dual-pulse tempo detector and add a one-click half/double-tempo
   correction in the UI.
2. Benchmark Basic Pitch against Omnizart VOCANO on the same isolated English
   vocal excerpts.
3. Add a frame-level F0 verifier (pYIN or torchcrepe) and retain a note only when
   the note candidate agrees with the dominant vocal pitch contour.
4. Replace generic spectral onset splitting with lyric/phoneme-informed onset
   evidence. Word onsets are already used; phoneme or syllable onsets are next.
5. Replace independent grid rounding with phrase-level dynamic-programming
   quantisation. The objective should jointly penalise timing error, overlaps,
   excessive fragmentation, unlikely duration transitions, and bar overflow.
6. Keep score editing in the product. Automatic output should be a strong draft,
   with user corrections stored as evaluation and future fine-tuning data.

## Required evaluation

Use singer-independent test data and report:

- raw pitch accuracy and voicing recall;
- note onset F1 with 50 ms tolerance;
- note-with-offset F1;
- note pitch F1 with 50-cent tolerance;
- rhythm/duration error after quantisation;
- overlap count and fragments per lyric syllable;
- MusicXML validation, pitched-note count, and successful rendering rate.

For the commercial comparison, use the same legally usable 20–30 second clips,
then manually annotate a small reference MIDI. Compare every system against the
same reference instead of judging by listening alone.
