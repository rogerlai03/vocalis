import assert from "node:assert/strict";
import test from "node:test";

import {
  activeWordIdAtTime,
  marksEndingAtWord,
  marksForWord,
  phraseLevelMarks,
  techniqueIcon,
} from "../lib/lyric-guidance.ts";
import type { GuidancePhrase } from "../lib/vocalis-api.ts";

type Word = GuidancePhrase["lyric_rendering"]["words"][number];
type Mark = GuidancePhrase["lyric_rendering"]["guidance_marks"][number];

const words: Word[] = [
  {
    word_id: "word_001",
    text: "Sing",
    start_time_s: 1,
    end_time_s: 1.5,
    alignment_status: "aligned",
    review_required: false,
  },
  {
    word_id: "word_002",
    text: "softly",
    start_time_s: 1.6,
    end_time_s: 2.2,
    alignment_status: "aligned",
    review_required: false,
  },
];

const spanMark: Mark = {
  mark_id: "line_01_recommended_01",
  kind: "recommended",
  technique_name: "Breathy tone",
  scope: "span",
  word_ids: ["word_001", "word_002"],
  tooltip: {
    approach: "Breathy tone",
    what_to_do: "Keep the sound light.",
    where_to_apply: "Across these words",
    why_it_fits: "It supports the grounded recommendation.",
  },
};

const phraseMark: Mark = {
  ...spanMark,
  mark_id: "line_01_detected_01",
  kind: "detected",
  scope: "phrase",
  word_ids: [],
};

test("karaoke highlighting follows aligned word timestamps and respects gaps", () => {
  assert.equal(activeWordIdAtTime(words, 1.25), "word_001");
  assert.equal(activeWordIdAtTime(words, 1.55), null);
  assert.equal(activeWordIdAtTime(words, 2.19), "word_002");
  assert.equal(activeWordIdAtTime(words, 2.2), null);
});

test("word and span marks attach only to their grounded targets", () => {
  assert.deepEqual(marksForWord([spanMark], "word_001"), [spanMark]);
  assert.deepEqual(marksEndingAtWord([spanMark], "word_001"), []);
  assert.deepEqual(marksEndingAtWord([spanMark], "word_002"), [spanMark]);
});

test("phrase guidance remains available without inventing a word target", () => {
  assert.deepEqual(phraseLevelMarks([spanMark, phraseMark]), [phraseMark]);
});

test("dynamic detections receive distinct learner-facing icons", () => {
  assert.equal(techniqueIcon("Crescendo", "detected"), "↗");
  assert.equal(techniqueIcon("Decrescendo", "detected"), "↘");
});
