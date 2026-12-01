import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  TRANSCRIPTION_TABS,
  normalizeTranscriptionTab,
} from "../lib/transcription-tabs.ts";

const root = new URL("../", import.meta.url);

test("transcription workspace exposes only Score, Lyrics, and Stems", () => {
  assert.deepEqual(TRANSCRIPTION_TABS, ["Score", "Lyrics", "Stems"]);
  assert.equal(normalizeTranscriptionTab(null), "Score");
  assert.equal(normalizeTranscriptionTab("Score"), "Score");
  assert.equal(normalizeTranscriptionTab("lyrics"), "Lyrics");
  assert.equal(normalizeTranscriptionTab("Stems"), "Stems");
});

test("legacy and unavailable stored tabs fall back to Score", () => {
  assert.equal(normalizeTranscriptionTab("Techniques"), "Score");
  assert.equal(normalizeTranscriptionTab("techniques"), "Score");
  assert.equal(normalizeTranscriptionTab("unknown"), "Score");
});

test("legacy technique panel and Stage 6C.2 wording are absent", async () => {
  const [page, css] = await Promise.all([
    readFile(new URL("app/page.tsx", root), "utf8"),
    readFile(new URL("app/globals.css", root), "utf8"),
  ]);
  assert.doesNotMatch(page, /activeTab === "Techniques"/);
  assert.doesNotMatch(page, /Selected phrase/);
  assert.doesNotMatch(page, /reserved for Stage 6C\.2/);
  assert.doesNotMatch(page, /const selectedPhrase =/);
  assert.doesNotMatch(css, /\.technique-view|\.technique-summary|\.probability-bars|\.technique-explainer/);
});

test("remaining tabs retain accessible keyboard semantics", async () => {
  const page = await readFile(new URL("app/page.tsx", root), "utf8");
  assert.match(page, /role="tablist" aria-label="Transcription workspace views"/);
  assert.match(page, /aria-selected=\{activeTab === tab\}/);
  assert.match(page, /aria-controls="transcription-workspace-panel"/);
  assert.match(page, /role="tabpanel"/);
  assert.match(page, /event\.key === "ArrowRight"/);
  assert.match(page, /event\.key === "ArrowLeft"/);
  assert.match(page, /event\.key === "Home"/);
  assert.match(page, /event\.key === "End"/);
});

test("technique guidance, manual annotations, and evidence remain intact", async () => {
  const [explorer, editor, evidence] = await Promise.all([
    readFile(new URL("components/GuidanceExplorer.tsx", root), "utf8"),
    readFile(new URL("components/GuidanceEditor.tsx", root), "utf8"),
    readFile(new URL("components/GuidanceEvidencePanel.tsx", root), "utf8"),
  ]);
  assert.match(explorer, /guidance_marks/);
  assert.match(explorer, /GuidanceMark/);
  assert.match(editor, /TECHNIQUES/);
  assert.match(editor, /Manual register choice/);
  assert.match(evidence, /getPhraseEvidence/);
  assert.match(evidence, /Why did the system choose this\?/);
});
