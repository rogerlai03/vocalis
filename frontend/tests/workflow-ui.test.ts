import assert from "node:assert/strict";
import test from "node:test";

import type { LyricsPayload, WorkflowStatus } from "../lib/vocalis-api.ts";
import {
  canGenerateGuidance,
  editorInitialValue,
  hasUnsavedChanges,
  phraseIndexAtTime,
  displayedWorkflowStageStatus,
  overallWorkflowProgress,
  reviewStatusLabel,
  workflowStageLabel,
  workflowStateLabel,
} from "../lib/workflow-ui.ts";

function status(overrides: Partial<WorkflowStatus> = {}): WorkflowStatus {
  return {
    project_id: "demo",
    state: "awaiting_lyrics_review",
    active_stage: "lyrics_review",
    completed_stages: [],
    failed_stage: null,
    error: null,
    lyric_review_status: "review_required",
    lyric_confirmation_timestamp: null,
    experimental_analysis_status: "not_started",
    can_review_lyrics: true,
    can_explore_guidance: false,
    progress: 46,
    stages: [],
    updated_at_utc: null,
    ...overrides,
  };
}

function lyrics(overrides: Partial<LyricsPayload> = {}): LyricsPayload {
  return {
    project_id: "demo",
    language: "en",
    machine_transcript: "Machine transcript",
    current_editable_draft: "",
    confirmed_lyrics: null,
    confirmed: false,
    review_status: "review_required",
    review_warnings: [],
    transcript_confidence: {
      source_agreement: null,
      review_required: true,
      low_confidence_word_count: null,
      model: "medium.en",
      primary_source: "vocals",
    },
    lines: [],
    machine_lines: [],
    alignment: {
      available: false,
      coverage: null,
      unaligned_word_count: null,
      review_word_count: null,
    },
    ...overrides,
  };
}

test("legacy unknown projects remain explicit review cases", () => {
  const legacy = status({ lyric_review_status: "unknown" });
  assert.equal(workflowStateLabel(legacy), "Existing lyrics need confirmation");
  assert.equal(canGenerateGuidance(legacy), false);
  assert.match(reviewStatusLabel("unknown"), /unknown/i);
});

test("the editor prefers draft, then corrected text, then machine transcript", () => {
  assert.equal(editorInitialValue(lyrics({ current_editable_draft: "Saved draft" })), "Saved draft");
  assert.equal(editorInitialValue(lyrics({
    current_editable_draft: "",
    confirmed_lyrics: "Corrected text",
  })), "Corrected text");
  assert.equal(editorInitialValue(lyrics()), "Machine transcript");
});

test("guidance stays disabled before confirmation and enables after confirmation", () => {
  assert.equal(canGenerateGuidance(status()), false);
  assert.equal(canGenerateGuidance(status({
    lyric_review_status: "confirmed",
  })), true);
  assert.equal(workflowStateLabel(status({
    lyric_review_status: "confirmed",
  })), "Lyrics confirmed");
  assert.equal(canGenerateGuidance(status({
    lyric_review_status: "confirmed",
    state: "post_review_processing",
  })), false);
  assert.equal(canGenerateGuidance(status({
    lyric_review_status: "confirmed",
    state: "guidance_ready",
  })), false);
  assert.equal(canGenerateGuidance(status({
    lyric_review_status: "confirmed",
    state: "failed",
  })), true);
  assert.equal(canGenerateGuidance(status({
    lyric_review_status: "confirmed",
    state: "post_review_processing",
    live_job: null,
  })), true);
  assert.equal(canGenerateGuidance(status({
    lyric_review_status: "confirmed",
    state: "post_review_processing",
    live_job: { status: "post_review_processing" },
  })), false);
});

test("editing confirmed lyrics invalidates the displayed trusted state", () => {
  const confirmed = lyrics({
    current_editable_draft: "Trusted line",
    confirmed_lyrics: "Trusted line",
    confirmed: true,
    review_status: "confirmed",
  });
  assert.equal(hasUnsavedChanges("Trusted line", confirmed), false);
  assert.equal(hasUnsavedChanges("Edited line", confirmed), true);
});

test("processing stages are translated into user-friendly wording", () => {
  assert.equal(workflowStageLabel("lyrics_alignment"), "Aligning corrected lyrics");
  assert.equal(workflowStageLabel("score_generation"), "Updating lead vocal score");
  assert.equal(workflowStageLabel("emotion_inference"), "Analysing lyric emotion");
  assert.equal(workflowStateLabel(status({ state: "guidance_ready" })), "Guidance ready");
});

test("guidance-ready is consistently complete while failures stay below 100", () => {
  const ready = status({ state: "guidance_ready", progress: 95 });
  assert.equal(overallWorkflowProgress(ready), 100);
  assert.equal(displayedWorkflowStageStatus(ready, "vocal_dynamics_v1"), "completed");
  assert.equal(overallWorkflowProgress(status({ state: "failed", progress: 100 })), 99);
});

test("playback time follows the matching aligned phrase", () => {
  const phrases = [
    { id: "01", lyric: "First", start: 1, end: 3, technique: "Straight" },
    { id: "02", lyric: "Second", start: 4, end: 6, technique: "Vibrato" },
  ];
  assert.equal(phraseIndexAtTime(phrases, 4.5, 0), 1);
  assert.equal(phraseIndexAtTime(phrases, 3.5, 1), 1);
});
