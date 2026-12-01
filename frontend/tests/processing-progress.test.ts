import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

import {
  formatElapsed,
  processingProgress,
  progressSessionKey,
} from "../lib/processing-progress.ts";
import type { WorkflowStage, WorkflowStatus } from "../lib/vocalis-api.ts";

const progressModalPath = new URL(
  "../components/ProcessingProgressModal.tsx",
  import.meta.url,
);

const coreIds = [
  "project_created", "ingestion", "vocal_separation", "music_analysis",
  "note_transcription", "automatic_lyrics",
];
const postIds = [
  "lyrics_alignment", "technique_analysis", "vocal_dynamics_v1",
  "score_generation", "emotion_context", "lyric_quality", "emotion_inference",
  "recommendations_stage5b1", "coaching_stage5c",
  "coaching_presentation_stage5c1", "learner_guidance_v1",
  "vocal_coaching_v1", "emotional_direction_v2",
];

function stages(group: WorkflowStage["group"], ids: string[]): WorkflowStage[] {
  return ids.map((id) => ({
    id,
    group,
    status: "pending",
    started_at_utc: null,
    completed_at_utc: null,
    error: null,
    output_available: false,
  }));
}

function workflow(overrides: Partial<WorkflowStatus> = {}): WorkflowStatus {
  return {
    project_id: "fresh_demo",
    created_at_utc: "2026-07-21T10:00:00Z",
    state: "core_processing",
    active_stage: "ingestion",
    completed_stages: ["project_created"],
    failed_stage: null,
    error: null,
    lyric_review_status: "review_required",
    lyric_confirmation_timestamp: null,
    experimental_analysis_status: "not_started",
    can_review_lyrics: false,
    can_explore_guidance: false,
    progress: 5,
    stages: [
      ...stages("core", coreIds),
      ...stages("post_review", postIds),
    ],
    updated_at_utc: "2026-07-21T10:00:04Z",
    live_job: { status: "core_processing" },
    ...overrides,
  };
}

function setStatus(
  source: WorkflowStatus,
  id: string,
  status: WorkflowStage["status"],
  started = "2026-07-21T10:00:01Z",
) {
  return {
    ...source,
    stages: source.stages.map((stage) => stage.id === id
      ? { ...stage, status, started_at_utc: started }
      : stage),
  };
}

test("upload processing maps real core stages into Phase A", () => {
  let status = workflow();
  status = setStatus(status, "project_created", "completed");
  status = setStatus(status, "ingestion", "running");
  const view = processingProgress(status)!;
  assert.equal(view.phase, "initial");
  assert.equal(view.currentStage.label, "Preparing audio");
  assert.equal(view.stages[0].status, "completed");
  assert.equal(view.stages[1].status, "active");
  assert.equal(view.stages[2].status, "pending");
  assert.equal(view.progress, 17);
});

test("confirmed processing maps alignment, technique, dynamics, score, emotion and guidance", () => {
  let status = workflow({
    state: "post_review_processing",
    active_stage: "vocal_dynamics_v1",
    lyric_review_status: "confirmed",
    lyric_confirmation_timestamp: "2026-07-21T10:05:00Z",
    experimental_analysis_status: "running",
  });
  status = setStatus(status, "lyrics_alignment", "completed", "2026-07-21T10:05:01Z");
  status = setStatus(status, "technique_analysis", "completed", "2026-07-21T10:05:03Z");
  status = setStatus(status, "vocal_dynamics_v1", "running", "2026-07-21T10:05:06Z");
  const view = processingProgress(status)!;
  assert.equal(view.phase, "confirmed");
  assert.equal(view.currentStage.label, "Analysing vocal dynamics");
  assert.deepEqual(
    view.stages.map((stage) => stage.label),
    [
      "Lyrics confirmed", "Aligning words", "Analysing vocal techniques",
      "Analysing vocal dynamics", "Generating score", "Analysing emotion",
      "Creating guided lyrics", "Guidance ready",
    ],
  );
});

test("completed zero-result dynamics advances instead of waiting", () => {
  let status = workflow({
    state: "post_review_processing",
    active_stage: "score_generation",
    lyric_review_status: "confirmed",
  });
  status = setStatus(status, "lyrics_alignment", "completed");
  status = setStatus(status, "technique_analysis", "completed");
  status = setStatus(status, "vocal_dynamics_v1", "completed");
  status = setStatus(status, "score_generation", "running");
  const dynamics = processingProgress(status)!.stages.find((stage) => stage.id === "analysing_dynamics");
  assert.equal(dynamics?.status, "completed");
  assert.equal(processingProgress(status)!.currentStage.id, "generating_score");
});

test("review-ready and completed projects do not produce an active modal", () => {
  assert.equal(processingProgress(workflow({ state: "awaiting_lyrics_review" })), null);
  assert.equal(processingProgress(workflow({
    state: "guidance_ready",
    lyric_review_status: "confirmed",
    can_explore_guidance: true,
  })), null);
});

test("genuine failure stays below 100 percent and names the failed stage", () => {
  let status = workflow({
    state: "failed",
    failed_stage: "vocal_separation",
    active_stage: null,
    error: "Source separation stopped.",
  });
  status = setStatus(status, "project_created", "completed");
  status = setStatus(status, "ingestion", "completed");
  status = setStatus(status, "vocal_separation", "failed");
  const view = processingProgress(status)!;
  assert.equal(view.failed, true);
  assert.equal(view.currentStage.label, "Separating vocals");
  assert.ok(view.progress < 100);
  assert.equal(view.errorMessage, "Source separation stopped.");
});

test("persistence failure uses the same learner category and never activates pending stages", () => {
  const status = workflow({
    state: "failed",
    active_stage: null,
    failed_stage: "project_persistence",
    failure_category: "Saving project progress",
    error: "Vocalis could not save the project's analysis progress. Close any duplicate Vocalis windows and try again.",
    updated_at_utc: "2026-07-21T10:00:08Z",
  });
  const view = processingProgress(status)!;
  assert.equal(view.currentStage.label, "Saving project progress");
  assert.equal(view.errorMessage, status.error);
  assert.equal(view.progressLabel, "Initial analysis");
  assert.equal(view.stoppedAtUtc, "2026-07-21T10:00:08Z");
  assert.equal(view.stages.some((stage) => stage.status === "active"), false);
  assert.ok(view.progress < 100);
});

test("elapsed time is grounded in the real start timestamp", () => {
  assert.equal(formatElapsed("2026-07-21T10:00:00Z", Date.parse("2026-07-21T10:02:09Z")), "02:09");
  assert.equal(formatElapsed(null, Date.now()), "Starting…");
});

test("background dismissal remains project and phase specific", () => {
  assert.equal(
    progressSessionKey("fresh_demo", "initial"),
    "vocalis:progress-background:fresh_demo:initial",
  );
  assert.notEqual(
    progressSessionKey("fresh_demo", "initial"),
    progressSessionKey("fresh_demo", "confirmed"),
  );
});

test("processing circle displays only the numeric percentage", async () => {
  const source = await readFile(progressModalPath, "utf8");
  assert.match(
    source,
    /className="processing-progress-value"[^>]*>[\s\S]*?<strong>\{progress\.progress\}%<\/strong>/,
  );
  assert.doesNotMatch(source, /<strong>\{progress\.progressLabel\}:/);
  assert.doesNotMatch(source, /completedCount\} of \{progress\.stages\.length\} stages/);
});
