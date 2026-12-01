import type { WorkflowStage, WorkflowStatus } from "./vocalis-api";

export type ProcessingPhase = "initial" | "confirmed";
export type ProcessingStageStatus = "completed" | "active" | "pending" | "failed";

export type ProcessingStageView = {
  id: string;
  label: string;
  description: string;
  status: ProcessingStageStatus;
  backendStageIds: string[];
};

export type ProcessingProgressView = {
  phase: ProcessingPhase;
  heading: string;
  stages: ProcessingStageView[];
  currentStage: ProcessingStageView;
  completedCount: number;
  progress: number;
  startedAtUtc: string | null;
  stoppedAtUtc: string | null;
  progressLabel: string;
  failed: boolean;
  errorMessage: string | null;
};

type StageDefinition = Omit<ProcessingStageView, "status">;

const INITIAL_STAGES: StageDefinition[] = [
  { id: "file_received", label: "File received", description: "Your song has been safely added to a new analysis.", backendStageIds: ["project_created"] },
  { id: "preparing_audio", label: "Preparing audio", description: "Converting the upload into a consistent audio format.", backendStageIds: ["ingestion"] },
  { id: "separating_vocals", label: "Separating vocals", description: "Separating the singer from the accompaniment.", backendStageIds: ["vocal_separation"] },
  { id: "detecting_notes", label: "Detecting notes", description: "Listening for the vocal melody and note timing.", backendStageIds: ["music_analysis", "note_transcription"] },
  { id: "transcribing_lyrics", label: "Transcribing lyrics", description: "Identifying the words being sung.", backendStageIds: ["automatic_lyrics"] },
  { id: "preparing_review", label: "Preparing lyric review", description: "Preparing the draft lyrics for you to check.", backendStageIds: [] },
];

const CONFIRMED_STAGES: StageDefinition[] = [
  { id: "lyrics_confirmed", label: "Lyrics confirmed", description: "Using the exact lyrics you approved.", backendStageIds: [] },
  { id: "aligning_words", label: "Aligning words", description: "Matching each confirmed word to the audio.", backendStageIds: ["lyrics_alignment"] },
  { id: "analysing_techniques", label: "Analysing vocal techniques", description: "Listening for techniques such as vibrato and breathiness.", backendStageIds: ["technique_analysis"] },
  { id: "analysing_dynamics", label: "Analysing vocal dynamics", description: "Checking where the voice gradually grows or softens.", backendStageIds: ["vocal_dynamics_v1"] },
  { id: "generating_score", label: "Generating score", description: "Preparing the downloadable music notation.", backendStageIds: ["score_generation"] },
  { id: "analysing_emotion", label: "Analysing emotion", description: "Reading each confirmed lyric phrase in its song context.", backendStageIds: ["emotion_context", "lyric_quality", "emotion_inference"] },
  { id: "creating_guided_lyrics", label: "Creating guided lyrics", description: "Adding beginner-friendly singing guidance to the lyrics.", backendStageIds: ["recommendations_stage5b1", "coaching_stage5c", "coaching_presentation_stage5c1", "learner_guidance_v1", "vocal_coaching_v1", "emotional_direction_v2"] },
  { id: "guidance_ready", label: "Guidance ready", description: "Your guided lyrics and supporting results are ready.", backendStageIds: [] },
];

function recordFor(status: WorkflowStatus, stageId: string) {
  return status.stages.find((stage) => stage.id === stageId);
}

function backendStatus(
  workflow: WorkflowStatus,
  definition: StageDefinition,
  phase: ProcessingPhase,
): ProcessingStageStatus {
  if (definition.id === "preparing_review") {
    if (["awaiting_lyrics_review", "lyrics_draft_saved"].includes(workflow.state)) return "completed";
    const transcript = recordFor(workflow, "automatic_lyrics");
    return transcript?.status === "completed" ? "active" : "pending";
  }
  if (definition.id === "lyrics_confirmed") {
    return workflow.lyric_review_status === "confirmed" ? "completed" : "pending";
  }
  if (definition.id === "guidance_ready") {
    return workflow.state === "guidance_ready" ? "completed" : "pending";
  }

  const records = definition.backendStageIds
    .map((id) => recordFor(workflow, id))
    .filter((record): record is WorkflowStage => Boolean(record));
  if (
    definition.backendStageIds.includes(workflow.failed_stage ?? "")
    || records.some((record) => record.status === "failed")
  ) return "failed";
  if (
    workflow.state !== "failed"
    && (
      definition.backendStageIds.includes(workflow.active_stage ?? "")
      || records.some((record) => record.status === "running")
    )
  ) return "active";
  if (
    records.length === definition.backendStageIds.length
    && records.length > 0
    && records.every((record) => record.status === "completed")
  ) return "completed";

  const phaseIsActive = phase === "initial"
    ? workflow.state === "core_processing"
    : workflow.state === "post_review_processing";
  if (phaseIsActive) {
    const priorComplete = (phase === "initial" ? INITIAL_STAGES : CONFIRMED_STAGES)
      .slice(0, (phase === "initial" ? INITIAL_STAGES : CONFIRMED_STAGES).findIndex((item) => item.id === definition.id))
      .every((item) => backendStatus(workflow, item, phase) === "completed");
    if (priorComplete) return "active";
  }
  return "pending";
}

function stageStart(workflow: WorkflowStatus, phase: ProcessingPhase) {
  const group = phase === "initial" ? "core" : "post_review";
  const starts = workflow.stages
    .filter((stage) => stage.group === group && stage.started_at_utc)
    .map((stage) => Date.parse(stage.started_at_utc as string))
    .filter(Number.isFinite);
  if (phase === "confirmed" && workflow.lyric_confirmation_timestamp) {
    const confirmed = Date.parse(workflow.lyric_confirmation_timestamp);
    if (Number.isFinite(confirmed)) starts.push(confirmed);
  }
  if (phase === "initial" && workflow.created_at_utc) {
    const created = Date.parse(workflow.created_at_utc);
    if (Number.isFinite(created)) starts.push(created);
  }
  return starts.length ? new Date(Math.min(...starts)).toISOString() : null;
}

function friendlyFailure(stage: ProcessingStageView) {
  return `${stage.label} could not be completed. Please try the analysis again.`;
}

export function processingProgress(workflow: WorkflowStatus | null): ProcessingProgressView | null {
  if (!workflow) return null;
  const failedRecord = workflow.failed_stage
    ? workflow.stages.find((stage) => stage.id === workflow.failed_stage)
    : null;
  const phase: ProcessingPhase | null = workflow.state === "core_processing"
    ? "initial"
    : workflow.state === "post_review_processing"
      ? "confirmed"
      : workflow.state === "failed"
        ? failedRecord?.group === "post_review" ? "confirmed" : "initial"
        : null;
  if (!phase) return null;

  const definitions = phase === "initial" ? INITIAL_STAGES : CONFIRMED_STAGES;
  const stages = definitions.map((definition) => ({
    ...definition,
    status: backendStatus(workflow, definition, phase),
  }));
  const failed = workflow.state === "failed" || stages.some((stage) => stage.status === "failed");
  const mappedFailure = stages.find((stage) => stage.status === "failed");
  const syntheticFailure: ProcessingStageView | null = failed && !mappedFailure
    ? {
        id: workflow.failed_stage ?? "processing_failure",
        label: workflow.failure_category ?? "Processing analysis",
        description: workflow.error ?? "Vocalis stopped before this step could be completed.",
        backendStageIds: workflow.failed_stage ? [workflow.failed_stage] : [],
        status: "failed",
      }
    : null;
  const currentStage = mappedFailure
    ?? syntheticFailure
    ?? stages.find((stage) => stage.status === "active")
    ?? stages.find((stage) => stage.status === "pending")
    ?? stages.at(-1)!;
  const completedCount = stages.filter((stage) => stage.status === "completed").length;
  const progress = failed
    ? Math.min(99, Math.round(100 * completedCount / stages.length))
    : Math.round(100 * completedCount / stages.length);
  return {
    phase,
    heading: phase === "initial" ? "Analysing your song" : "Building your guided lyrics",
    stages,
    currentStage,
    completedCount,
    progress,
    startedAtUtc: stageStart(workflow, phase),
    stoppedAtUtc: failed
      ? workflow.stages.find((stage) => stage.id === workflow.failed_stage)?.completed_at_utc
        ?? workflow.updated_at_utc
        ?? null
      : null,
    progressLabel: phase === "initial" ? "Initial analysis" : "Confirmed lyric analysis",
    failed,
    errorMessage: failed ? (workflow.error || friendlyFailure(currentStage)) : null,
  };
}

export function formatElapsed(startedAtUtc: string | null, nowMs: number, failed = false) {
  if (failed && !startedAtUtc) return "Stopped";
  if (!startedAtUtc) return "Starting…";
  const started = Date.parse(startedAtUtc);
  if (!Number.isFinite(started)) return "Starting…";
  const seconds = Math.max(0, Math.floor((nowMs - started) / 1000));
  const minutes = Math.floor(seconds / 60);
  return `${minutes.toString().padStart(2, "0")}:${(seconds % 60).toString().padStart(2, "0")}`;
}

export function progressSessionKey(projectId: string, phase: ProcessingPhase) {
  return `vocalis:progress-background:${projectId}:${phase}`;
}
