import type { LyricsPayload, PhraseRow, WorkflowStatus } from "./vocalis-api";

const STATE_LABELS: Record<WorkflowStatus["state"], string> = {
  created: "Ready for processing",
  core_processing: "Processing song",
  awaiting_lyrics_review: "Lyrics need review",
  lyrics_draft_saved: "Draft saved",
  post_review_processing: "Creating guidance",
  guidance_ready: "Guidance ready",
  failed: "Processing failed",
};

const STAGE_LABELS: Record<string, string> = {
  project_persistence: "Saving project progress",
  project_created: "Project created",
  ingestion: "Preparing audio",
  vocal_separation: "Separating vocals",
  music_analysis: "Analysing tempo and key",
  note_transcription: "Transcribing vocal notes",
  automatic_lyrics: "Transcribing machine lyrics",
  lyrics_alignment: "Aligning corrected lyrics",
  technique_analysis: "Recognising vocal techniques",
  vocal_dynamics_v1: "Checking vocal dynamics",
  score_generation: "Updating lead vocal score",
  emotion_context: "Preparing phrase context",
  lyric_quality: "Checking lyric quality",
  emotion_inference: "Analysing lyric emotion",
  recommendations_stage5b1: "Selecting vocal techniques",
  coaching_stage5c: "Creating coaching guidance",
  coaching_presentation_stage5c1: "Preparing results",
  learner_guidance_v1: "Preparing learner guidance",
  vocal_coaching_v1: "Preparing detailed vocal coaching",
  emotional_direction_v2: "Preparing emotional direction",
  lyrics_review: "Waiting for lyric review",
};

export function workflowStateLabel(status: Pick<WorkflowStatus, "state" | "lyric_review_status">) {
  if (status.state === "awaiting_lyrics_review" && status.lyric_review_status === "confirmed") {
    return "Lyrics confirmed";
  }
  if (status.state === "awaiting_lyrics_review" && status.lyric_review_status === "unknown") {
    return "Existing lyrics need confirmation";
  }
  return STATE_LABELS[status.state] ?? "Status unavailable";
}

export function workflowStageLabel(stageId: string | null) {
  if (!stageId) return "Waiting";
  return STAGE_LABELS[stageId] ?? stageId.replaceAll("_", " ");
}

export function reviewStatusLabel(status: WorkflowStatus["lyric_review_status"]) {
  return {
    review_required: "Review required",
    unknown: "Confirmation unknown",
    draft_saved: "Draft saved — confirmation required",
    confirmed: "Lyrics confirmed",
  }[status];
}

export function editorInitialValue(payload: LyricsPayload) {
  return payload.current_editable_draft
    || payload.confirmed_lyrics
    || payload.machine_transcript
    || "";
}

export function lyricLines(value: string) {
  return value.split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
}

export function canGenerateGuidance(status: WorkflowStatus | null) {
  return Boolean(
    status
      && status.lyric_review_status === "confirmed"
      && (
        status.state === "awaiting_lyrics_review"
        || status.state === "failed"
        || (
          status.state === "post_review_processing"
          && status.live_job === null
        )
      ),
  );
}

export function isGuidanceProcessing(status: WorkflowStatus | null) {
  return status?.state === "post_review_processing";
}

export function hasUnsavedChanges(editor: string, payload: LyricsPayload | null) {
  return Boolean(payload && editor.trim() !== editorInitialValue(payload).trim());
}

export function phraseIndexAtTime(
  phrases: PhraseRow[],
  time: number,
  fallbackIndex = 0,
) {
  const index = phrases.findIndex(
    (phrase) => time >= phrase.start && time < phrase.end,
  );
  return index >= 0 ? index : fallbackIndex;
}

export function displayUpdatedTime(value: string | null) {
  if (!value) return "Not recorded";
  const parsed = new Date(value);
  if (Number.isNaN(parsed.getTime())) return "Not recorded";
  return parsed.toLocaleString([], {
    month: "short",
    day: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function overallWorkflowProgress(status: WorkflowStatus | null) {
  if (!status) return 0;
  if (status.state === "guidance_ready") return 100;
  if (status.state === "failed") return Math.min(99, status.progress);
  return Math.max(0, Math.min(99, status.progress));
}

export function displayedWorkflowStageStatus(
  status: WorkflowStatus | null,
  stageId: string,
) {
  if (!status) return "pending";
  if (status.state === "guidance_ready") return "completed";
  return status.stages.find((stage) => stage.id === stageId)?.status ?? "pending";
}
