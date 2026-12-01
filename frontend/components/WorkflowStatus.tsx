"use client";

import type { WorkflowStatus as WorkflowStatusData } from "@/lib/vocalis-api";
import {
  displayUpdatedTime,
  displayedWorkflowStageStatus,
  overallWorkflowProgress,
  reviewStatusLabel,
  workflowStageLabel,
  workflowStateLabel,
} from "@/lib/workflow-ui";

type WorkflowStatusProps = {
  status: WorkflowStatusData | null;
  loading: boolean;
  onGenerateGuidance: () => void;
  guidanceStarting: boolean;
  guidanceEnabled: boolean;
  guidanceExploreEnabled: boolean;
  onExploreGuidance: () => void;
  error: string | null;
};

const visiblePostReviewStages = [
  "lyrics_alignment",
  "vocal_dynamics_v1",
  "score_generation",
  "lyric_quality",
  "emotion_inference",
  "recommendations_stage5b1",
  "coaching_stage5c",
  "coaching_presentation_stage5c1",
];

export function WorkflowStatus({
  status,
  loading,
  onGenerateGuidance,
  guidanceStarting,
  guidanceEnabled,
  guidanceExploreEnabled,
  onExploreGuidance,
  error,
}: WorkflowStatusProps) {
  const activeLabel = workflowStageLabel(status?.active_stage ?? null);
  const overallProgress = overallWorkflowProgress(status);
  const interrupted = (
    status?.state === "post_review_processing"
    && status.live_job === null
  );
  const postReviewStages = visiblePostReviewStages.map((id) => {
    return {
      id,
      label: workflowStageLabel(id),
      status: displayedWorkflowStageStatus(status, id),
    };
  });

  return (
    <section className="workflow-status-card panel" aria-label="Workflow status">
      <div className="workflow-status-top">
        <div>
          <span className="section-kicker">WORKFLOW STATUS</span>
          <h3>{status ? workflowStateLabel(status) : loading ? "Loading status…" : "Status unavailable"}</h3>
          <p>
            {status?.state === "guidance_ready"
              ? "All required analysis stages are complete."
              : status?.state === "post_review_processing"
              ? activeLabel
              : status?.live_job?.message || reviewStatusLabel(status?.lyric_review_status ?? "review_required")}
          </p>
        </div>
        <div className="workflow-progress-summary">
          <span>Overall progress</span>
          <div className={`state-orb ${status?.state ?? "created"}`} aria-label={`Overall progress: ${overallProgress}%`}>
            <strong>{overallProgress}%</strong>
          </div>
          <time>{displayUpdatedTime(status?.updated_at_utc ?? null)}</time>
        </div>
      </div>

      {error && <p className="inline-alert error">{error}</p>}

      <div className="guidance-stage-list" aria-label="Guidance processing stages">
        {postReviewStages.map((stage, index) => (
          <div
            key={stage.id}
            className={`guidance-stage ${stage.status}`}
          >
            <i>{stage.status === "completed" ? "✓" : index + 1}</i>
            <span>{stage.label}</span>
          </div>
        ))}
      </div>

      <div className="workflow-actions">
        <button
          type="button"
          className="guidance-button"
          onClick={onGenerateGuidance}
          disabled={!guidanceEnabled || guidanceStarting}
        >
          {interrupted
            ? "Resume guidance"
            : guidanceStarting || status?.state === "post_review_processing"
              ? "Creating guidance…"
              : status?.state === "guidance_ready"
                ? "Guidance ready"
                : "Generate guidance"}
        </button>
        <button
          type="button"
          className="future-guidance-button"
          onClick={onExploreGuidance}
          disabled={!guidanceExploreEnabled}
        >
          Open guided lyrics
        </button>
      </div>
      {status?.state === "guidance_ready" && (
        <p className="guidance-ready-note">
          Guidance is ready. Follow the lyrics and open a coaching mark when you need help.
        </p>
      )}
      {status?.state === "failed" && (
        <p className="inline-alert error">
          {status.error || `Processing stopped during ${status.failure_category || workflowStageLabel(status.failed_stage)}.`}
        </p>
      )}
    </section>
  );
}
