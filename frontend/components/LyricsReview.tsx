"use client";

import { useState } from "react";

import type { LyricsPayload, WorkflowStatus } from "@/lib/vocalis-api";
import { reviewStatusLabel } from "@/lib/workflow-ui";

type LyricsReviewProps = {
  lyrics: LyricsPayload | null;
  editorValue: string;
  workflow: WorkflowStatus | null;
  loading: boolean;
  saving: boolean;
  confirming: boolean;
  dirty: boolean;
  feedback: string | null;
  error: string | null;
  onChange: (value: string) => void;
  onSave: () => void;
  onConfirm: () => void;
};

function formatTimestamp(value: number | null) {
  if (value == null || !Number.isFinite(value)) return null;
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

export function LyricsReview({
  lyrics,
  editorValue,
  workflow,
  loading,
  saving,
  confirming,
  dirty,
  feedback,
  error,
  onChange,
  onSave,
  onConfirm,
}: LyricsReviewProps) {
  const [machineExpanded, setMachineExpanded] = useState(false);
  const storedReviewStatus = workflow?.lyric_review_status ?? lyrics?.review_status ?? "review_required";
  const reviewStatus = dirty && storedReviewStatus === "confirmed"
    ? "draft_saved"
    : storedReviewStatus;
  const sourceLabel = lyrics?.confirmed
    ? "Confirmed lyrics"
    : reviewStatus === "unknown"
      ? "Existing unconfirmed lyrics"
      : "Editable review draft";

  return (
    <section className="lyrics-review-card panel" aria-label="Lyrics review">
      <div className="lyrics-review-heading">
        <div>
          <span className="section-kicker">LYRIC REVIEW</span>
          <h3>Check what the singer actually sang.</h3>
          <p>Saving preserves your edits. Confirmation separately approves them for analysis.</p>
        </div>
        <span className={`review-state-badge ${reviewStatus}`}>
          {reviewStatusLabel(reviewStatus)}
        </span>
      </div>

      {loading && <div className="lyrics-loading">Loading the project lyrics…</div>}
      {!loading && !lyrics && (
        <p className="inline-alert">Lyrics are not available for this project yet.</p>
      )}

      {lyrics && (
        <>
          {reviewStatus !== "confirmed" && (
            <p className="lyrics-ai-review-notice">
              AI-generated lyrics may contain mistakes. Please review and correct the transcription before confirming.
            </p>
          )}
          <div className="machine-transcript">
            <button type="button" onClick={() => setMachineExpanded((value) => !value)}>
              <span>
                <b>Machine transcript</b>
                <small>
                  {lyrics.transcript_confidence.model || "Local transcription model"}
                  {lyrics.transcript_confidence.low_confidence_word_count != null
                    ? ` · ${lyrics.transcript_confidence.low_confidence_word_count} low-confidence words`
                    : ""}
                </small>
              </span>
              <em>{machineExpanded ? "Hide" : "Compare"}</em>
            </button>
            {machineExpanded && (
              <div className="machine-lines">
                {(lyrics.machine_lines.length ? lyrics.machine_lines : lyrics.lines).map((line) => (
                  <p key={line.line_id}>
                    {(formatTimestamp(line.start_time_s) || formatTimestamp(line.end_time_s)) && (
                      <span>
                        {formatTimestamp(line.start_time_s) || "—"}–{formatTimestamp(line.end_time_s) || "—"}
                      </span>
                    )}
                    {line.text}
                    {line.filter_state === "needs_review" && (
                      <small className="unclear-lyric-notice">
                        {line.review_notice || "Possible unclear lyric — please review"}
                      </small>
                    )}
                  </p>
                ))}
              </div>
            )}
          </div>

          {lyrics.review_warnings.length > 0 && (
            <div className="transcript-warnings">
              <b>Review suggested</b>
              <ul>
                {lyrics.review_warnings.map((warning) => (
                  <li key={warning}>{warning.replaceAll("_", " ")}</li>
                ))}
              </ul>
            </div>
          )}

          <label className="lyrics-editor-label">
            <span>{sourceLabel}</span>
            <small>{dirty ? "Unsaved changes" : lyrics.confirmed ? "Trusted analysis source" : "Not confirmed"}</small>
          </label>
          <textarea
            className="lyrics-editor"
            value={editorValue}
            onChange={(event) => onChange(event.target.value)}
            spellCheck
            aria-label="Editable lyric draft"
            placeholder="The machine transcript will appear here when core processing finishes."
          />

          <div className="lyrics-review-actions">
            <button
              type="button"
              className="save-draft-button"
              onClick={onSave}
              disabled={saving || confirming || !editorValue.trim()}
            >
              {saving ? "Saving…" : "Save draft"}
            </button>
            <button
              type="button"
              className="confirm-lyrics-button"
              onClick={onConfirm}
              disabled={saving || confirming || !editorValue.trim() || (!dirty && storedReviewStatus === "confirmed")}
            >
              {confirming ? "Confirming…" : "Confirm lyrics"}
            </button>
          </div>
          {feedback && <p className="inline-alert success">{feedback}</p>}
          {error && <p className="inline-alert error">{error}</p>}
          {dirty && storedReviewStatus === "confirmed" && (
            <p className="stale-warning">
              These edits are not confirmed. Previous guidance must be regenerated after you save and reconfirm.
            </p>
          )}
        </>
      )}
    </section>
  );
}
