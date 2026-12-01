"use client";

import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import {
  formatElapsed,
  type ProcessingProgressView,
} from "@/lib/processing-progress";

type ProcessingProgressModalProps = {
  progress: ProcessingProgressView;
  onContinueBackground: () => void;
  onRetry?: () => void;
  onReturn: () => void;
};

function stageIcon(status: ProcessingProgressView["stages"][number]["status"]) {
  if (status === "completed") return "✓";
  if (status === "failed") return "!";
  if (status === "active") return "●";
  return "○";
}

export function ProcessingProgressModal({
  progress,
  onContinueBackground,
  onRetry,
  onReturn,
}: ProcessingProgressModalProps) {
  const headingRef = useRef<HTMLHeadingElement>(null);
  const [now, setNow] = useState(() => Date.now());
  const [technicalOpen, setTechnicalOpen] = useState(false);

  useEffect(() => {
    const previousFocus = document.activeElement instanceof HTMLElement
      ? document.activeElement
      : null;
    headingRef.current?.focus();
    return () => previousFocus?.focus();
  }, []);

  useEffect(() => {
    if (progress.failed) return;
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, [progress.failed]);

  return createPortal(
    <div className="processing-modal-backdrop">
      <section
        className={`processing-progress-modal ${progress.failed ? "failed" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby="processing-modal-title"
        aria-describedby="processing-modal-description"
      >
        <header className="processing-modal-heading">
          <div>
            <span className="section-kicker">
              {progress.phase === "initial" ? "INITIAL SONG ANALYSIS" : "CONFIRMED LYRIC ANALYSIS"}
            </span>
            <h2 id="processing-modal-title" ref={headingRef} tabIndex={-1}>
              {progress.failed ? "Processing needs attention" : progress.heading}
            </h2>
            <p id="processing-modal-description">
              {progress.failed
                ? progress.errorMessage
                : "Vocalis is working from the real song data. Longer or more complex songs may take more time."}
            </p>
          </div>
          <div className="processing-progress-value" aria-label={`${progress.progressLabel}: ${progress.progress}%`}>
            <strong>{progress.progress}%</strong>
          </div>
        </header>

        <div className="processing-current-stage" aria-live="polite" aria-atomic="true">
          <span>{progress.failed ? "Stopped at" : "Currently working on"}</span>
          <strong>{progress.currentStage.label}</strong>
          <p>{progress.currentStage.description}</p>
        </div>

        <ol className="processing-stage-list" aria-label="Processing stages">
          {progress.stages.map((stage) => (
            <li className={stage.status} key={stage.id} aria-current={stage.status === "active" ? "step" : undefined}>
              <i aria-hidden="true">{stageIcon(stage.status)}</i>
              <span>{stage.label}</span>
              <small>
                {stage.status === "completed" ? "Completed" : stage.status === "active" ? "In progress" : stage.status === "failed" ? "Failed" : "Waiting"}
              </small>
            </li>
          ))}
        </ol>

        <footer className="processing-modal-footer">
          <div>
            <span>Elapsed time</span>
            <strong>{
              progress.failed && !progress.startedAtUtc
                ? "Stopped"
                : formatElapsed(
                    progress.startedAtUtc,
                    progress.failed && progress.stoppedAtUtc
                      ? Date.parse(progress.stoppedAtUtc)
                      : now,
                    progress.failed,
                  )
            }</strong>
          </div>
          <div className="processing-modal-actions">
            {progress.failed ? (
              <>
                {onRetry && <button type="button" className="processing-primary-action" onClick={onRetry}>Retry processing</button>}
                <button type="button" className="processing-secondary-action" onClick={onReturn}>Return to project</button>
              </>
            ) : (
              <button type="button" className="processing-secondary-action" onClick={onContinueBackground}>
                Continue in background
              </button>
            )}
          </div>
        </footer>
        {progress.failed && (
          <div className="processing-technical-evidence">
            <button
              type="button"
              aria-expanded={technicalOpen}
              onClick={() => setTechnicalOpen((value) => !value)}
            >
              Technical evidence
            </button>
            {technicalOpen && (
              <p>The internal exception was saved in the project pipeline log. Learner-facing views omit file paths and stack traces.</p>
            )}
          </div>
        )}
      </section>
    </div>,
    document.body,
  );
}

type CompactProcessingIndicatorProps = {
  progress: ProcessingProgressView;
  onOpen: () => void;
};

export function CompactProcessingIndicator({ progress, onOpen }: CompactProcessingIndicatorProps) {
  return (
    <button
      type="button"
      className={`compact-processing-indicator ${progress.failed ? "failed" : ""}`}
      onClick={onOpen}
      aria-label={`Open processing progress. ${progress.currentStage.label}, ${progress.progress}% complete.`}
    >
      <i aria-hidden="true">{progress.failed ? "!" : "●"}</i>
      <span><b>{progress.currentStage.label}</b><small>{progress.failed ? "Needs attention" : `${progress.progress}% complete`}</small></span>
      <em>View</em>
    </button>
  );
}
