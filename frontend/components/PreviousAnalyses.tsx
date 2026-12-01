"use client";

import type { ProjectListItem } from "@/lib/vocalis-api";
import { displayUpdatedTime, workflowStateLabel } from "@/lib/workflow-ui";

type PreviousAnalysesProps = {
  projects: ProjectListItem[];
  loading: boolean;
  error: string | null;
  deletingProjectId: string | null;
  onOpen: (projectId: string) => void;
  onDelete: (project: ProjectListItem) => void;
  onRefresh: () => void;
  onNewAnalysis: () => void;
};

export function PreviousAnalyses({
  projects,
  loading,
  error,
  deletingProjectId,
  onOpen,
  onDelete,
  onRefresh,
  onNewAnalysis,
}: PreviousAnalysesProps) {
  return (
    <main className="launch-shell history-shell">
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />
      <header className="launch-nav">
        <div className="brand-lockup"><span className="mini-mark"><i /><i /><i /><i /></span><span>VOCALIS</span></div>
        <button type="button" className="new-analysis" onClick={onNewAnalysis}>
          Analyse a new song
        </button>
      </header>

      <section className="history-panel panel">
        <div className="history-heading">
          <div>
            <span className="section-kicker">HISTORY</span>
            <h1>Previous analyses</h1>
            <p>Open a stored result explicitly. Previous work is never reused for a new upload.</p>
          </div>
          <button type="button" className="text-button" onClick={onRefresh} disabled={loading}>
            {loading ? "Refreshing…" : "Refresh"}
          </button>
        </div>

        {error && <p className="inline-alert error">{error}</p>}
        {!error && !loading && projects.length === 0 && (
          <div className="history-empty">
            <b>No previous analyses</b>
            <span>Your completed and in-progress songs will appear here.</span>
          </div>
        )}

        <div className="history-list">
          {projects.map((item) => (
            <article className="history-row" key={item.project_id}>
              <div className="history-row-copy">
                <span className="project-option-dot" />
                <div>
                  <b>{item.title}</b>
                  <small>{item.original_filename}</small>
                  <em>{displayUpdatedTime(item.created_at_utc)} · {workflowStateLabel(item)}</em>
                </div>
              </div>
              <div className="history-actions">
                <button type="button" className="history-open" onClick={() => onOpen(item.project_id)}>
                  Open result
                </button>
                <button
                  type="button"
                  className="history-delete"
                  disabled={deletingProjectId === item.project_id}
                  onClick={() => onDelete(item)}
                >
                  {deletingProjectId === item.project_id ? "Deleting…" : "Delete"}
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>
    </main>
  );
}

