"use client";

import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { GuidanceEvidencePanel } from "@/components/GuidanceEvidencePanel";
import {
  GuidanceEditor,
  type GuidanceEditSelection,
} from "@/components/GuidanceEditor";
import {
  formatGuidanceTime,
  guidanceStateMessage,
  guidanceViewState,
} from "@/lib/guidance-ui";
import {
  activeWordIdAtTime,
  marksEndingAtWord,
  marksForWord,
  phraseLevelMarks,
  techniqueIcon,
  type LyricGuidanceMark,
} from "@/lib/lyric-guidance";
import type {
  GuidanceAnalysis,
  GuidancePhrase,
  LyricGuidanceMarkData,
  WorkflowStatus,
} from "@/lib/vocalis-api";
import { deleteGuidanceAnnotation } from "@/lib/vocalis-api";
import { placeTooltip, type TooltipPlacement } from "@/lib/tooltip-position";
import {
  resolveVisibleMarkId,
  togglePinnedMarkId,
} from "@/lib/guidance-tooltip-state";

type GuidanceExplorerProps = {
  projectId: string;
  workflow: WorkflowStatus | null;
  analysis: GuidanceAnalysis | null;
  loading: boolean;
  error: string | null;
  dirtyLyrics: boolean;
  currentTime: number;
  activePhraseIndex: number;
  selectedReviewPhraseIndex: number;
  onRetry: () => void;
  onSelectPhrase: (index: number) => void;
  onPlayFromPhrase: (index: number, startTime: number | null) => void;
  onGuidanceChanged: () => Promise<void> | void;
};

function GuidanceMark({
  mark,
  visible,
  pinned,
  onTransientOpen,
  onTransientClose,
  onTogglePin,
  onCloseAll,
}: {
  mark: LyricGuidanceMark;
  visible: boolean;
  pinned: boolean;
  onTransientOpen: () => void;
  onTransientClose: () => void;
  onTogglePin: () => void;
  onCloseAll: () => void;
}) {
  const tooltipId = `${mark.mark_id}_tooltip`;
  const anchorRef = useRef<HTMLButtonElement>(null);
  const tooltipRef = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState<TooltipPlacement | null>(null);
  const closeTimerRef = useRef<number | null>(null);

  function cancelTransientClose() {
    if (closeTimerRef.current != null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }

  function openTransiently() {
    cancelTransientClose();
    onTransientOpen();
  }

  function closeTransiently() {
    cancelTransientClose();
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      onTransientClose();
    }, 90);
  }

  useEffect(() => () => cancelTransientClose(), []);

  useEffect(() => {
    if (!visible) return;
    function closeOnOutsidePointer(event: PointerEvent) {
      const target = event.target as Node | null;
      if (
        target
        && (anchorRef.current?.contains(target) || tooltipRef.current?.contains(target))
      ) return;
      onCloseAll();
    }
    function closeOnEscape(event: KeyboardEvent) {
      if (event.key === "Escape") onCloseAll();
    }
    document.addEventListener("pointerdown", closeOnOutsidePointer, true);
    document.addEventListener("keydown", closeOnEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOnOutsidePointer, true);
      document.removeEventListener("keydown", closeOnEscape);
    };
  }, [visible, onCloseAll]);

  useLayoutEffect(() => {
    if (!visible) return;
    function updatePosition() {
      const anchor = anchorRef.current?.getBoundingClientRect();
      const tooltip = tooltipRef.current?.getBoundingClientRect();
      if (!anchor || !tooltip) return;
      setPosition(placeTooltip(
        anchor,
        tooltip,
        { width: window.innerWidth, height: window.innerHeight },
      ));
    }
    updatePosition();
    window.addEventListener("resize", updatePosition);
    document.addEventListener("scroll", updatePosition, true);
    return () => {
      window.removeEventListener("resize", updatePosition);
      document.removeEventListener("scroll", updatePosition, true);
    };
  }, [visible]);

  return (
    <>
      <button
        ref={anchorRef}
        type="button"
        className={`inline-guidance-mark ${mark.kind} ${pinned ? "open" : ""}`}
        aria-label={`${mark.technique_name} guidance`}
        aria-expanded={visible}
        aria-describedby={visible ? tooltipId : undefined}
        onPointerEnter={openTransiently}
        onPointerLeave={closeTransiently}
        onFocus={openTransiently}
        onBlur={closeTransiently}
        onClick={(event) => {
          event.stopPropagation();
          cancelTransientClose();
          onTogglePin();
        }}
      >
        <span aria-hidden="true">{techniqueIcon(mark.technique_name, mark.kind)}</span>
        {(mark.edited || mark.origin === "manual") && (
          <small aria-label={mark.origin === "manual" ? "Teacher note" : "Edited guidance"}>âœŽ</small>
        )}
      </button>
      {visible && typeof document !== "undefined" && createPortal(
        <div
          ref={tooltipRef}
          className="guidance-tooltip-overlay"
          id={tooltipId}
          role="tooltip"
          onPointerEnter={openTransiently}
          onPointerLeave={closeTransiently}
          data-placement={position?.placement ?? "above"}
          style={{
            left: position?.left ?? 0,
            top: position?.top ?? 0,
            visibility: position ? "visible" : "hidden",
          }}
        >
          <b>{mark.tooltip.approach}</b>
          {mark.tooltip.definition && (
            <span><strong>What</strong>{mark.tooltip.definition}</span>
          )}
          <span><strong>Try</strong>{mark.tooltip.what_to_do}</span>
          <span><strong>Where</strong>{mark.tooltip.where_to_apply}</span>
          <span><strong>Why</strong>{mark.tooltip.why_it_fits}</span>
        </div>,
        document.body,
      )}
    </>
  );
}

function LyricLine({
  phrase,
  currentTime,
  active,
  selected,
  openMarkId,
  pinnedMarkId,
  onTransientMark,
  onToggleMark,
  onCloseMarks,
  editing,
  onEditWord,
  onEditPhrase,
  onEditMark,
  onSelect,
  onPlay,
}: {
  phrase: GuidancePhrase;
  currentTime: number;
  active: boolean;
  selected: boolean;
  openMarkId: string | null;
  pinnedMarkId: string | null;
  onTransientMark: (markId: string | null) => void;
  onToggleMark: (markId: string) => void;
  onCloseMarks: () => void;
  editing: boolean;
  onEditWord: (wordId: string, extend: boolean) => void;
  onEditPhrase: () => void;
  onEditMark: (mark: LyricGuidanceMarkData) => void;
  onSelect: () => void;
  onPlay: () => void;
}) {
  const words = phrase.lyric_rendering?.words ?? [];
  const marks = phrase.lyric_rendering?.guidance_marks ?? [];
  const activeWordId = active ? activeWordIdAtTime(words, currentTime) : null;
  const lineMarks = phraseLevelMarks(marks);

  return (
    <article
      className={[
        "guided-lyric-line",
        active ? "playing" : "",
        selected ? "selected" : "",
        phrase.ui_state,
      ].filter(Boolean).join(" ")}
      data-phrase-id={phrase.phrase_id}
      onClick={onSelect}
    >
      <div className="guided-lyric-line-meta">
        <span>{formatGuidanceTime(phrase.start_time_s)}</span>
        {active && <em>Now singing</em>}
      </div>

      <div className="guided-lyric-copy" aria-label={phrase.lyrics}>
        {words.length > 0 ? words.map((word) => {
          const wordMarks = marksForWord(marks, word.word_id);
          const endingMarks = marksEndingAtWord(marks, word.word_id);
          return (
            <span
              className={[
                "karaoke-word",
                activeWordId === word.word_id ? "active" : "",
                wordMarks.length > 0 ? "guided" : "",
                wordMarks.some((mark) => mark.scope === "span") ? "guided-span" : "",
              ].filter(Boolean).join(" ")}
              data-word-id={word.word_id}
              data-start-time={word.start_time_s ?? undefined}
              data-end-time={word.end_time_s ?? undefined}
              key={word.word_id}
              onClick={(event) => {
                if (!editing) return;
                event.stopPropagation();
                onEditWord(word.word_id, event.shiftKey);
              }}
            >
              {word.text}
              {endingMarks.map((mark) => (
                <GuidanceMark
                  key={mark.mark_id}
                  mark={mark}
                  visible={openMarkId === mark.mark_id}
                  pinned={pinnedMarkId === mark.mark_id}
                  onTransientOpen={() => onTransientMark(mark.mark_id)}
                  onTransientClose={() => onTransientMark(null)}
                  onTogglePin={() => editing ? onEditMark(mark) : onToggleMark(mark.mark_id)}
                  onCloseAll={onCloseMarks}
                />
              ))}
            </span>
          );
        }) : <span className="karaoke-word">{phrase.lyrics}</span>}

        {lineMarks.map((mark) => (
          <GuidanceMark
            key={mark.mark_id}
            mark={mark}
            visible={openMarkId === mark.mark_id}
            pinned={pinnedMarkId === mark.mark_id}
            onTransientOpen={() => onTransientMark(mark.mark_id)}
            onTransientClose={() => onTransientMark(null)}
            onTogglePin={() => editing ? onEditMark(mark) : onToggleMark(mark.mark_id)}
            onCloseAll={onCloseMarks}
          />
        ))}
      </div>

      {editing && (
        <button type="button" className="annotate-lyric-line" onClick={(event) => {
          event.stopPropagation();
          onEditPhrase();
        }}>Annotate this line</button>
      )}

      <button
        type="button"
        className="lyric-play-from-here"
        onClick={(event) => {
          event.stopPropagation();
          onPlay();
        }}
      >
        ▶ Play from here
      </button>

    </article>
  );
}

function SecondaryGuidance({
  projectId,
  phrase,
}: {
  projectId: string;
  phrase: GuidancePhrase;
}) {
  const coaching = phrase.vocal_coaching;
  const learner = phrase.learner_guidance;
  const emotional = phrase.emotional_direction;
  if (!coaching && !learner) return null;

  return (
    <details className="secondary-guidance-panel">
      <summary>More guidance for “{phrase.lyrics}”</summary>
      <div className="secondary-guidance-content">
        <section>
          <span>How it can feel</span>
          <p>{emotional?.emotional_intention ?? learner?.emotional_intention}</p>
        </section>
        <section>
          <span>Try this</span>
          <p>{coaching?.how_to_do[0] ?? learner?.suggested_approach[0]}</p>
        </section>
        <section>
          <span>Quick practice</span>
          <p>{coaching?.quick_practice ?? "Speak the lyric in rhythm, then sing it comfortably."}</p>
        </section>
        {(coaching?.safety_note || coaching?.what_to_avoid) && (
          <section className="secondary-safety-note">
            <span>Keep it comfortable</span>
            <p>{coaching.safety_note ?? coaching.what_to_avoid}</p>
          </section>
        )}
        <GuidanceEvidencePanel
          key={`${projectId}:${phrase.phrase_id}`}
          projectId={projectId}
          phraseId={phrase.phrase_id}
          available={phrase.evidence_available}
        />
      </div>
    </details>
  );
}

export function GuidanceExplorer({
  projectId,
  workflow,
  analysis,
  loading,
  error,
  dirtyLyrics,
  currentTime,
  activePhraseIndex,
  selectedReviewPhraseIndex,
  onRetry,
  onSelectPhrase,
  onPlayFromPhrase,
  onGuidanceChanged,
}: GuidanceExplorerProps) {
  const viewState = guidanceViewState(workflow, analysis, dirtyLyrics);
  const phrases = useMemo(() => analysis?.phrases ?? [], [analysis?.phrases]);
  const selectedIndex = Math.min(
    selectedReviewPhraseIndex,
    Math.max(phrases.length - 1, 0),
  );
  const selected = phrases[selectedIndex];
  const [transientMarkId, setTransientMarkId] = useState<string | null>(null);
  const [pinnedMarkId, setPinnedMarkId] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [editSelection, setEditSelection] = useState<GuidanceEditSelection | null>(null);
  const requestedOpenMarkId = resolveVisibleMarkId(transientMarkId, pinnedMarkId);
  const availableMarkIds = useMemo(() => new Set(
    phrases.flatMap((phrase) => (
      phrase.lyric_rendering?.guidance_marks ?? []
    ).map((mark) => mark.mark_id)),
  ), [phrases]);
  const openMarkId = requestedOpenMarkId && availableMarkIds.has(requestedOpenMarkId)
    ? requestedOpenMarkId
    : null;
  const summary = analysis?.summary;
  const summaryText = useMemo(() => {
    if (!summary) return null;
    return `${summary.phrase_count} lyric lines · ${summary.lyric_guidance_mark_count ?? 0} guidance marks`;
  }, [summary]);

  function annotationFor(mark: LyricGuidanceMarkData) {
    const annotations = analysis?.manual_guidance?.annotations ?? [];
    return annotations.find((item) => (
      item.annotation_id === mark.manual_annotation_id
      || item.original_ai_annotation_reference === mark.mark_id
    ));
  }

  function selectMarkForEditing(phrase: GuidancePhrase, mark: LyricGuidanceMarkData) {
    const words = phrase.lyric_rendering.words;
    const targeted = words.filter((word) => mark.word_ids.includes(word.word_id));
    const original = phrase.lyric_rendering.original_guidance_marks?.find(
      (item) => item.mark_id === (mark.original_ai_annotation_reference ?? mark.mark_id),
    );
    setEditSelection({
      phraseId: phrase.phrase_id,
      targetType: mark.scope,
      wordIds: mark.word_ids,
      targetText: targeted.length ? targeted.map((word) => word.text).join(" ") : phrase.lyrics,
      mark: original ?? mark,
      annotation: annotationFor(mark),
    });
  }

  function selectWordForEditing(phrase: GuidancePhrase, wordId: string, extend: boolean) {
    const words = phrase.lyric_rendering.words;
    let selectedIds = [wordId];
    if (extend && editSelection?.phraseId === phrase.phrase_id && editSelection.wordIds.length) {
      const start = words.findIndex((word) => word.word_id === editSelection.wordIds[0]);
      const end = words.findIndex((word) => word.word_id === wordId);
      if (start >= 0 && end >= 0) {
        selectedIds = words.slice(Math.min(start, end), Math.max(start, end) + 1).map((word) => word.word_id);
      }
    }
    setEditSelection({
      phraseId: phrase.phrase_id,
      targetType: selectedIds.length > 1 ? "span" : "word",
      wordIds: selectedIds,
      targetText: words.filter((word) => selectedIds.includes(word.word_id)).map((word) => word.text).join(" "),
    });
  }

  return (
    <section
      id="guidance-explorer"
      className="guidance-explorer lyric-guidance-explorer panel"
      aria-label="Guided lyrics"
    >
      <div className="guidance-explorer-heading">
        <div>
          <span className="section-kicker">GUIDED LYRICS</span>
          <h3>Sing through the words.</h3>
          <p>{viewState === "ready"
            ? "Follow the highlighted words. Open a small mark when you want a singing tip."
            : guidanceStateMessage(viewState)}</p>
        </div>
        <div className="guidance-heading-badges">
          <span className="experimental-badge">Lyric guidance</span>
          {summaryText && viewState === "ready" && <small>{summaryText}</small>}
        </div>
        {viewState === "ready" && (
          <div className="guidance-edit-intro">
            <p>AI-generated guidance may contain mistakes. Review and edit it where necessary.</p>
            <span>Adjust the generated guidance to match your own teaching or performance style.</span>
            <button type="button" onClick={() => {
              setEditing((value) => !value);
              setEditSelection(null);
              setTransientMarkId(null);
              setPinnedMarkId(null);
            }}>{editing ? "Finish editing" : "Edit guidance"}</button>
          </div>
        )}
      </div>

      {loading && <p className="guidance-loading">Loading guided lyrics…</p>}
      {editing && (analysis?.manual_guidance?.annotations.some((item) => item.hidden)
        || (analysis?.manual_guidance?.needs_remapping.length ?? 0) > 0) && (
        <div className="guidance-edit-notices" aria-label="Saved guidance changes">
          {(analysis?.manual_guidance?.needs_remapping.length ?? 0) > 0 && (
            <p>{analysis?.manual_guidance?.needs_remapping.length} saved annotation(s) need remapping after the lyric alignment changed.</p>
          )}
          {(analysis?.manual_guidance?.annotations ?? []).filter((item) => item.hidden).map((item) => (
            <button
              type="button"
              key={item.annotation_id}
              onClick={async () => {
                await deleteGuidanceAnnotation(projectId, item.annotation_id);
                await onGuidanceChanged();
              }}
            >
              Restore hidden AI mark: {item.target_text}
            </button>
          ))}
        </div>
      )}
      {error && (
        <div className="guidance-api-error">
          <p className="inline-alert error">{error}</p>
          <button type="button" onClick={onRetry}>Try loading guidance again</button>
        </div>
      )}
      {!loading && !error && viewState !== "ready" && (
        <div className={`guidance-unavailable ${viewState}`}>
          <p>{guidanceStateMessage(viewState)}</p>
        </div>
      )}

      {!loading && !error && viewState === "ready" && selected && (
        <div className={`guided-lyrics-workspace ${editing ? "editing" : ""}`}>
          <div className="guided-lyrics-stage" aria-live="off">
            {phrases.map((phrase, index) => {
              const playing = index === activePhraseIndex
                && phrase.start_time_s != null
                && phrase.end_time_s != null
                && currentTime >= phrase.start_time_s
                && currentTime < phrase.end_time_s;
              return (
                <LyricLine
                  key={phrase.phrase_id}
                  phrase={phrase}
                  currentTime={currentTime}
                  active={playing}
                  selected={index === selectedIndex}
                  openMarkId={openMarkId}
                  pinnedMarkId={pinnedMarkId}
                  onTransientMark={setTransientMarkId}
                  onToggleMark={(markId) => {
                    onSelectPhrase(index);
                    setTransientMarkId(null);
                    setPinnedMarkId((current) => togglePinnedMarkId(current, markId));
                  }}
                  onCloseMarks={() => {
                    setTransientMarkId(null);
                    setPinnedMarkId(null);
                  }}
                  editing={editing}
                  onEditWord={(wordId, extend) => selectWordForEditing(phrase, wordId, extend)}
                  onEditPhrase={() => setEditSelection({
                    phraseId: phrase.phrase_id,
                    targetType: "phrase",
                    wordIds: [],
                    targetText: phrase.lyrics,
                  })}
                  onEditMark={(mark) => selectMarkForEditing(phrase, mark)}
                  onSelect={() => onSelectPhrase(index)}
                  onPlay={() => onPlayFromPhrase(index, phrase.start_time_s)}
                />
              );
            })}
          </div>
          {editing && editSelection ? (
            <GuidanceEditor
              key={`${editSelection.phraseId}:${editSelection.mark?.mark_id ?? (editSelection.wordIds.join("-") || "phrase")}:${editSelection.annotation?.annotation_id ?? "new"}`}
              projectId={projectId}
              selection={editSelection}
              onCancel={() => setEditSelection(null)}
              onChanged={onGuidanceChanged}
            />
          ) : (
            <SecondaryGuidance projectId={projectId} phrase={selected} />
          )}
        </div>
      )}
    </section>
  );
}
