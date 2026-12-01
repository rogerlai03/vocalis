"use client";

import { useState } from "react";

import {
  createGuidanceAnnotation,
  deleteGuidanceAnnotation,
  updateGuidanceAnnotation,
  type LyricGuidanceMarkData,
  type ManualGuidanceAnnotation,
  type ManualGuidanceInput,
} from "@/lib/vocalis-api";

export type GuidanceEditSelection = {
  phraseId: string;
  targetType: "word" | "span" | "phrase";
  wordIds: string[];
  targetText: string;
  mark?: LyricGuidanceMarkData;
  annotation?: ManualGuidanceAnnotation;
};

const TECHNIQUES = [
  "Belt", "Breathy tone", "Straight tone", "Vibrato", "Vocal fry",
  "Mixed voice", "Falsetto", "Pharyngeal", "Glissando", "Crescendo",
  "Decrescendo", "Natural delivery", "Custom",
];
const REGISTERS = [
  "Not specified", "Chest voice", "Head voice", "Mixed voice", "Falsetto",
  "Vocal fry", "Custom",
];

export function GuidanceEditor({
  projectId,
  selection,
  onCancel,
  onChanged,
}: {
  projectId: string;
  selection: GuidanceEditSelection;
  onCancel: () => void;
  onChanged: () => Promise<void> | void;
}) {
  const annotation = selection.annotation;
  const isAi = Boolean(selection.mark && selection.mark.origin !== "manual");
  const [technique, setTechnique] = useState(annotation?.manual_technique ?? "");
  const [register, setRegister] = useState(annotation?.manual_register ?? "Not specified");
  const [shortLabel, setShortLabel] = useState(annotation?.short_label ?? "");
  const [description, setDescription] = useState(annotation?.manual_description ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  function input(hidden = false): ManualGuidanceInput {
    return {
      target_type: selection.targetType,
      phrase_id: selection.phraseId,
      word_ids: selection.wordIds,
      original_ai_annotation_reference: isAi ? selection.mark?.mark_id ?? null : null,
      manual_technique: technique || null,
      manual_register: register,
      short_label: shortLabel || null,
      manual_description: description,
      hidden,
    };
  }

  async function persist(hidden = false) {
    if (!hidden && !technique && register === "Not specified" && !description.trim()) {
      setError("Add a technique, register, or manual description.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      if (annotation) {
        await updateGuidanceAnnotation(projectId, annotation.annotation_id, input(hidden));
      } else {
        await createGuidanceAnnotation(projectId, input(hidden));
      }
      await onChanged();
      onCancel();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Guidance could not be saved.");
    } finally {
      setBusy(false);
    }
  }

  async function remove() {
    if (!annotation) return;
    setBusy(true);
    setError(null);
    try {
      await deleteGuidanceAnnotation(projectId, annotation.annotation_id);
      await onChanged();
      onCancel();
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Guidance could not be restored.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <aside className="guidance-edit-panel" aria-label="Edit singing guidance">
      <header>
        <div><span>{annotation?.source === "manual" ? "TEACHER NOTE" : isAi ? "EDIT AI DRAFT" : "NEW GUIDANCE"}</span><h4>{selection.targetText}</h4></div>
        <button type="button" onClick={onCancel} aria-label="Close guidance editor">Close</button>
      </header>
      <label>
        <span>Singing technique</span>
        <select value={technique} onChange={(event) => setTechnique(event.target.value)}>
          <option value="">{isAi ? "Keep AI suggestion" : "Select a technique"}</option>
          {TECHNIQUES.map((item) => <option key={item}>{item}</option>)}
        </select>
      </label>
      <label>
        <span>Vocal register</span>
        <select value={register} onChange={(event) => setRegister(event.target.value)}>
          {REGISTERS.map((item) => <option key={item}>{item}</option>)}
        </select>
        <small>Manual register choice; this is not an automatic detection.</small>
      </label>
      <label>
        <span>Optional short label</span>
        <input value={shortLabel} maxLength={60} onChange={(event) => setShortLabel(event.target.value)} />
      </label>
      <label>
        <span>Manual description</span>
        <textarea value={description} maxLength={2000} onChange={(event) => setDescription(event.target.value)} placeholder="Add your own teaching or performance instruction." />
      </label>
      {error && <p className="inline-alert error">{error}</p>}
      <div className="guidance-edit-actions">
        <button type="button" className="guidance-edit-save" disabled={busy} onClick={() => void persist(false)}>Save</button>
        <button type="button" disabled={busy} onClick={onCancel}>Cancel</button>
        {isAi && <button type="button" disabled={busy} onClick={() => void persist(true)}>Hide mark</button>}
        {annotation && isAi && <button type="button" disabled={busy} onClick={() => void remove()}>Restore AI suggestion</button>}
        {annotation?.source === "manual" && <button type="button" disabled={busy} onClick={() => void remove()}>Delete teacher note</button>}
      </div>
    </aside>
  );
}
