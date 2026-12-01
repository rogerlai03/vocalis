"use client";

import { useState } from "react";

import { getPhraseEvidence, type PhraseEvidence } from "@/lib/vocalis-api";
import { readableToken } from "@/lib/guidance-ui";

type GuidanceEvidencePanelProps = {
  projectId: string;
  phraseId: string;
  available: boolean;
};

type EvidenceFact = { label: string; value: string };

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function number(value: unknown) {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function text(value: unknown) {
  return typeof value === "string" && value ? value : null;
}

function percent(value: unknown) {
  const parsed = number(value);
  return parsed == null ? null : `${Math.round(parsed * 100)}%`;
}

function setupName(value: unknown) {
  const labels: Record<string, string> = {
    chest: "Chest voice",
    mixed: "Mixed voice",
    uncertain: "Uncertain",
    unavailable: "Unavailable",
    head_or_falsetto_dominant: "Head/Falsetto-dominant",
  };
  return typeof value === "string" ? labels[value] || readableToken(value) : null;
}

function firstRecommendation(evidence: PhraseEvidence) {
  const recommendation = record(evidence.recommendation);
  const recommendations = Array.isArray(recommendation.recommendations)
    ? recommendation.recommendations
    : [];
  return record(recommendations[0]);
}

function evidenceFacts(evidence: PhraseEvidence): EvidenceFact[] {
  const alignment = record(evidence.alignment);
  const quality = record(evidence.lyric_quality);
  const qualityEvidence = record(quality.evidence);
  const emotion = record(evidence.emotion);
  const recommendation = firstRecommendation(evidence);
  const musical = record(recommendation.musical_evidence);
  const learner = record(evidence.learner_guidance);
  const learnerConfidence = record(learner.confidence);
  const detected = record(learner.detected_vocal_approach);
  const register = record(evidence.experimental_register);
  const registerProbabilities = record(register.probabilities);
  const dynamics = record(evidence.vocal_dynamics);
  const dynamicEvidence = record(dynamics.evidence);
  const start = number(alignment.start_s);
  const end = number(alignment.end_s);
  const targetStart = number(recommendation.target_start_time_s);
  const targetEnd = number(recommendation.target_end_time_s);
  const facts: Array<EvidenceFact | null> = [
    start != null && end != null
      ? { label: "Phrase duration", value: `${Math.max(0, end - start).toFixed(2)} seconds` }
      : null,
    percent(quality.transcript_quality_score)
      ? { label: "Lyric quality", value: percent(quality.transcript_quality_score)! }
      : null,
    percent(qualityEvidence.alignment_coverage)
      ? { label: "Word alignment", value: percent(qualityEvidence.alignment_coverage)! }
      : null,
    percent(emotion.confidence)
      ? { label: "Emotion confidence", value: percent(emotion.confidence)! }
      : null,
    text(learner.overall_confidence)
      ? { label: "Guidance confidence", value: readableToken(text(learner.overall_confidence)) }
      : null,
    text(learnerConfidence.weakest_component)
      ? { label: "Weakest evidence", value: readableToken(text(learnerConfidence.weakest_component)) }
      : null,
    text(detected.label)
      ? { label: "Detected approach", value: text(detected.label)! }
      : null,
    text(detected.confidence)
      ? {
          label: "Detection confidence",
          value: `${readableToken(text(detected.confidence))}${percent(detected.confidence_score) ? ` · ${percent(detected.confidence_score)}` : ""}`,
        }
      : null,
    setupName(register.predicted_register)
      ? { label: "Experimental register", value: setupName(register.predicted_register)! }
      : null,
    percent(register.confidence)
      ? { label: "Register confidence", value: percent(register.confidence)! }
      : null,
    percent(registerProbabilities.chest)
      ? { label: "Chest evidence", value: percent(registerProbabilities.chest)! }
      : null,
    percent(registerProbabilities.mixed)
      ? { label: "Mixed evidence", value: percent(registerProbabilities.mixed)! }
      : null,
    percent(registerProbabilities.head_or_falsetto_dominant)
      ? { label: "Head/Falsetto evidence", value: percent(registerProbabilities.head_or_falsetto_dominant)! }
      : null,
    typeof register.conflict_detected === "boolean"
      ? { label: "Register-model conflict", value: register.conflict_detected ? "Detected" : "Not detected" }
      : null,
    targetStart != null && targetEnd != null
      ? { label: "Target duration", value: `${Math.max(0, targetEnd - targetStart).toFixed(2)} seconds` }
      : null,
    number(musical.note_count) != null
      ? { label: "Notes in phrase", value: String(number(musical.note_count)) }
      : null,
    number(musical.maximum_note_duration_s) != null
      ? { label: "Longest detected note", value: `${number(musical.maximum_note_duration_s)!.toFixed(2)} seconds` }
      : null,
    number(musical.pitch_range_semitones) != null
      ? { label: "Pitch span", value: `${number(musical.pitch_range_semitones)} semitones` }
      : null,
    text(recommendation.support_status)
      ? { label: "Evidence basis", value: readableToken(text(recommendation.support_status)) }
      : null,
    percent(recommendation.final_suitability_score)
      ? { label: "Suitability", value: percent(recommendation.final_suitability_score)! }
      : null,
    percent(recommendation.musical_feasibility_score)
      ? { label: "Musical feasibility", value: percent(recommendation.musical_feasibility_score)! }
      : null,
    text(dynamics.dynamic)
      ? { label: "Detected dynamic", value: readableToken(text(dynamics.dynamic)) }
      : null,
    percent(dynamics.confidence)
      ? { label: "Dynamic confidence", value: percent(dynamics.confidence)! }
      : null,
    number(dynamicEvidence.endpoint_change_db) != null
      ? { label: "Vocal-level change", value: `${number(dynamicEvidence.endpoint_change_db)!.toFixed(1)} dB` }
      : null,
    percent(dynamicEvidence.voiced_coverage)
      ? { label: "Voiced coverage", value: percent(dynamicEvidence.voiced_coverage)! }
      : null,
  ];
  return facts.filter((fact): fact is EvidenceFact => fact !== null);
}

function evidenceReasons(evidence: PhraseEvidence) {
  const recommendation = firstRecommendation(evidence);
  const emotion = record(evidence.emotion);
  const salientWords = Array.isArray(emotion.salient_words)
    ? emotion.salient_words.map(record)
    : [];
  const salient = salientWords.map((word) => text(word.word)).find(Boolean);
  const decisions = Array.isArray(recommendation.decision_reasons)
    ? recommendation.decision_reasons.filter(
        (item): item is string => typeof item === "string",
      )
    : [];
  const blocked = Array.isArray(recommendation.rejection_reasons)
    ? recommendation.rejection_reasons.filter(
        (item): item is string => typeof item === "string",
      )
    : [];
  return { salient, decisions: decisions.slice(0, 3), blocked: blocked.slice(0, 3) };
}

export function GuidanceEvidencePanel({
  projectId,
  phraseId,
  available,
}: GuidanceEvidencePanelProps) {
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [evidence, setEvidence] = useState<PhraseEvidence | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function toggle() {
    const nextOpen = !open;
    setOpen(nextOpen);
    if (!nextOpen || evidence || loading || !available) return;
    setLoading(true);
    setError(null);
    try {
      setEvidence(await getPhraseEvidence(projectId, phraseId));
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : "Technical evidence could not be loaded.",
      );
    } finally {
      setLoading(false);
    }
  }

  const facts = evidence ? evidenceFacts(evidence) : [];
  const reasons = evidence ? evidenceReasons(evidence) : null;

  return (
    <section className="guidance-evidence">
      <button
        type="button"
        className="guidance-evidence-toggle"
        onClick={() => void toggle()}
        aria-expanded={open}
        disabled={!available}
      >
        <span>Why did the system choose this?</span>
        <em>{open ? "Hide evidence" : available ? "Show evidence" : "Evidence unavailable"}</em>
      </button>
      {open && (
        <div className="guidance-evidence-body">
          {loading && <p>Loading the phrase evidence…</p>}
          {error && <p className="inline-alert error">{error}</p>}
          {!loading && !error && evidence && (
            <>
              {facts.length > 0 && (
                <div className="evidence-facts">
                  {facts.map((fact) => (
                    <div key={fact.label}>
                      <span>{fact.label}</span>
                      <strong>{fact.value}</strong>
                    </div>
                  ))}
                </div>
              )}
              {reasons?.salient && <p><b>Salient word:</b> {reasons.salient}</p>}
              {reasons?.decisions.length ? (
                <div className="evidence-reasons">
                  <b>Supporting reasons</b>
                  <ul>{reasons.decisions.map((reason) => <li key={reason}>{reason}</li>)}</ul>
                </div>
              ) : null}
              {reasons?.blocked.length ? (
                <div className="evidence-reasons blocked">
                  <b>Why stronger candidates were withheld</b>
                  <ul>{reasons.blocked.map((reason) => <li key={reason}>{reason}</li>)}</ul>
                </div>
              ) : null}
              {facts.length === 0 && !reasons?.salient && !reasons?.decisions.length && !reasons?.blocked.length && (
                <p>No additional readable evidence is available for this phrase.</p>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}
