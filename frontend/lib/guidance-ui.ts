import type {
  GuidanceAnalysis,
  GuidancePhrase,
  WorkflowStatus,
} from "./vocalis-api";

export type GuidanceViewState =
  | "review"
  | "draft"
  | "confirmed"
  | "processing"
  | "ready"
  | "stale"
  | "failed"
  | "missing";

export function formatGuidanceTime(value: number | null) {
  if (value == null || !Number.isFinite(value)) return "--:--";
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes}:${seconds.toString().padStart(2, "0")}`;
}

export function readableToken(value: string | null | undefined) {
  return (value || "Unavailable")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

export function emotionDisplayLabel(phrase: GuidancePhrase) {
  if (phrase.emotional_direction?.emotional_intention) {
    return phrase.emotional_direction.emotional_intention;
  }
  const primary = phrase.emotion.primary;
  if (!primary || primary === "ambiguous" || primary === "neutral_or_ambiguous") {
    return "Steady, natural delivery";
  }
  return readableToken(primary);
}

export function relationText(
  relation: GuidancePhrase["guidance"]["alternative"],
) {
  if (!relation) return null;
  if (typeof relation === "string") return relation;
  if (relation.technique && relation.instruction) {
    return `${relation.technique}: ${relation.instruction}`;
  }
  return relation.instruction || relation.technique || null;
}

export function layeredPhraseStatus(phrase: GuidancePhrase) {
  const layered = phrase.layered_guidance;
  if (!layered) return phrase.guidance.available ? "Guidance ready" : "Not generated";
  if (layered.status_flags.blocked_non_lyric) return "Guidance blocked";
  if (layered.status_flags.timing_uncertain) return "Timing uncertain";
  if (layered.repeat.same_core_guidance) return "Repeated phrase";
  if (layered.interpretation_available && layered.technique_available) {
    return "Interpretation and technique";
  }
  if (layered.interpretation_available) return "Interpretation available";
  if (layered.status_flags.short_vocalisation) return "Short vocalisation";
  return "Needs review";
}

export function learnerPhraseStatus(phrase: GuidancePhrase) {
  if (phrase.vocal_coaching) {
    return phrase.vocal_coaching.suggested_learner_approach.name;
  }
  const learner = phrase.learner_guidance;
  if (!learner) return "Not generated";
  if (phrase.ui_state === "blocked") return "Guidance blocked";
  if (learner.short_vocalisation) return "Vocalisation guidance";
  if (learner.repeat.same_core_guidance) return "Repeated guidance";
  if (learner.recommendation) return learner.recommendation.technique_name;
  return "Delivery guidance";
}

export function guidanceViewState(
  workflow: WorkflowStatus | null,
  analysis: GuidanceAnalysis | null,
  dirtyLyrics: boolean,
): GuidanceViewState {
  if (!workflow) return "review";
  if (
    workflow.state === "lyrics_draft_saved"
    || workflow.lyric_review_status === "draft_saved"
  ) return "draft";
  if (workflow.lyric_review_status !== "confirmed") return "review";
  if (dirtyLyrics) return "stale";
  if (workflow.state === "post_review_processing") return "processing";
  if (workflow.state === "failed") return "failed";
  if (workflow.state !== "guidance_ready") return "confirmed";
  if (!analysis || !analysis.current_for_confirmed_lyrics) return "stale";
  if (
    analysis.availability.learner_guidance?.status !== "available"
    || (
      analysis.availability.vocal_coaching
      && analysis.availability.vocal_coaching.status !== "available"
    )
    || (
      analysis.availability.emotional_direction
      && analysis.availability.emotional_direction.status !== "available"
    )
    || analysis.phrases.length === 0
  ) {
    return "missing";
  }
  return "ready";
}

export function guidanceStateMessage(state: GuidanceViewState) {
  return {
    review: "Review and confirm the lyrics before generating guided lyrics.",
    draft: "The edited lyric draft is saved. Confirm it before generating guided lyrics.",
    confirmed: "Lyrics are confirmed. Generate guidance to prepare the lyric view.",
    processing: "Lyric timing and vocal guidance are being prepared.",
    ready: "Follow the lyrics and open a coaching mark when you need help.",
    stale: "The lyrics changed. Confirm them and regenerate guidance before viewing these results.",
    failed: "Guidance processing stopped. Resume it from the workflow panel.",
    missing: "Guidance finished, but its presentation output is unavailable.",
  }[state];
}

export function guidancePhraseNotice(phrase: GuidancePhrase) {
  const learner = phrase.learner_guidance;
  if (phrase.ui_state === "blocked") {
    return "Guidance was blocked because this phrase could not be verified as song lyrics.";
  }
  if (phrase.ui_state === "provisional" || phrase.ui_state === "needs_review") {
    return "This result is provisional because the lyric or timing may need review.";
  }
  if (learner?.overall_confidence === "insufficient_evidence") {
    return "Evidence is limited, so this phrase keeps to pitch, rhythm, and lyric clarity.";
  }
  return null;
}

export function phraseAtPlaybackTime(
  phrases: GuidancePhrase[],
  time: number,
  fallbackIndex = 0,
) {
  const index = phrases.findIndex(
    (phrase) => (
      phrase.start_time_s != null
      && phrase.end_time_s != null
      && time >= phrase.start_time_s
      && time < phrase.end_time_s
    ),
  );
  return index >= 0 ? index : fallbackIndex;
}
