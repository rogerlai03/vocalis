import assert from "node:assert/strict";
import test from "node:test";

import {
  emotionDisplayLabel,
  guidancePhraseNotice,
  guidanceStateMessage,
  guidanceViewState,
  layeredPhraseStatus,
  learnerPhraseStatus,
  phraseAtPlaybackTime,
  relationText,
} from "../lib/guidance-ui.ts";
import type {
  GuidanceAnalysis,
  LearnerGuidance,
  LayeredGuidance,
  GuidancePhrase,
  WorkflowStatus,
} from "../lib/vocalis-api.ts";

function workflow(overrides: Partial<WorkflowStatus> = {}): WorkflowStatus {
  return {
    project_id: "demo",
    state: "guidance_ready",
    active_stage: null,
    completed_stages: [],
    failed_stage: null,
    error: null,
    lyric_review_status: "confirmed",
    lyric_confirmation_timestamp: "2026-07-16T00:00:00Z",
    experimental_analysis_status: "completed",
    can_review_lyrics: true,
    can_explore_guidance: true,
    progress: 100,
    stages: [],
    updated_at_utc: null,
    ...overrides,
  };
}

function learner(overrides: Partial<LearnerGuidance> = {}): LearnerGuidance {
  return {
    phrase_id: "line_01",
    lyric_text: "I know I am not alone",
    previous_phrase: null,
    next_phrase: null,
    start_time_s: 1,
    end_time_s: 3,
    lyrics_source: "corrected",
    transcript_quality_status: "verified",
    emotion_status: "final",
    emotional_intention: "lonely but hopeful",
    important_words: ["alone"],
    detected_vocal_approach: {
      label: "breathy tone detected",
      confidence: "medium",
      confidence_score: 0.7,
      source: "vocal_technique_cnn",
      model_label: "breathy",
    },
    suggested_approach: ["Begin softly and keep the tone light."],
    why_this_fits: "The word “alone” supports a restrained delivery, while the phrase timing supports a gentle approach.",
    overall_confidence: "medium",
    confidence: {
      state: "medium",
      score: 0.7,
      weakest_component: "emotion",
      components: { emotion: 0.7, lyric_quality: 0.95 },
    },
    recommendation: null,
    evidence_ids: ["emotion:line_01"],
    warnings: [],
    short_vocalisation: false,
    repeat: {
      repeated_from_phrase_id: null,
      same_core_guidance: false,
      changed_musical_context: null,
    },
    ...overrides,
  };
}

function layered(overrides: Partial<LayeredGuidance> = {}): LayeredGuidance {
  return {
    project_id: "demo",
    phrase_id: "line_01",
    lyric: "I know I am not alone",
    previous_phrase: null,
    next_phrase: null,
    start_time: 1,
    end_time: 3,
    interpretation_available: true,
    register_available: false,
    technique_available: true,
    technique_unavailable_reason: null,
    imagined_situation: "Imagine saying this directly while waiting for reassurance.",
    simple_lyric_meaning: "The line may express connection despite uncertainty.",
    emotional_direction: "quiet uncertainty",
    interpretation_confidence: 0.83,
    interpretation_is_plausible_reading: true,
    register: {
      raw_register_label: "uncertain",
      raw_register_confidence: 0.62,
      raw_register_conflict: false,
      raw_register_review_status: "manual_review_recommended",
      estimated_setup: {
        available: true,
        label: "mixed_voice",
        user_facing_name: "Likely mixed voice",
        confidence: "low",
        confidence_score: 0.46,
        short_explanation: "This phrase appears to use a balanced, connected setup.",
        evidence_summary: {},
        estimation_method: "acoustic_and_song_relative",
        distinction_limitations: ["Register boundaries differ between singers."],
      },
    },
    optional_technique: {
      available: true,
      technique_id: "breathy_tone",
      technique_name: "Breathy tone",
      target: "I know I am not alone",
      how_to_use: "Soften the line while keeping the words clear.",
      why_it_works: "The softer colour supports the restrained emotional reading.",
      alternative: null,
      compatible_addition: null,
      unavailable_reason: null,
    },
    lyric_status: "confirmed",
    timing_status: "aligned",
    emotion_status: "final",
    status_flags: {
      lyrics_need_review: false,
      timing_uncertain: false,
      emotion_uncertain: true,
      register_uncertain: true,
      technique_unavailable: false,
      blocked_non_lyric: false,
      short_vocalisation: false,
    },
    repeat: {
      repeated_from_phrase_id: null,
      same_core_guidance: false,
      changed_musical_context: null,
    },
    experimental: true,
    accuracy_validated: false,
    ...overrides,
  };
}

function phrase(overrides: Partial<GuidancePhrase> = {}): GuidancePhrase {
  return {
    phrase_id: "line_01",
    order: 1,
    lyrics: "I know I am not alone",
    start_time_s: 1,
    end_time_s: 3,
    ui_state: "final",
    transcript: {
      source: "corrected",
      quality_status: "verified",
      quality_score: 0.95,
      review_reasons: [],
    },
    emotion: {
      status: "final",
      primary: "ambiguous",
      secondary: [],
      valence: 0.5,
      arousal: 0.3,
      intensity: 0.2,
      confidence: 0.8,
    },
    guidance: {
      available: true,
      technique: "Breathy tone",
      target: "I know I am not alone",
      feeling: "Keep the admission emotionally exposed.",
      image: "Picture speaking quietly into a large room.",
      try: "Use a light breathy tone while keeping the words clear.",
      why: "The restrained phrase supports a lighter vocal colour.",
      alternative: null,
      compatible_addition: null,
      repeated_from_phrase_id: null,
      same_core_guidance: false,
      changed_musical_context: null,
    },
    layered_guidance: layered(),
    learner_guidance: learner(),
    lyric_rendering: {
      words: [
        {
          word_id: "word_001",
          text: "I",
          start_time_s: 1,
          end_time_s: 1.2,
          alignment_status: "aligned",
          review_required: false,
        },
      ],
      guidance_marks: [],
    },
    recommendation_count: 1,
    evidence_available: true,
    ...overrides,
  };
}

test("default vocal setup wording is a bounded estimate", () => {
  const result = layered();
  assert.equal(
    result.register.estimated_setup.user_facing_name,
    "Likely mixed voice",
  );
  assert.equal(result.register.estimated_setup.confidence, "low");
  assert.doesNotMatch(
    JSON.stringify(result.register),
    /listen and review manually/i,
  );
});

function analysis(overrides: Partial<GuidanceAnalysis> = {}): GuidanceAnalysis {
  return {
    schema_version: 1,
    project_id: "demo",
    experimental: true,
    accuracy_validated: false,
    current_for_confirmed_lyrics: true,
    availability: {
      presentation: { available: true, status: "available" },
      layered_guidance: { available: true, status: "available" },
      learner_guidance: { available: true, status: "available" },
    },
    summary: {
      phrase_count: 1,
      final_count: 1,
      provisional_count: 0,
      needs_review_count: 0,
      blocked_count: 0,
      no_recommendation_count: 0,
    },
    phrases: [phrase()],
    ...overrides,
  };
}

test("guidance navigation opens only for confirmed, current, ready output", () => {
  assert.equal(guidanceViewState(workflow(), analysis(), false), "ready");
  assert.equal(guidanceViewState(workflow({ lyric_review_status: "review_required" }), null, false), "review");
  assert.equal(guidanceViewState(workflow({
    state: "lyrics_draft_saved",
    lyric_review_status: "draft_saved",
  }), null, false), "draft");
  assert.equal(guidanceViewState(workflow({ state: "post_review_processing" }), null, false), "processing");
  assert.equal(guidanceViewState(workflow(), analysis(), true), "stale");
  assert.equal(guidanceViewState(workflow({ state: "failed" }), null, false), "failed");
  assert.equal(guidanceViewState(workflow(), analysis({
    current_for_confirmed_lyrics: false,
  }), false), "stale");
  assert.equal(guidanceViewState(workflow(), analysis({
    availability: {
      presentation: { available: false, status: "not_run" },
      layered_guidance: { available: false, status: "not_run" },
      learner_guidance: { available: false, status: "not_run" },
    },
    phrases: [],
  }), false), "missing");
  assert.match(guidanceStateMessage("stale"), /confirm.*regenerate/i);
});

test("playback-driven phrase highlighting follows aligned phrase timing", () => {
  const phrases = [
    phrase({ phrase_id: "line_01", start_time_s: 1, end_time_s: 3 }),
    phrase({ phrase_id: "line_02", start_time_s: 4, end_time_s: 7 }),
  ];
  assert.equal(phraseAtPlaybackTime(phrases, 5.2, 0), 1);
  assert.equal(phraseAtPlaybackTime(phrases, 3.5, 1), 1);
});

test("emotion, recommendation, blocked, and provisional labels are user facing", () => {
  assert.equal(emotionDisplayLabel(phrase()), "Steady, natural delivery");
  assert.equal(emotionDisplayLabel(phrase({
    emotion: { ...phrase().emotion, primary: "loneliness" },
  })), "Loneliness");

  assert.equal(
    guidancePhraseNotice(phrase({
      ui_state: "no_recommendation",
      learner_guidance: learner({
        overall_confidence: "insufficient_evidence",
      }),
    })),
    "Evidence is limited, so this phrase keeps to pitch, rhythm, and lyric clarity.",
  );
  assert.equal(
    guidancePhraseNotice(phrase({
      ui_state: "blocked",
      guidance: { ...phrase().guidance, available: false },
      layered_guidance: layered({
        status_flags: {
          ...layered().status_flags,
          blocked_non_lyric: true,
        },
      }),
    })),
    "Guidance was blocked because this phrase could not be verified as song lyrics.",
  );
  assert.equal(
    guidancePhraseNotice(phrase({ ui_state: "provisional" })),
    "This result is provisional because the lyric or timing may need review.",
  );
  assert.equal(layeredPhraseStatus(phrase()), "Interpretation and technique");
  assert.equal(learnerPhraseStatus(phrase()), "Delivery guidance");
  assert.equal(
    layeredPhraseStatus(phrase({
      layered_guidance: layered({
        technique_available: false,
        technique_unavailable_reason: "No special technique suggested for this phrase.",
      }),
    })),
    "Interpretation available",
  );
});

test("alternatives and compatible additions preserve their generated instructions", () => {
  assert.equal(
    relationText({
      technique: "Straight tone",
      instruction: "Keep the pitch centred before adding colour.",
    }),
    "Straight tone: Keep the pitch centred before adding colour.",
  );
  assert.equal(
    relationText({
      technique: "Gentle balanced onset",
      instruction: "Begin without a hard vocal attack.",
    }),
    "Gentle balanced onset: Begin without a hard vocal attack.",
  );
});
