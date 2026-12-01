import assert from "node:assert/strict";
import test from "node:test";

import {
  VocalisApiError,
  confirmLyrics,
  createGuidanceAnnotation,
  deleteGuidanceAnnotation,
  deleteProject,
  getPhraseEvidence,
  getProjectAnalysis,
  getProjects,
  saveLyrics,
  startGuidance,
  uploadSong,
  updateGuidanceAnnotation,
} from "../lib/vocalis-api.ts";

function jsonResponse(payload: unknown, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

test("loads the project list from the local API", async () => {
  const calls: string[] = [];
  const fetcher = (async (input: RequestInfo | URL) => {
    calls.push(String(input));
    return jsonResponse({
      projects: [
        {
          project_id: "alan_walker_alone_demo",
          title: "Alone Demo",
          original_filename: "sample.mp3",
          created_at_utc: null,
          updated_at_utc: null,
          state: "awaiting_lyrics_review",
          lyric_review_status: "unknown",
          lyrics_review_required: true,
          experimental_guidance_available: false,
        },
      ],
    });
  }) as typeof fetch;

  const response = await getProjects(fetcher);

  assert.equal(response.projects[0].project_id, "alan_walker_alone_demo");
  assert.equal(calls[0], "http://127.0.0.1:8000/projects");
});

test("manual guidance create, update and delete use project-scoped endpoints", async () => {
  const calls: Array<{ url: string; method: string; body?: string }> = [];
  const fetcher = (async (input: RequestInfo | URL, init?: RequestInit) => {
    calls.push({ url: String(input), method: String(init?.method), body: String(init?.body ?? "") });
    if (init?.method === "DELETE") return jsonResponse({ deleted: true, annotation_id: "manual_1" });
    return jsonResponse({ annotation: { annotation_id: "manual_1" } }, init?.method === "POST" ? 201 : 200);
  }) as typeof fetch;
  const input = {
    target_type: "word" as const,
    phrase_id: "line_01",
    word_ids: ["word_01"],
    original_ai_annotation_reference: null,
    manual_technique: "Vibrato",
    manual_register: "Not specified",
    short_label: "Warm",
    manual_description: "Keep this wording exactly.",
    hidden: false,
  };
  await createGuidanceAnnotation("project a", input, fetcher);
  await updateGuidanceAnnotation("project a", "manual_1", input, fetcher);
  await deleteGuidanceAnnotation("project a", "manual_1", fetcher);
  assert.deepEqual(calls.map((call) => call.method), ["POST", "PUT", "DELETE"]);
  assert.ok(calls.every((call) => call.url.includes("/projects/project%20a/guidance-annotations")));
  assert.equal(JSON.parse(calls[0].body!).manual_description, "Keep this wording exactly.");
});

test("manual guidance failures use accurate learner-facing messages", async () => {
  const input = {
    target_type: "phrase" as const,
    phrase_id: "line_01",
    word_ids: [],
    original_ai_annotation_reference: null,
    manual_technique: null,
    manual_register: "Not specified",
    short_label: null,
    manual_description: "Description-only note",
    hidden: false,
  };
  const routeMissing = (async () => jsonResponse({ error: "Not found" }, 404)) as typeof fetch;
  await assert.rejects(
    () => createGuidanceAnnotation("demo", input, routeMissing),
    (error: unknown) => error instanceof VocalisApiError
      && error.message === "Guidance editing is temporarily unavailable.",
  );
  const projectMissing = (async () => jsonResponse({ error: "Project not found" }, 404)) as typeof fetch;
  await assert.rejects(
    () => createGuidanceAnnotation("demo", input, projectMissing),
    (error: unknown) => error instanceof VocalisApiError
      && error.message === "This analysis could not be found.",
  );
  const staleTarget = (async () => jsonResponse({ error: "The selected lyric phrase does not belong to this project." }, 400)) as typeof fetch;
  await assert.rejects(
    () => createGuidanceAnnotation("demo", input, staleTarget),
    (error: unknown) => error instanceof VocalisApiError
      && /lyric selection is no longer available/i.test(error.message),
  );
  const invalid = (async () => jsonResponse({ error: "Add a technique, register, or manual description." }, 400)) as typeof fetch;
  await assert.rejects(
    () => createGuidanceAnnotation("demo", { ...input, manual_description: "" }, invalid),
    (error: unknown) => error instanceof VocalisApiError
      && error.message === "Add a technique, register, or manual description.",
  );
});

test("every upload explicitly requests fresh analysis", async () => {
  let requestUrl = "";
  let requestMethod = "";
  const fetcher = (async (input: RequestInfo | URL, init?: RequestInit) => {
    requestUrl = String(input);
    requestMethod = String(init?.method);
    return jsonResponse({
      project_id: "new_unique_project",
      state: "core_processing",
      status_url: "/projects/new_unique_project/status",
      fresh_analysis: true,
      previous_project_outputs_reused: false,
      duplicate_audio_notice: null,
    }, 202);
  }) as typeof fetch;

  const file = new File(["audio"], "same song.mp3", { type: "audio/mpeg" });
  const result = await uploadSong(file, fetcher);

  assert.equal(result.fresh_analysis, true);
  assert.equal(result.previous_project_outputs_reused, false);
  assert.equal(requestMethod, "POST");
  assert.match(requestUrl, /fresh_analysis=true/);
  assert.match(requestUrl, /filename=same%20song\.mp3/);
});

test("history deletion targets only the explicitly selected project", async () => {
  let requestUrl = "";
  let requestMethod = "";
  const fetcher = (async (input: RequestInfo | URL, init?: RequestInit) => {
    requestUrl = String(input);
    requestMethod = String(init?.method);
    return jsonResponse({ deleted: true, project_id: "chosen_project" });
  }) as typeof fetch;

  const result = await deleteProject("chosen_project", fetcher);

  assert.equal(result.deleted, true);
  assert.equal(requestMethod, "DELETE");
  assert.equal(requestUrl, "http://127.0.0.1:8000/projects/chosen_project");
});

test("saving a draft never confirms lyrics", async () => {
  let body: Record<string, unknown> | null = null;
  const fetcher = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    body = JSON.parse(String(init?.body));
    return jsonResponse({ saved: true, confirmed: false, state: "lyrics_draft_saved" });
  }) as typeof fetch;

  const result = await saveLyrics("demo", ["Edited line"], "en", fetcher);

  assert.equal(result.confirmed, false);
  assert.deepEqual(body, {
    language: "en",
    lines: ["Edited line"],
    confirm: false,
  });
});

test("explicit confirmation is a distinct API action", async () => {
  let body: Record<string, unknown> | null = null;
  const fetcher = (async (_input: RequestInfo | URL, init?: RequestInit) => {
    body = JSON.parse(String(init?.body));
    return jsonResponse({ saved: true, confirmed: true, state: "awaiting_lyrics_review" });
  }) as typeof fetch;

  const result = await confirmLyrics("demo", ["Trusted line"], "en", fetcher);

  assert.equal(result.confirmed, true);
  assert.equal(body?.confirm, true);
});

test("guidance processing starts only through its explicit endpoint", async () => {
  let requestPath = "";
  const fetcher = (async (input: RequestInfo | URL, init?: RequestInit) => {
    requestPath = `${String(input)} ${init?.method}`;
    return jsonResponse({ project_id: "demo", state: "post_review_processing" }, 202);
  }) as typeof fetch;

  const result = await startGuidance("demo", fetcher);

  assert.equal(result.state, "post_review_processing");
  assert.equal(requestPath, "http://127.0.0.1:8000/projects/demo/guidance POST");
});

test("network and malformed-response failures become user-facing API errors", async () => {
  const unavailable = (async () => {
    throw new TypeError("connection refused");
  }) as typeof fetch;
  await assert.rejects(
    () => getProjects(unavailable),
    (error: unknown) => error instanceof VocalisApiError
      && /local analysis service is unavailable/i.test(error.message),
  );

  const malformed = (async () => jsonResponse({ projects: "not-an-array" })) as typeof fetch;
  await assert.rejects(
    () => getProjects(malformed),
    (error: unknown) => error instanceof VocalisApiError
      && /malformed project list/i.test(error.message),
  );
});

test("loads the aggregate phrase-guidance response through the shared client", async () => {
  const calls: string[] = [];
  const fetcher = (async (input: RequestInfo | URL) => {
    calls.push(String(input));
    return jsonResponse({
      schema_version: 2,
      project_id: "demo",
      experimental: true,
      accuracy_validated: false,
      current_for_confirmed_lyrics: true,
      availability: {
        presentation: { available: true, status: "available" },
        layered_guidance: { available: true, status: "available" },
        learner_guidance: { available: true, status: "available" },
        vocal_coaching: { available: true, status: "available" },
        emotional_direction: { available: true, status: "available" },
      },
      summary: {
        phrase_count: 1,
        final_count: 1,
        provisional_count: 0,
        needs_review_count: 0,
        blocked_count: 0,
        no_recommendation_count: 0,
      },
      phrases: [{
        phrase_id: "line_01",
        order: 1,
        lyrics: "Trusted phrase",
        start_time_s: 1,
        end_time_s: 2,
        ui_state: "final",
        transcript: {
          source: "corrected",
          quality_status: "verified",
          quality_score: 0.98,
          review_reasons: [],
        },
        emotion: {
          status: "final",
          primary: "hope",
          secondary: [],
          valence: 0.7,
          arousal: 0.4,
          intensity: 0.5,
          confidence: 0.8,
        },
        guidance: {
          available: true,
          technique: "Breathy tone",
          target: "Trusted phrase",
          feeling: "Keep the thought emotionally open.",
          image: "Picture the message travelling across a quiet room.",
          try: "Use a light breathy tone while keeping each word clear.",
          why: "The restrained phrase supports a lighter colour.",
          alternative: null,
          compatible_addition: null,
          repeated_from_phrase_id: null,
          same_core_guidance: false,
          changed_musical_context: null,
        },
        layered_guidance: {
          project_id: "demo",
          phrase_id: "line_01",
          lyric: "Trusted phrase",
          previous_phrase: null,
          next_phrase: null,
          start_time: 1,
          end_time: 2,
          interpretation_available: true,
          register_available: false,
          technique_available: true,
          technique_unavailable_reason: null,
          imagined_situation: "Imagine saying this directly.",
          simple_lyric_meaning: "The phrase expresses a trusted thought.",
          emotional_direction: "cautious hope",
          interpretation_confidence: 0.8,
          interpretation_is_plausible_reading: true,
          register: {
            raw_register_label: "uncertain",
            raw_register_confidence: 0.6,
            raw_register_conflict: false,
            raw_register_review_status: "manual_review_recommended",
            estimated_setup: {
              available: true,
              label: "mixed_voice",
              user_facing_name: "Likely mixed voice",
              confidence: "low",
              confidence_score: 0.45,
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
            target: "Trusted phrase",
            how_to_use: "Soften the phrase while keeping the words clear.",
            why_it_works: "The lighter colour supports cautious hope.",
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
            emotion_uncertain: false,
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
        },
        learner_guidance: {
          phrase_id: "line_01",
          lyric_text: "Trusted phrase",
          previous_phrase: null,
          next_phrase: null,
          start_time_s: 1,
          end_time_s: 2,
          lyrics_source: "corrected",
          transcript_quality_status: "verified",
          emotion_status: "final",
          emotional_intention: "hopeful and open",
          important_words: ["Trusted"],
          detected_vocal_approach: {
            label: "no reliable technique detected",
            confidence: "insufficient_evidence",
            confidence_score: null,
            source: "vocal_technique_cnn",
            model_label: null,
          },
          suggested_approach: ["Keep the line connected and clear."],
          why_this_fits: "The lyric and phrase timing support a connected delivery.",
          overall_confidence: "medium",
          confidence: {
            state: "medium",
            score: 0.7,
            weakest_component: "emotion",
            components: { emotion: 0.8, lyric_quality: 0.98 },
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
        },
        vocal_coaching: {
          phrase_id: "line_01",
          lyric_text: "Trusted phrase",
          detected_reference: {
            summary: "No clear vocal technique detected",
            techniques: [],
          },
          suggested_learner_approach: {
            technique_id: "natural_delivery",
            name: "Natural, connected delivery",
            secondary_detail: null,
            is_foundational: true,
            differs_from_reference: false,
          },
          where_to_apply: "Across this short phrase",
          how_to_do: ["Keep the pitch centred and the words clear."],
          what_to_avoid: "Avoid rushing the rhythm.",
          quick_practice: "Speak the phrase in rhythm, then sing it slowly.",
          safety_note: null,
          short_vocalisation: false,
          melisma_present: false,
        },
        emotional_direction: {
          phrase_id: "line_01",
          lyric_text: "Trusted phrase",
          emotional_intention: "gentle hope",
          important_words: ["Trusted"],
          why_this_fits: "The word Trusted carries hope, while the connected line remains natural.",
          emotional_delivery_intensity: "moderate",
          delivery_character: {
            intensity: "moderate",
            movement: "steady",
            warmth: "medium",
            urgency: "controlled",
          },
          short_vocalisation: false,
          direction_status: "specific",
        },
        lyric_rendering: {
          words: [
            {
              word_id: "word_001",
              text: "Trusted",
              start_time_s: 1,
              end_time_s: 1.5,
              alignment_status: "aligned",
              review_required: false,
            },
          ],
          guidance_marks: [
            {
              mark_id: "line_01_recommended_01",
              kind: "recommended",
              technique_name: "Breathy tone",
              scope: "word",
              word_ids: ["word_001"],
              tooltip: {
                approach: "Breathy tone",
                what_to_do: "Keep the onset light.",
                where_to_apply: "On Trusted",
                why_it_fits: "It supports the existing phrase guidance.",
              },
            },
          ],
        },
        recommendation_count: 1,
        evidence_available: true,
      }],
    });
  }) as typeof fetch;

  const analysis = await getProjectAnalysis("demo", fetcher);

  assert.equal(analysis.phrases[0].guidance.technique, "Breathy tone");
  assert.equal(
    analysis.phrases[0].layered_guidance?.simple_lyric_meaning,
    "The phrase expresses a trusted thought.",
  );
  assert.equal(
    analysis.phrases[0].learner_guidance?.emotional_intention,
    "hopeful and open",
  );
  assert.equal(
    analysis.phrases[0].vocal_coaching?.suggested_learner_approach.name,
    "Natural, connected delivery",
  );
  assert.equal(
    analysis.phrases[0].emotional_direction?.emotional_intention,
    "gentle hope",
  );
  assert.equal(
    analysis.phrases[0].lyric_rendering.words[0].start_time_s,
    1,
  );
  assert.equal(
    analysis.phrases[0].lyric_rendering.guidance_marks[0].scope,
    "word",
  );
  assert.equal(calls[0], "http://127.0.0.1:8000/projects/demo/analysis");
});

test("rejects malformed schema-v2 lyric rendering data", async () => {
  const fetcher = (async () => jsonResponse({
    schema_version: 2,
    project_id: "demo",
    summary: {},
    availability: {},
    phrases: [{
      phrase_id: "line_01",
      lyrics: "Broken lyric rendering",
      emotion: {},
      guidance: {},
      lyric_rendering: { words: "not-an-array", guidance_marks: [] },
    }],
  })) as typeof fetch;

  await assert.rejects(
    () => getProjectAnalysis("demo", fetcher),
    (error: unknown) => error instanceof VocalisApiError
      && /lyric rendering/i.test(error.message),
  );
});

test("rejects malformed aggregate guidance responses", async () => {
  const fetcher = (async () => jsonResponse({
    project_id: "demo",
    summary: {},
    availability: {},
    phrases: [{ phrase_id: "line_01", lyrics: "Broken" }],
  })) as typeof fetch;

  await assert.rejects(
    () => getProjectAnalysis("demo", fetcher),
    (error: unknown) => error instanceof VocalisApiError
      && /guidance phrase emotion/i.test(error.message),
  );
});

test("phrase evidence remains a separate request and reports API failures", async () => {
  const calls: string[] = [];
  const success = (async (input: RequestInfo | URL) => {
    calls.push(String(input));
    return jsonResponse({
      schema_version: 1,
      project_id: "demo",
      phrase_id: "line_01",
      experimental: true,
      accuracy_validated: false,
      emotion: { confidence: 0.82 },
    });
  }) as typeof fetch;

  assert.equal(calls.length, 0);
  const evidence = await getPhraseEvidence("demo", "line_01", success);
  assert.equal(evidence.phrase_id, "line_01");
  assert.equal(calls.length, 1);
  assert.match(calls[0], /analysis\/phrases\/line_01\/evidence$/);

  const failure = (async () => jsonResponse(
    { error: "Evidence is temporarily unavailable." },
    503,
  )) as typeof fetch;
  await assert.rejects(
    () => getPhraseEvidence("demo", "line_01", failure),
    (error: unknown) => error instanceof VocalisApiError
      && error.status === 503
      && /temporarily unavailable/i.test(error.message),
  );
});
