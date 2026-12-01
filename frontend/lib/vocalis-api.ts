export const LOCAL_API = "http://127.0.0.1:8000";

export type WorkflowStage = {
  id: string;
  group: "core" | "post_review";
  status: "pending" | "running" | "completed" | "failed" | "stale";
  started_at_utc?: string | null;
  completed_at_utc?: string | null;
  error: string | null;
  output_available: boolean;
};

export type WorkflowStatus = {
  project_id: string;
  created_at_utc?: string | null;
  state:
    | "created"
    | "core_processing"
    | "awaiting_lyrics_review"
    | "lyrics_draft_saved"
    | "post_review_processing"
    | "guidance_ready"
    | "failed";
  active_stage: string | null;
  completed_stages: string[];
  failed_stage: string | null;
  failure_category?: string | null;
  error: string | null;
  lyric_review_status: "review_required" | "unknown" | "draft_saved" | "confirmed";
  lyric_confirmation_timestamp: string | null;
  experimental_analysis_status: string;
  can_review_lyrics: boolean;
  can_explore_guidance: boolean;
  progress: number;
  stages: WorkflowStage[];
  updated_at_utc: string | null;
  live_job?: {
    message?: string;
    status?: string;
  } | null;
};

export type ProjectListItem = {
  project_id: string;
  title: string;
  original_filename: string;
  created_at_utc: string | null;
  updated_at_utc: string | null;
  state: WorkflowStatus["state"];
  lyric_review_status: WorkflowStatus["lyric_review_status"];
  lyrics_review_required: boolean;
  experimental_guidance_available: boolean;
  fresh_analysis?: boolean | null;
};

export type UploadResult = {
  project_id: string;
  state: string;
  status_url: string;
  fresh_analysis: true;
  previous_project_outputs_reused: false;
  duplicate_audio_notice: {
    matching_previous_project_ids: string[];
    results_reused: false;
  } | null;
};

export type PhraseRow = {
  id: string;
  lyric: string;
  start: number;
  end: number;
  technique: string;
};

export type AudioAssetStatus =
  | "preparing"
  | "available"
  | "temporarily_unavailable"
  | "failed";

export type AudioAsset = {
  status: AudioAssetStatus;
  url: string;
  version: string | null;
};

export type ProjectData = {
  project_id: string;
  title: string;
  original_filename: string;
  duration: number;
  tempo: number;
  key: string;
  word_count: number;
  note_count: number;
  phrase_count: number;
  lyrics: string[];
  phrases: PhraseRow[];
  score?: {
    status: "pending" | "running" | "completed" | "failed" | "stale";
    current: boolean;
    version: string | null;
    download_status: "available" | "lyrics_review_required" | "preparing" | "failed";
    download_message: string;
    download_filename: string;
  };
  assets: {
    original: string;
    vocals: string;
    accompaniment: string;
    musicxml: string;
    musicxml_download: string;
    midi: string;
    midi_download: string;
  };
  audio_assets: {
    original: AudioAsset;
    vocals: AudioAsset;
    accompaniment: AudioAsset;
  };
  workflow?: WorkflowStatus;
};

export type LyricLine = {
  line_id: string;
  line_index: number;
  text: string;
  start_time_s: number | null;
  end_time_s: number | null;
  transcript_confidence: number | null;
  no_speech_probability: number | null;
  filter_state?: "accepted" | "needs_review";
  review_notice?: string | null;
};

export type LyricsPayload = {
  project_id: string;
  language: string;
  machine_transcript: string;
  current_editable_draft: string;
  confirmed_lyrics: string | null;
  confirmed: boolean;
  review_status: WorkflowStatus["lyric_review_status"];
  review_warnings: string[];
  transcript_confidence: {
    source_agreement: number | null;
    review_required: boolean | null;
    low_confidence_word_count: number | null;
    model: string | null;
    primary_source: string | null;
  };
  lines: LyricLine[];
  machine_lines: LyricLine[];
  alignment: {
    available: boolean;
    coverage: number | null;
    unaligned_word_count: number | null;
    review_word_count: number | null;
  };
};

export type GuidanceRelation = {
  technique?: string | null;
  instruction?: string | null;
};

export type LayeredGuidance = {
  project_id: string;
  phrase_id: string;
  lyric: string;
  previous_phrase: string | null;
  next_phrase: string | null;
  start_time: number | null;
  end_time: number | null;
  interpretation_available: boolean;
  register_available: boolean;
  technique_available: boolean;
  technique_unavailable_reason: string | null;
  imagined_situation: string | null;
  simple_lyric_meaning: string | null;
  emotional_direction: string | null;
  interpretation_confidence: number | null;
  interpretation_is_plausible_reading: boolean;
  register: {
    raw_register_label: string;
    raw_register_confidence: number | null;
    raw_register_conflict: boolean;
    raw_register_review_status: string;
    estimated_setup: {
      available: boolean;
      label:
        | "chest_voice"
        | "mixed_voice"
        | "head_voice"
        | "falsetto"
        | "head_or_falsetto_dominant"
        | null;
      user_facing_name: string;
      confidence: "high" | "medium" | "low" | null;
      confidence_score: number | null;
      short_explanation: string;
      evidence_summary: Record<string, unknown>;
      estimation_method: string;
      distinction_limitations: string[];
    };
  };
  optional_technique: {
    available: boolean;
    technique_id: string | null;
    technique_name: string | null;
    target: string | null;
    how_to_use: string | null;
    why_it_works: string | null;
    alternative: GuidanceRelation | string | null;
    compatible_addition: GuidanceRelation | string | null;
    unavailable_reason: string | null;
  };
  lyric_status: string;
  timing_status: string;
  emotion_status: string | null;
  status_flags: {
    lyrics_need_review: boolean;
    timing_uncertain: boolean;
    emotion_uncertain: boolean;
    register_uncertain: boolean;
    technique_unavailable: boolean;
    blocked_non_lyric: boolean;
    short_vocalisation: boolean;
  };
  repeat: {
    repeated_from_phrase_id: string | null;
    same_core_guidance: boolean;
    changed_musical_context: boolean | null;
  };
  experimental: boolean;
  accuracy_validated: boolean;
};

export type LearnerConfidenceState =
  | "high"
  | "medium"
  | "low"
  | "insufficient_evidence";

export type LearnerGuidance = {
  phrase_id: string;
  lyric_text: string;
  previous_phrase: string | null;
  next_phrase: string | null;
  start_time_s: number | null;
  end_time_s: number | null;
  lyrics_source: string | null;
  transcript_quality_status: string | null;
  emotion_status: string | null;
  emotional_intention: string;
  important_words: string[];
  detected_vocal_approach: {
    label: string;
    confidence: LearnerConfidenceState;
    confidence_score: number | null;
    source: string;
    model_label: string | null;
  };
  suggested_approach: string[];
  why_this_fits: string;
  overall_confidence: LearnerConfidenceState;
  confidence: {
    state: LearnerConfidenceState;
    score: number;
    weakest_component: string;
    components: Record<string, number>;
  };
  recommendation: {
    technique_id: string;
    technique_name: string;
    target: string | null;
    target_type: string | null;
    suitability_score: number | null;
    musical_feasibility_score: number | null;
    source: "stage5b1";
  } | null;
  evidence_ids: string[];
  warnings: string[];
  short_vocalisation: boolean;
  repeat: {
    repeated_from_phrase_id: string | null;
    same_core_guidance: boolean;
    changed_musical_context: boolean | null;
  };
};

export type VocalCoaching = {
  phrase_id: string;
  lyric_text: string;
  detected_reference: { summary: string; techniques: string[] };
  suggested_learner_approach: {
    technique_id: string;
    name: string;
    secondary_detail: string | null;
    is_foundational: boolean;
    differs_from_reference: boolean;
  };
  where_to_apply: string;
  how_to_do: string[];
  what_to_avoid: string | null;
  quick_practice: string;
  safety_note: string | null;
  short_vocalisation: boolean;
  melisma_present: boolean;
};

export type EmotionalDirection = {
  phrase_id: string;
  lyric_text: string;
  emotional_intention: string;
  important_words: string[];
  why_this_fits: string;
  emotional_delivery_intensity: "low" | "moderate" | "high";
  delivery_character: {
    intensity: string;
    movement: string;
    warmth: string;
    urgency: string;
  };
  short_vocalisation: boolean;
  direction_status: string;
};

export type LyricGuidanceMarkData = {
  mark_id: string;
  kind: "recommended" | "detected" | "manual";
  technique_name: string;
  scope: "word" | "span" | "phrase";
  word_ids: string[];
  tooltip: {
    approach: string;
    definition?: string;
    what_to_do: string;
    where_to_apply: string;
    why_it_fits: string;
  };
  origin?: "ai" | "manual";
  edited?: boolean;
  manual_annotation_id?: string | null;
  manual_register?: string | null;
  original_ai_annotation_reference?: string | null;
};

export type GuidancePhrase = {
  phrase_id: string;
  order: number;
  lyrics: string;
  start_time_s: number | null;
  end_time_s: number | null;
  ui_state:
    | "final"
    | "provisional"
    | "needs_review"
    | "blocked"
    | "no_recommendation";
  transcript: {
    source: string | null;
    quality_status: string | null;
    quality_score: number | null;
    review_reasons: string[];
  };
  emotion: {
    status: string | null;
    primary: string | null;
    secondary: string[];
    valence: number | null;
    arousal: number | null;
    intensity: number | null;
    confidence: number | null;
  };
  guidance: {
    available: boolean;
    technique: string | null;
    target: string | null;
    feeling: string | null;
    image: string | null;
    try: string | null;
    why: string | null;
    alternative: GuidanceRelation | string | null;
    compatible_addition: GuidanceRelation | string | null;
    repeated_from_phrase_id: string | null;
    same_core_guidance: boolean;
    changed_musical_context: boolean | null;
  };
  layered_guidance: LayeredGuidance | null;
  learner_guidance: LearnerGuidance | null;
  vocal_coaching?: VocalCoaching | null;
  emotional_direction?: EmotionalDirection | null;
  lyric_rendering: {
    words: Array<{
      word_id: string;
      text: string;
      start_time_s: number | null;
      end_time_s: number | null;
      alignment_status: string | null;
      review_required: boolean;
    }>;
    guidance_marks: LyricGuidanceMarkData[];
    original_guidance_marks?: LyricGuidanceMarkData[];
  };
  recommendation_count: number;
  evidence_available: boolean;
};

export type GuidanceAnalysis = {
  schema_version: number;
  project_id: string;
  experimental: boolean;
  accuracy_validated: boolean;
  current_for_confirmed_lyrics: boolean;
  availability: Record<string, {
    available: boolean;
    status: "available" | "stale" | "not_run";
  }>;
  summary: {
    phrase_count: number;
    final_count: number;
    provisional_count: number;
    needs_review_count: number;
    blocked_count: number;
    no_recommendation_count: number;
    interpretation_available_count?: number;
    optional_technique_count?: number;
    learner_guidance_count?: number;
    detected_approach_count?: number;
    vocal_coaching_count?: number;
    emotional_direction_count?: number;
    lyric_guidance_mark_count?: number;
    dynamic_guidance_mark_count?: number;
  };
  phrases: GuidancePhrase[];
  manual_guidance?: {
    annotations: ManualGuidanceAnnotation[];
    applied_annotation_ids?: string[];
    needs_remapping: string[];
    editable_targets: Array<{
      phrase_id: string;
      text: string;
      start_time_s: number | null;
      end_time_s: number | null;
      words: Array<{
        word_id: string;
        text: string;
        start_time_s: number | null;
        end_time_s: number | null;
      }>;
    }>;
  };
};

export type ManualGuidanceAnnotation = {
  annotation_id: string;
  project_id: string;
  target_type: "word" | "span" | "phrase";
  phrase_id: string;
  word_ids: string[];
  start_time_s: number | null;
  end_time_s: number | null;
  original_ai_annotation_reference: string | null;
  manual_technique: string | null;
  manual_register: string;
  short_label: string | null;
  manual_description: string;
  hidden: boolean;
  source: "manual" | "ai_override";
  target_text: string;
  needs_remapping: boolean;
};

export type ManualGuidanceInput = Omit<
  ManualGuidanceAnnotation,
  "annotation_id" | "project_id" | "start_time_s" | "end_time_s" | "source" | "target_text" | "needs_remapping"
>;

export type PhraseEvidence = {
  schema_version: number;
  project_id: string;
  phrase_id: string;
  experimental: boolean;
  accuracy_validated: boolean;
  alignment?: Record<string, unknown> | null;
  lyric_quality?: Record<string, unknown> | null;
  emotion?: Record<string, unknown> | null;
  recommendation?: Record<string, unknown> | null;
  coaching_presentation?: Record<string, unknown> | null;
  layered_guidance?: Record<string, unknown> | null;
  learner_guidance?: Record<string, unknown> | null;
  vocal_coaching?: Record<string, unknown> | null;
  emotional_direction?: Record<string, unknown> | null;
  vocal_dynamics?: Record<string, unknown> | null;
  detected_performance_technique?: Record<string, unknown> | null;
  experimental_register?: Record<string, unknown> | null;
};

export class VocalisApiError extends Error {
  status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = "VocalisApiError";
    this.status = status;
  }
}

async function requestJson<T>(
  path: string,
  init?: RequestInit,
  fetcher: typeof fetch = fetch,
): Promise<T> {
  let response: Response;
  try {
    response = await fetcher(`${LOCAL_API}${path}`, init);
  } catch {
    throw new VocalisApiError(
      "The local analysis service is unavailable. Start Vocalis locally and try again.",
    );
  }

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new VocalisApiError("The local service returned an unreadable response.", response.status);
  }
  if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
    throw new VocalisApiError("The local service returned a malformed response.", response.status);
  }
  if (!response.ok) {
    const message = "error" in payload && typeof payload.error === "string"
      ? payload.error
      : `Request failed with status ${response.status}.`;
    throw new VocalisApiError(message, response.status);
  }
  return payload as T;
}

function requireRecord(value: unknown, description: string): asserts value is Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new VocalisApiError(`The local service returned malformed ${description}.`);
  }
}

function requireString(value: unknown, description: string): asserts value is string {
  if (typeof value !== "string" || !value) {
    throw new VocalisApiError(`The local service returned malformed ${description}.`);
  }
}

export async function getProjects(fetcher?: typeof fetch) {
  const payload = await requestJson<{ projects: ProjectListItem[] }>("/projects", undefined, fetcher);
  if (!Array.isArray(payload.projects)) {
    throw new VocalisApiError("The local service returned a malformed project list.");
  }
  return payload;
}

export async function getProject(projectId: string, fetcher?: typeof fetch) {
  const payload = await requestJson<ProjectData>(
    `/projects/${encodeURIComponent(projectId)}`,
    undefined,
    fetcher,
  );
  requireRecord(payload, "project data");
  requireString(payload.project_id, "project data");
  requireRecord(payload.assets, "project assets");
  requireRecord(payload.audio_assets, "project audio assets");
  requireRecord(payload.audio_assets.original, "original audio asset");
  requireRecord(payload.audio_assets.vocals, "vocal audio asset");
  requireRecord(payload.audio_assets.accompaniment, "accompaniment audio asset");
  return payload as ProjectData;
}

export async function getWorkflowStatus(projectId: string, fetcher?: typeof fetch) {
  const payload = await requestJson<WorkflowStatus>(
    `/projects/${encodeURIComponent(projectId)}/status`,
    undefined,
    fetcher,
  );
  requireRecord(payload, "workflow status");
  requireString(payload.project_id, "workflow status");
  requireString(payload.state, "workflow status");
  if (!Array.isArray(payload.stages)) {
    throw new VocalisApiError("The local service returned malformed workflow stages.");
  }
  return payload as WorkflowStatus;
}

export async function getLyrics(projectId: string, fetcher?: typeof fetch) {
  const payload = await requestJson<LyricsPayload>(
    `/projects/${encodeURIComponent(projectId)}/lyrics`,
    undefined,
    fetcher,
  );
  requireRecord(payload, "lyrics data");
  requireString(payload.project_id, "lyrics data");
  if (!Array.isArray(payload.lines) || !Array.isArray(payload.machine_lines)) {
    throw new VocalisApiError("The local service returned malformed lyric lines.");
  }
  return payload as LyricsPayload;
}

export async function getProjectAnalysis(projectId: string, fetcher?: typeof fetch) {
  const payload = await requestJson<GuidanceAnalysis>(
    `/projects/${encodeURIComponent(projectId)}/analysis`,
    undefined,
    fetcher,
  );
  requireRecord(payload, "guidance analysis");
  requireString(payload.project_id, "guidance analysis");
  requireRecord(payload.summary, "guidance summary");
  requireRecord(payload.availability, "guidance availability");
  if (!Array.isArray(payload.phrases)) {
    throw new VocalisApiError("The local service returned malformed guidance phrases.");
  }
  const learnerAvailability = payload.availability.learner_guidance;
  const learnerRequired = Boolean(
    learnerAvailability
    && typeof learnerAvailability === "object"
    && "available" in learnerAvailability
    && learnerAvailability.available,
  );
  const coachingAvailability = payload.availability.vocal_coaching;
  const coachingRequired = Boolean(
    coachingAvailability
    && typeof coachingAvailability === "object"
    && "available" in coachingAvailability
    && coachingAvailability.available,
  );
  const directionAvailability = payload.availability.emotional_direction;
  const directionRequired = Boolean(
    directionAvailability
    && typeof directionAvailability === "object"
    && "available" in directionAvailability
    && directionAvailability.available,
  );
  for (const phrase of payload.phrases) {
    requireRecord(phrase, "guidance phrase");
    requireString(phrase.phrase_id, "guidance phrase");
    requireString(phrase.lyrics, "guidance phrase");
    requireRecord(phrase.emotion, "guidance phrase emotion");
    requireRecord(phrase.guidance, "guidance phrase coaching");
    if (payload.schema_version >= 2) {
      requireRecord(phrase.lyric_rendering, "lyric rendering data");
      if (
        !Array.isArray(phrase.lyric_rendering.words)
        || !Array.isArray(phrase.lyric_rendering.guidance_marks)
      ) {
        throw new VocalisApiError(
          "The local service returned malformed lyric rendering data.",
        );
      }
      for (const word of phrase.lyric_rendering.words) {
        requireRecord(word, "aligned lyric word");
        requireString(word.word_id, "aligned lyric word ID");
        requireString(word.text, "aligned lyric word text");
      }
      for (const mark of phrase.lyric_rendering.guidance_marks) {
        requireRecord(mark, "lyric guidance mark");
        requireString(mark.mark_id, "lyric guidance mark ID");
        requireString(mark.technique_name, "lyric guidance technique");
        requireRecord(mark.tooltip, "lyric guidance tooltip");
        if (!Array.isArray(mark.word_ids)) {
          throw new VocalisApiError(
            "The local service returned malformed lyric guidance targets.",
          );
        }
      }
    }
    if (learnerRequired) {
      requireRecord(phrase.learner_guidance, "learner guidance");
      requireString(
        phrase.learner_guidance.emotional_intention,
        "learner emotional intention",
      );
      if (!Array.isArray(phrase.learner_guidance.suggested_approach)) {
        throw new VocalisApiError(
          "The local service returned malformed learner instructions.",
        );
      }
    }
    if (coachingRequired) {
      requireRecord(phrase.vocal_coaching, "vocal coaching");
      requireRecord(
        phrase.vocal_coaching.detected_reference,
        "detected reference vocal",
      );
      requireRecord(
        phrase.vocal_coaching.suggested_learner_approach,
        "suggested learner approach",
      );
      requireString(
        phrase.vocal_coaching.where_to_apply,
        "vocal coaching location",
      );
      if (!Array.isArray(phrase.vocal_coaching.how_to_do)) {
        throw new VocalisApiError(
          "The local service returned malformed vocal coaching instructions.",
        );
      }
    }
    if (directionRequired) {
      requireRecord(phrase.emotional_direction, "emotional direction");
      requireString(
        phrase.emotional_direction.emotional_intention,
        "emotional intention",
      );
      requireString(
        phrase.emotional_direction.why_this_fits,
        "emotional explanation",
      );
      if (!Array.isArray(phrase.emotional_direction.important_words)) {
        throw new VocalisApiError(
          "The local service returned malformed important lyric words.",
        );
      }
    }
  }
  return payload as GuidanceAnalysis;
}

async function guidanceEditingRequest<T = { annotation: ManualGuidanceAnnotation }>(
  path: string,
  init: RequestInit,
  fetcher?: typeof fetch,
) {
  try {
    return await requestJson<T>(path, init, fetcher);
  } catch (error) {
    if (!(error instanceof VocalisApiError)) throw error;
    const message = error.message.toLowerCase();
    if (error.status === 404 && message.includes("project")) {
      throw new VocalisApiError("This analysis could not be found.", 404);
    }
    if (error.status === 404 && message.includes("annotation")) {
      throw new VocalisApiError(
        "This guidance note is no longer available. Refresh and select it again.",
        404,
      );
    }
    if (error.status === 404) {
      throw new VocalisApiError("Guidance editing is temporarily unavailable.", 404);
    }
    if (
      error.status === 400
      && (message.includes("lyric phrase")
        || message.includes("selected word")
        || message.includes("connected aligned words"))
    ) {
      throw new VocalisApiError(
        "This lyric selection is no longer available. Refresh and select it again.",
        400,
      );
    }
    throw error;
  }
}

export async function createGuidanceAnnotation(
  projectId: string,
  input: ManualGuidanceInput,
  fetcher?: typeof fetch,
) {
  return guidanceEditingRequest(
    `/projects/${encodeURIComponent(projectId)}/guidance-annotations`,
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(input) },
    fetcher,
  );
}

export async function updateGuidanceAnnotation(
  projectId: string,
  annotationId: string,
  input: ManualGuidanceInput,
  fetcher?: typeof fetch,
) {
  return guidanceEditingRequest(
    `/projects/${encodeURIComponent(projectId)}/guidance-annotations/${encodeURIComponent(annotationId)}`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(input),
    },
    fetcher,
  );
}

export async function deleteGuidanceAnnotation(
  projectId: string,
  annotationId: string,
  fetcher?: typeof fetch,
) {
  return guidanceEditingRequest<{ deleted: boolean; annotation_id: string }>(
    `/projects/${encodeURIComponent(projectId)}/guidance-annotations/${encodeURIComponent(annotationId)}`,
    { method: "DELETE" },
    fetcher,
  );
}

export async function getPhraseEvidence(
  projectId: string,
  phraseId: string,
  fetcher?: typeof fetch,
) {
  const payload = await requestJson<PhraseEvidence>(
    `/projects/${encodeURIComponent(projectId)}/analysis/phrases/${encodeURIComponent(phraseId)}/evidence`,
    undefined,
    fetcher,
  );
  requireRecord(payload, "phrase evidence");
  requireString(payload.project_id, "phrase evidence");
  requireString(payload.phrase_id, "phrase evidence");
  return payload as PhraseEvidence;
}

export function saveLyrics(
  projectId: string,
  lines: string[],
  language = "en",
  fetcher?: typeof fetch,
) {
  return requestJson<{ saved: true; confirmed: false; state: string }>(
    `/projects/${encodeURIComponent(projectId)}/lyrics`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language, lines, confirm: false }),
    },
    fetcher,
  );
}

export function confirmLyrics(
  projectId: string,
  lines: string[],
  language = "en",
  fetcher?: typeof fetch,
) {
  return requestJson<{ saved: true; confirmed: true; state: string }>(
    `/projects/${encodeURIComponent(projectId)}/lyrics`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language, lines, confirm: true }),
    },
    fetcher,
  );
}

export function startGuidance(projectId: string, fetcher?: typeof fetch) {
  return requestJson<{ project_id: string; state: string }>(
    `/projects/${encodeURIComponent(projectId)}/guidance`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ force: false }),
    },
    fetcher,
  );
}

export function uploadSong(file: File, fetcher?: typeof fetch) {
  const title = file.name.replace(/\.[^.]+$/, "");
  return requestJson<UploadResult>(
    `/analyze?filename=${encodeURIComponent(file.name)}&title=${encodeURIComponent(title)}&fresh_analysis=true`,
    {
      method: "POST",
      headers: { "Content-Type": file.type || "application/octet-stream" },
      body: file,
    },
    fetcher,
  );
}

export function deleteProject(projectId: string, fetcher?: typeof fetch) {
  return requestJson<{ deleted: true; project_id: string }>(
    `/projects/${encodeURIComponent(projectId)}`,
    { method: "DELETE" },
    fetcher,
  );
}
