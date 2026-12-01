"use client";

import {
  ChangeEvent,
  DragEvent,
  KeyboardEvent as ReactKeyboardEvent,
  SyntheticEvent,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { LyricsConfirmationDialog } from "@/components/LyricsConfirmationDialog";
import { GuidanceExplorer } from "@/components/GuidanceExplorer";
import { LyricsReview } from "@/components/LyricsReview";
import { PreviousAnalyses } from "@/components/PreviousAnalyses";
import {
  CompactProcessingIndicator,
  ProcessingProgressModal,
} from "@/components/ProcessingProgressModal";
import { WorkflowStatus } from "@/components/WorkflowStatus";
import {
  confirmLyrics,
  deleteProject,
  getLyrics,
  getProject,
  getProjectAnalysis,
  getProjects,
  getWorkflowStatus,
  saveLyrics,
  startGuidance,
  uploadSong,
  type LyricsPayload,
  type GuidanceAnalysis,
  type ProjectData,
  type ProjectListItem,
  type WorkflowStatus as WorkflowStatusData,
} from "@/lib/vocalis-api";
import {
  canGenerateGuidance,
  editorInitialValue,
  hasUnsavedChanges,
  lyricLines,
  phraseIndexAtTime,
  displayedWorkflowStageStatus,
  overallWorkflowProgress,
  workflowStateLabel,
} from "@/lib/workflow-ui";
import { phraseAtPlaybackTime } from "@/lib/guidance-ui";
import {
  processingProgress,
  progressSessionKey,
} from "@/lib/processing-progress";
import {
  allPlayableAudioFailed,
  audioIsPreparing,
  audioPlaybackMode,
  audioSourcesKey,
} from "@/lib/audio-assets";
import {
  analysisPath,
  projectIdFromPathname,
  scrollStorageKey,
  selectedPhraseStorageKey,
} from "@/lib/project-routing";
import {
  TRANSCRIPTION_TABS,
  normalizeTranscriptionTab,
  transcriptionTabStorageKey,
  type TranscriptionTab,
} from "@/lib/transcription-tabs";

type AppView = "new_analysis" | "history" | "workspace";

const workflowSteps = [
  { id: "ingestion", label: "Audio ingest" },
  { id: "vocal_separation", label: "Vocal isolation" },
  { id: "note_transcription", label: "Pitch & rhythm" },
  { id: "automatic_lyrics", label: "Machine lyrics" },
  { id: "lyrics_review", label: "Lyric review" },
  { id: "technique_analysis", label: "Technique map" },
  { id: "score_generation", label: "Score" },
  { id: "emotion_inference", label: "Emotion" },
  { id: "learner_guidance_v1", label: "Guidance" },
];

const waveform = [
  14, 22, 18, 34, 40, 27, 52, 69, 41, 25, 36, 58, 72, 49, 32, 44, 76, 91,
  65, 39, 48, 81, 56, 34, 21, 47, 73, 88, 62, 43, 37, 51, 79, 94, 71, 45,
  27, 39, 68, 84, 57, 30, 44, 78, 89, 61, 36, 22, 42, 67, 82, 54, 32, 46,
  75, 93, 64, 38, 24, 49, 70, 86, 58, 35, 43, 66, 77, 52, 29, 18, 25, 14,
];

const EMPTY_PROJECT: ProjectData = {
  project_id: "",
  title: "",
  original_filename: "",
  duration: 0,
  tempo: 0,
  key: "Unknown",
  word_count: 0,
  note_count: 0,
  phrase_count: 0,
  lyrics: [],
  phrases: [],
  assets: {
    original: "",
    vocals: "",
    accompaniment: "",
    musicxml: "",
    musicxml_download: "",
    midi: "",
    midi_download: "",
  },
  audio_assets: {
    original: { status: "preparing", url: "", version: null },
    vocals: { status: "preparing", url: "", version: null },
    accompaniment: { status: "preparing", url: "", version: null },
  },
};

function formatTime(value: number) {
  if (!Number.isFinite(value)) return "00:00";
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes.toString().padStart(2, "0")}:${seconds.toString().padStart(2, "0")}`;
}

function friendlyError(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}

function MusicXmlScore({ url }: { url: string }) {
  const container = useRef<HTMLDivElement>(null);
  const [status, setStatus] = useState<"loading" | "ready" | "error">("loading");

  useEffect(() => {
    let cancelled = false;

    async function renderScore() {
      if (!container.current) return;
      if (!url) {
        setStatus("error");
        return;
      }
      try {
        const [{ OpenSheetMusicDisplay }, response] = await Promise.all([
          import("opensheetmusicdisplay"),
          fetch(url),
        ]);
        if (!response.ok) throw new Error(`MusicXML request failed: ${response.status}`);
        const musicXml = await response.text();
        if (cancelled || !container.current) return;
        container.current.replaceChildren();
        const renderer = new OpenSheetMusicDisplay(container.current, {
          autoResize: true,
          backend: "svg",
          drawTitle: false,
          drawSubtitle: false,
          drawComposer: false,
          drawPartNames: false,
          drawingParameters: "compacttight",
        });
        await renderer.load(musicXml);
        if (cancelled) return;
        renderer.render();
        setStatus("ready");
      } catch (error) {
        console.error("Unable to render MusicXML", error);
        if (!cancelled) setStatus("error");
      }
    }

    void renderScore();
    return () => {
      cancelled = true;
    };
  }, [url]);

  return (
    <div className="musicxml-shell">
      {status === "loading" && <div className="score-status">Rendering the generated MusicXML score…</div>}
      {status === "error" && (
        <div className="score-status error">
          A generated score is not available yet. Existing projects can still use their MusicXML export.
        </div>
      )}
      <div
        ref={container}
        className={status === "ready" ? "musicxml-score ready" : "musicxml-score"}
        aria-label="Generated lead vocal music score"
      />
    </div>
  );
}

function MiniMark({ compact = false }: { compact?: boolean }) {
  return (
    <span className={compact ? "mini-mark compact" : "mini-mark"} aria-hidden="true">
      <i /><i /><i /><i />
    </span>
  );
}

export default function Home() {
  const fileInput = useRef<HTMLInputElement>(null);
  const workflowSection = useRef<HTMLElement>(null);
  const guidanceSection = useRef<HTMLDivElement>(null);
  const guidanceRequestId = useRef(0);
  const originalAudio = useRef<HTMLAudioElement>(null);
  const vocalAudio = useRef<HTMLAudioElement>(null);
  const accompanimentAudio = useRef<HTMLAudioElement>(null);

  const [activeTab, setActiveTab] = useState<TranscriptionTab>("Score");
  const [activePlaybackPhrase, setActivePlaybackPhrase] = useState(0);
  const [selectedReviewPhrase, setSelectedReviewPhrase] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [view, setView] = useState<AppView>("new_analysis");
  const [showConfirmation, setShowConfirmation] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [vocalLevel, setVocalLevel] = useState(82);
  const [accompanimentLevel, setAccompanimentLevel] = useState(28);

  const [project, setProject] = useState<ProjectData>(EMPTY_PROJECT);
  const [projects, setProjects] = useState<ProjectListItem[]>([]);
  const [workflow, setWorkflow] = useState<WorkflowStatusData | null>(null);
  const [lyrics, setLyrics] = useState<LyricsPayload | null>(null);
  const [guidanceAnalysis, setGuidanceAnalysis] = useState<GuidanceAnalysis | null>(null);
  const [editorValue, setEditorValue] = useState("");
  const [projectLoading, setProjectLoading] = useState(false);
  const [projectsLoading, setProjectsLoading] = useState(false);
  const [lyricsLoading, setLyricsLoading] = useState(false);
  const [guidanceLoading, setGuidanceLoading] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [savingDraft, setSavingDraft] = useState(false);
  const [confirmingLyrics, setConfirmingLyrics] = useState(false);
  const [guidanceStarting, setGuidanceStarting] = useState(false);
  const [processingModalOpen, setProcessingModalOpen] = useState(false);
  const [processingNotice, setProcessingNotice] = useState<string | null>(null);
  const [deletingProjectId, setDeletingProjectId] = useState<string | null>(null);
  const [analysisMessage, setAnalysisMessage] = useState("Choose an English song to begin a fresh analysis.");
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [audioPlaybackError, setAudioPlaybackError] = useState<string | null>(null);
  const [lyricsFeedback, setLyricsFeedback] = useState<string | null>(null);
  const [lyricsError, setLyricsError] = useState<string | null>(null);
  const [guidanceError, setGuidanceError] = useState<string | null>(null);
  const [projectListError, setProjectListError] = useState<string | null>(null);

  const playbackMode = audioPlaybackMode(project.audio_assets);
  const audioReady = playbackMode !== "unavailable";
  const audioPreparing = audioIsPreparing(project.audio_assets);
  const audioFailed = allPlayableAudioFailed(project.audio_assets);
  const audioSourceKey = audioSourcesKey(project.audio_assets);
  const dirtyLyrics = hasUnsavedChanges(editorValue, lyrics);
  const processingView = useMemo(() => processingProgress(workflow), [workflow]);
  const guidancePlaybackReady = Boolean(
    workflow?.state === "guidance_ready"
    && workflow.lyric_review_status === "confirmed"
    && workflow.can_explore_guidance
    && guidanceAnalysis?.current_for_confirmed_lyrics
    && guidanceAnalysis.availability.presentation?.status === "available"
    && guidanceAnalysis.phrases.length > 0
    && !dirtyLyrics,
  );
  const waveformBars = useMemo(
    () => waveform.map((height, index) => ({ height, delay: `${index * -0.027}s` })),
    [],
  );

  const refreshProjects = useCallback(async () => {
    setProjectsLoading(true);
    setProjectListError(null);
    try {
      const response = await getProjects();
      setProjects(response.projects);
      return response.projects;
    } catch (error) {
      setProjectListError(friendlyError(error));
      return [];
    } finally {
      setProjectsLoading(false);
    }
  }, []);

  const loadLyrics = useCallback(async (projectId: string) => {
    setLyricsLoading(true);
    setLyricsError(null);
    try {
      const payload = await getLyrics(projectId);
      setLyrics(payload);
      setEditorValue(editorInitialValue(payload));
    } catch (error) {
      setLyrics(null);
      setEditorValue("");
      setLyricsError(friendlyError(error));
    } finally {
      setLyricsLoading(false);
    }
  }, []);

  const loadGuidance = useCallback(async (
    projectId: string,
    status: WorkflowStatusData,
  ) => {
    const requestId = ++guidanceRequestId.current;
    setGuidanceAnalysis(null);
    setGuidanceError(null);
    setGuidanceLoading(false);
    if (
      status.state !== "guidance_ready"
      || status.lyric_review_status !== "confirmed"
      || !status.can_explore_guidance
    ) {
      return;
    }
    setGuidanceLoading(true);
    try {
      const nextAnalysis = await getProjectAnalysis(projectId);
      if (guidanceRequestId.current === requestId) {
        setGuidanceAnalysis(nextAnalysis);
      }
    } catch (error) {
      if (guidanceRequestId.current === requestId) {
        setGuidanceError(friendlyError(error));
      }
    } finally {
      if (guidanceRequestId.current === requestId) {
        setGuidanceLoading(false);
      }
    }
  }, []);

  const loadProject = useCallback(async (
    projectId: string,
    focusReview = false,
    restoreUi = false,
  ) => {
    setProjectLoading(true);
    setAnalysisError(null);
    try {
      const [projectResult, statusResult] = await Promise.all([
        getProject(projectId),
        getWorkflowStatus(projectId),
      ]);
      originalAudio.current?.pause();
      vocalAudio.current?.pause();
      accompanimentAudio.current?.pause();
      setActivePlaybackPhrase(0);
      const storedSelection = restoreUi
        ? Number(window.sessionStorage.getItem(selectedPhraseStorageKey(projectId)))
        : 0;
      const tabKey = transcriptionTabStorageKey(projectId);
      const restoredTab = normalizeTranscriptionTab(
        restoreUi ? window.sessionStorage.getItem(tabKey) : null,
      );
      setActiveTab(restoredTab);
      window.sessionStorage.setItem(tabKey, restoredTab);
      setSelectedReviewPhrase(
        Number.isInteger(storedSelection)
          ? Math.max(0, Math.min(storedSelection, projectResult.phrases.length - 1))
          : 0,
      );
      setCurrentTime(0);
      setIsPlaying(false);
      setProject(projectResult);
      setAudioPlaybackError(null);
      setWorkflow(statusResult);
      setAnalysisMessage(workflowStateLabel(statusResult));
      await Promise.all([
        loadLyrics(projectId),
        loadGuidance(projectId, statusResult),
      ]);
      if (focusReview || ["awaiting_lyrics_review", "lyrics_draft_saved"].includes(statusResult.state)) {
        window.setTimeout(() => workflowSection.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
      } else if (restoreUi) {
        const storedScroll = Number(
          window.sessionStorage.getItem(scrollStorageKey(projectId)),
        );
        if (Number.isFinite(storedScroll) && storedScroll > 0) {
          window.setTimeout(() => window.scrollTo({ top: storedScroll }), 50);
        }
      }
      return true;
    } catch (error) {
      setActiveTab("Score");
      setProject(EMPTY_PROJECT);
      setWorkflow(null);
      setAnalysisError(
        error instanceof Error && "status" in error && error.status === 404
          ? "This analysis could not be found. It may have been removed."
          : friendlyError(error),
      );
      return false;
    } finally {
      setProjectLoading(false);
    }
  }, [loadGuidance, loadLyrics]);

  const refreshStatus = useCallback(async (projectId: string) => {
    try {
      const next = await getWorkflowStatus(projectId);
      setWorkflow(next);
      setAnalysisMessage(next.live_job?.message || workflowStateLabel(next));
      if (next.state === "failed") {
        setAnalysisError(next.error || "Vocalis could not complete this analysis. Please try again.");
      }
      return next;
    } catch (error) {
      setAnalysisError(friendlyError(error));
      return null;
    }
  }, []);

  const refreshProjectSnapshot = useCallback(async (projectId: string) => {
    try {
      const nextProject = await getProject(projectId);
      setProject((current) => (
        current.project_id === projectId ? nextProject : current
      ));
      return nextProject;
    } catch (error) {
      setAnalysisError(friendlyError(error));
      return null;
    }
  }, []);

  useEffect(() => {
    const restoreRoute = () => {
      const routeProjectId = projectIdFromPathname(window.location.pathname);
      if (!routeProjectId) {
        setView("new_analysis");
        return;
      }
      setView("workspace");
      void loadProject(routeProjectId, false, true);
    };
    const initialRouteTimer = window.setTimeout(() => {
      void refreshProjects();
      restoreRoute();
    }, 0);
    window.addEventListener("popstate", restoreRoute);
    return () => {
      window.clearTimeout(initialRouteTimer);
      window.removeEventListener("popstate", restoreRoute);
    };
  }, [loadProject, refreshProjects]);

  useEffect(() => {
    if (view !== "workspace" || !project.project_id) return;
    const rememberScroll = () => {
      window.sessionStorage.setItem(
        scrollStorageKey(project.project_id), String(window.scrollY),
      );
    };
    window.addEventListener("scroll", rememberScroll, { passive: true });
    return () => window.removeEventListener("scroll", rememberScroll);
  }, [project.project_id, view]);

  useEffect(() => {
    if (!workflow || !["core_processing", "post_review_processing"].includes(workflow.state)) return;
    const timer = window.setInterval(() => {
      void (async () => {
        const [next, nextProject] = await Promise.all([
          refreshStatus(workflow.project_id),
          refreshProjectSnapshot(workflow.project_id),
        ]);
        if (!next || !nextProject) return;
        if (next.state === "awaiting_lyrics_review") {
          await Promise.all([
            loadLyrics(next.project_id),
            loadGuidance(next.project_id, next),
            refreshProjects(),
          ]);
          workflowSection.current?.scrollIntoView({ behavior: "smooth", block: "start" });
        }
        if (next.state === "guidance_ready" || next.state === "failed") {
          await Promise.all([
            loadLyrics(next.project_id),
            loadGuidance(next.project_id, next),
            refreshProjects(),
          ]);
        }
      })();
    }, 1500);
    return () => window.clearInterval(timer);
  }, [
    loadGuidance,
    loadLyrics,
    refreshProjectSnapshot,
    refreshProjects,
    refreshStatus,
    workflow,
  ]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      if (!processingView) {
        setProcessingModalOpen(false);
        return;
      }
      if (processingView.failed) {
        setProcessingModalOpen(true);
        return;
      }
      const dismissed = window.sessionStorage.getItem(
        progressSessionKey(workflow!.project_id, processingView.phase),
      ) === "background";
      setProcessingModalOpen(!dismissed);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [processingView, workflow]);

  const previousWorkflowState = useRef<{
    projectId: string;
    state: WorkflowStatusData["state"];
  } | null>(null);
  useEffect(() => {
    const previousRecord = previousWorkflowState.current;
    const previous = previousRecord && workflow
      && previousRecord.projectId === workflow.project_id
      ? previousRecord.state
      : null;
    const current = workflow?.state ?? null;
    const transitionTimer = window.setTimeout(() => {
      if (previous === "core_processing" && current === "awaiting_lyrics_review") {
        setProcessingNotice("Your draft lyrics are ready to review.");
        workflowSection.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
      if (previous === "post_review_processing" && current === "guidance_ready") {
        setProcessingNotice("Your guided lyrics are ready.");
        guidanceSection.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }, 0);
    if (previous && previous !== current && workflow?.project_id) {
      if (previous === "core_processing") {
        window.sessionStorage.removeItem(progressSessionKey(workflow.project_id, "initial"));
      }
      if (previous === "post_review_processing") {
        window.sessionStorage.removeItem(progressSessionKey(workflow.project_id, "confirmed"));
      }
    }
    previousWorkflowState.current = workflow && current
      ? { projectId: workflow.project_id, state: current }
      : null;
    return () => window.clearTimeout(transitionTimer);
  }, [workflow]);

  useEffect(() => {
    if (!processingNotice) return;
    const timer = window.setTimeout(() => setProcessingNotice(null), 7000);
    return () => window.clearTimeout(timer);
  }, [processingNotice]);

  useEffect(() => {
    if (vocalAudio.current) vocalAudio.current.volume = vocalLevel / 100;
  }, [audioSourceKey, vocalLevel]);

  useEffect(() => {
    if (accompanimentAudio.current) accompanimentAudio.current.volume = accompanimentLevel / 100;
  }, [accompanimentLevel, audioSourceKey]);

  useEffect(() => {
    originalAudio.current?.pause();
    vocalAudio.current?.pause();
    accompanimentAudio.current?.pause();
    originalAudio.current?.load();
    vocalAudio.current?.load();
    accompanimentAudio.current?.load();
    const resetTimer = window.setTimeout(() => {
      setAudioPlaybackError(null);
      setIsPlaying(false);
    }, 0);
    return () => window.clearTimeout(resetTimer);
  }, [audioSourceKey]);

  async function togglePlayback() {
    const original = originalAudio.current;
    const vocal = vocalAudio.current;
    const accompaniment = accompanimentAudio.current;
    if (!audioReady) {
      setAudioPlaybackError(
        audioPreparing
          ? "Audio is still being prepared."
          : "Audio playback is unavailable for this analysis.",
      );
      return;
    }
    if (isPlaying) {
      original?.pause();
      vocal?.pause();
      accompaniment?.pause();
      setIsPlaying(false);
      return;
    }
    try {
      setAudioPlaybackError(null);
      if (playbackMode === "stems" && vocal && accompaniment) {
        accompaniment.currentTime = vocal.currentTime;
        await Promise.all([vocal.play(), accompaniment.play()]);
      } else if (playbackMode === "original" && original) {
        await original.play();
      } else {
        throw new Error("Playable audio element is unavailable");
      }
      setIsPlaying(true);
    } catch {
      original?.pause();
      vocal?.pause();
      accompaniment?.pause();
      setIsPlaying(false);
      setAudioPlaybackError(
        audioPreparing
          ? "Audio is still being prepared."
          : "Audio playback could not start. The audio file may be unavailable or unsupported.",
      );
    }
  }

  function seekTo(value: number) {
    if (!audioReady) return;
    if (originalAudio.current) originalAudio.current.currentTime = value;
    if (vocalAudio.current) vocalAudio.current.currentTime = value;
    if (accompanimentAudio.current) accompanimentAudio.current.currentTime = value;
    setCurrentTime(value);
    const phraseIndex = guidancePlaybackReady && guidanceAnalysis
      ? phraseAtPlaybackTime(guidanceAnalysis.phrases, value, activePlaybackPhrase)
      : phraseIndexAtTime(project.phrases, value, activePlaybackPhrase);
    if (phraseIndex >= 0 && phraseIndex !== activePlaybackPhrase) {
      setActivePlaybackPhrase(phraseIndex);
    }
  }

  function handlePrimaryTimeUpdate(event: SyntheticEvent<HTMLAudioElement>) {
    const source = event.currentTarget;
    if (
      (playbackMode === "stems" && source !== vocalAudio.current)
      || (playbackMode === "original" && source !== originalAudio.current)
    ) return;
    const time = source.currentTime;
    setCurrentTime(time);
    const phraseIndex = guidancePlaybackReady && guidanceAnalysis
      ? phraseAtPlaybackTime(guidanceAnalysis.phrases, time, activePlaybackPhrase)
      : phraseIndexAtTime(project.phrases, time, activePlaybackPhrase);
    if (phraseIndex >= 0 && phraseIndex !== activePlaybackPhrase) {
      setActivePlaybackPhrase(phraseIndex);
    }
    const accompaniment = accompanimentAudio.current;
    if (
      playbackMode === "stems"
      && accompaniment
      && Math.abs(accompaniment.currentTime - time) > 0.12
    ) {
      accompaniment.currentTime = time;
    }
  }

  function handlePrimaryAudioEnded() {
    accompanimentAudio.current?.pause();
    setIsPlaying(false);
    setCurrentTime(0);
    setActivePlaybackPhrase(0);
  }

  function handleConfirmedAudioError(kind: "original" | "vocals" | "accompaniment") {
    if (playbackMode === "unavailable") return;
    const relevant = playbackMode === "original"
      ? kind === "original"
      : kind === "vocals" || kind === "accompaniment";
    if (!relevant) return;
    setIsPlaying(false);
    setAudioPlaybackError(
      audioPreparing
        ? "Audio is still being prepared."
        : "Audio playback could not start. The audio file may be unavailable or unsupported.",
    );
  }

  function selectGuidancePhrase(index: number) {
    setSelectedReviewPhrase(index);
    if (project.project_id) {
      window.sessionStorage.setItem(
        selectedPhraseStorageKey(project.project_id), String(index),
      );
    }
  }

  function selectTranscriptionTab(tab: TranscriptionTab) {
    setActiveTab(tab);
    if (project.project_id) {
      window.sessionStorage.setItem(transcriptionTabStorageKey(project.project_id), tab);
    }
  }

  function handleTranscriptionTabKey(
    event: ReactKeyboardEvent<HTMLButtonElement>,
    tab: TranscriptionTab,
  ) {
    const currentIndex = TRANSCRIPTION_TABS.indexOf(tab);
    let nextIndex: number | null = null;
    if (event.key === "ArrowRight") nextIndex = (currentIndex + 1) % TRANSCRIPTION_TABS.length;
    if (event.key === "ArrowLeft") nextIndex = (currentIndex - 1 + TRANSCRIPTION_TABS.length) % TRANSCRIPTION_TABS.length;
    if (event.key === "Home") nextIndex = 0;
    if (event.key === "End") nextIndex = TRANSCRIPTION_TABS.length - 1;
    if (nextIndex == null) return;
    event.preventDefault();
    const next = TRANSCRIPTION_TABS[nextIndex];
    selectTranscriptionTab(next);
    window.requestAnimationFrame(() => {
      document.getElementById(`transcription-tab-${next.toLowerCase()}`)?.focus();
    });
  }

  async function playGuidancePhrase(index: number, startTime: number | null) {
    selectGuidancePhrase(index);
    if (startTime != null) seekTo(startTime);
    if (!isPlaying) await togglePlayback();
  }

  function acceptFile(file?: File) {
    if (!file) return;
    if (!file.type.startsWith("audio/") && !/\.(mp3|wav|flac|m4a|aac|ogg)$/i.test(file.name)) {
      setAnalysisError("Choose an MP3, WAV, FLAC, M4A, AAC, or OGG audio file.");
      return;
    }
    setSelectedFile(file);
  }

  function handleFile(event: ChangeEvent<HTMLInputElement>) {
    acceptFile(event.target.files?.[0]);
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setDragging(false);
    acceptFile(event.dataTransfer.files?.[0]);
  }

  async function startAnalysis() {
    if (!selectedFile || isAnalyzing) return;
    setIsAnalyzing(true);
    setAnalysisError(null);
    setAnalysisMessage("Uploading audio for a completely fresh analysis…");
    try {
      const upload = await uploadSong(selectedFile);
      setSelectedFile(null);
      setWorkflow({
        project_id: upload.project_id,
        state: "core_processing",
        active_stage: "project_created",
        completed_stages: [],
        failed_stage: null,
        error: null,
        lyric_review_status: "review_required",
        lyric_confirmation_timestamp: null,
        experimental_analysis_status: "not_started",
        can_review_lyrics: false,
        can_explore_guidance: false,
        progress: 0,
        stages: [],
        updated_at_utc: null,
      });
      setAnalysisMessage(
        upload.duplicate_audio_notice
          ? "A matching upload exists in History, but this song is being analysed independently from scratch."
          : "Processing the new song from scratch",
      );
      window.history.pushState({}, "", analysisPath(upload.project_id));
      setView("workspace");
      await Promise.all([
        loadProject(upload.project_id),
        refreshProjects(),
      ]);
      setIsAnalyzing(false);
    } catch (error) {
      setAnalysisError(friendlyError(error));
      setAnalysisMessage("Analysis stopped");
      setIsAnalyzing(false);
    }
  }

  async function selectProject(projectId: string) {
    if (projectLoading) return;
    if (projectId === project.project_id) {
      window.history.pushState({}, "", analysisPath(projectId));
      setView("workspace");
      return;
    }
    window.history.pushState({}, "", analysisPath(projectId));
    await loadProject(projectId);
    setView("workspace");
  }

  async function removeProject(item: ProjectListItem) {
    if (deletingProjectId) return;
    const confirmed = window.confirm(
      `Delete “${item.title}” and all of its stored analysis files? This cannot be undone.`,
    );
    if (!confirmed) return;
    setDeletingProjectId(item.project_id);
    setProjectListError(null);
    try {
      await deleteProject(item.project_id);
      await refreshProjects();
      if (project.project_id === item.project_id) {
        originalAudio.current?.pause();
        vocalAudio.current?.pause();
        accompanimentAudio.current?.pause();
        setProject(EMPTY_PROJECT);
        setWorkflow(null);
        setLyrics(null);
        setGuidanceAnalysis(null);
        window.history.pushState({}, "", "/");
        setView("new_analysis");
      }
    } catch (error) {
      setProjectListError(friendlyError(error));
    } finally {
      setDeletingProjectId(null);
    }
  }

  async function saveDraft() {
    if (!workflow || savingDraft || !editorValue.trim()) return;
    setSavingDraft(true);
    setLyricsError(null);
    setLyricsFeedback(null);
    try {
      await saveLyrics(workflow.project_id, lyricLines(editorValue), lyrics?.language || "en");
      await Promise.all([loadLyrics(workflow.project_id), refreshStatus(workflow.project_id), refreshProjects()]);
      setLyricsFeedback("Draft saved. The lyrics are still awaiting explicit confirmation.");
    } catch (error) {
      setLyricsError(friendlyError(error));
    } finally {
      setSavingDraft(false);
    }
  }

  async function confirmCurrentLyrics() {
    if (!workflow || confirmingLyrics || !editorValue.trim()) return;
    setConfirmingLyrics(true);
    setLyricsError(null);
    setLyricsFeedback(null);
    try {
      await confirmLyrics(workflow.project_id, lyricLines(editorValue), lyrics?.language || "en");
      setShowConfirmation(false);
      await Promise.all([
        loadProject(workflow.project_id),
        refreshProjects(),
      ]);
      setLyricsFeedback("Lyrics confirmed. You can now generate experimental guidance.");
    } catch (error) {
      setLyricsError(friendlyError(error));
    } finally {
      setConfirmingLyrics(false);
    }
  }

  async function generateGuidance() {
    if (!workflow || guidanceStarting || dirtyLyrics || !canGenerateGuidance(workflow)) return;
    setGuidanceStarting(true);
    setAnalysisError(null);
    setGuidanceAnalysis(null);
    setGuidanceError(null);
    try {
      await startGuidance(workflow.project_id);
      await refreshStatus(workflow.project_id);
      setAnalysisMessage("Creating guidance");
    } catch (error) {
      setAnalysisError(friendlyError(error));
    } finally {
      setGuidanceStarting(false);
    }
  }

  function stageStatus(stageId: string) {
    if (!workflow) return "pending";
    if (stageId === "lyrics_review") {
      return workflow.lyric_review_status === "confirmed"
        ? "completed"
        : ["unknown", "review_required", "draft_saved"].includes(workflow.lyric_review_status)
          ? "running"
          : "pending";
    }
    return displayedWorkflowStageStatus(workflow, stageId);
  }

  function continueProcessingInBackground() {
    if (!workflow || !processingView || processingView.failed) return;
    window.sessionStorage.setItem(
      progressSessionKey(workflow.project_id, processingView.phase),
      "background",
    );
    setProcessingModalOpen(false);
  }

  function reopenProcessingModal() {
    if (!workflow || !processingView) return;
    window.sessionStorage.removeItem(
      progressSessionKey(workflow.project_id, processingView.phase),
    );
    setProcessingModalOpen(true);
  }

  function showHistory() {
    window.history.pushState({}, "", "/");
    setView("history");
  }

  function showFreshLanding() {
    originalAudio.current?.pause();
    vocalAudio.current?.pause();
    accompanimentAudio.current?.pause();
    window.history.pushState({}, "", "/");
    setSelectedFile(null);
    setAnalysisError(null);
    setAnalysisMessage("Choose an English song to begin a fresh analysis.");
    setProcessingModalOpen(false);
    setProcessingNotice(null);
    setView("new_analysis");
  }

  if (view === "history") {
    return (
      <PreviousAnalyses
        projects={projects}
        loading={projectsLoading}
        error={projectListError}
        deletingProjectId={deletingProjectId}
        onOpen={(projectId) => void selectProject(projectId)}
        onDelete={(item) => void removeProject(item)}
        onRefresh={() => void refreshProjects()}
        onNewAnalysis={showFreshLanding}
      />
    );
  }

  if (view === "new_analysis") {
    return (
      <main className="launch-shell">
        <div className="ambient ambient-one" />
        <div className="ambient ambient-two" />
        <header className="launch-nav">
          <div className="brand-lockup"><MiniMark /><span>VOCALIS</span></div>
          <button type="button" className="history-link" onClick={showHistory}>
            Previous analyses{projects.length ? ` (${projects.length})` : ""}
          </button>
        </header>

        <section className="new-analysis-stage">
          <div className="launch-copy">
            <span className="eyebrow"><i /> AI VOCAL LEARNING STUDIO</span>
            <h1>Understand how a song is <em>sung.</em></h1>
            <p>
              Upload an English song to create a new vocal transcription, lyric review,
              technique map, emotion analysis and practical learner guidance.
            </p>
            <div className="fresh-analysis-badge">
              <span>✓</span>
              <div><b>Fresh analysis enabled</b><small>No previous song results or corrected lyrics will be reused.</small></div>
            </div>
          </div>

          <section className="upload-card panel" aria-labelledby="new-analysis-title">
            <span className="section-kicker">NEW ANALYSIS</span>
            <h2 id="new-analysis-title">Upload a new song</h2>
            <p>Core processing pauses when the machine lyrics are ready for your review.</p>
            <div
              className={dragging ? "drop-zone landing-drop-zone dragging" : "drop-zone landing-drop-zone"}
              onDragOver={(event) => { event.preventDefault(); setDragging(true); }}
              onDragLeave={() => setDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInput.current?.click()}
            >
              <input
                ref={fileInput}
                type="file"
                accept="audio/*,.mp3,.wav,.flac,.m4a,.aac,.ogg"
                onChange={handleFile}
              />
              <div className="upload-orbit"><MiniMark compact /></div>
              {selectedFile
                ? <><b>{selectedFile.name}</b><span>{(selectedFile.size / 1024 / 1024).toFixed(2)} MB · ready for a new project</span></>
                : <><b>Drop a song here, or choose a file</b><span>MP3, WAV, FLAC, M4A, AAC or OGG · maximum 150 MB</span></>}
            </div>
            <button
              className="analyze-button launch-analyze-button"
              disabled={!selectedFile || isAnalyzing}
              onClick={() => void startAnalysis()}
            >
              {isAnalyzing ? "Creating fresh analysis…" : "Analyse a new song"} <span>→</span>
            </button>
            <div className={analysisError ? "launch-status error" : "launch-status"} aria-live="polite">
              <i className={isAnalyzing ? "working" : ""} />
              <div><b>{isAnalyzing ? "New project in progress" : "Processing status"}</b><span>{analysisError ?? analysisMessage}</span></div>
            </div>
          </section>
        </section>
      </main>
    );
  }

  if (view === "workspace" && !project.project_id) {
    return (
      <main className="launch-shell route-loading-shell">
        <div className="ambient ambient-one" />
        <div className="ambient ambient-two" />
        <section className="route-loading-card panel" aria-live="polite">
          <span className="section-kicker">PROJECT ANALYSIS</span>
          <h1>{projectLoading ? "Loading your analysis…" : "Analysis unavailable"}</h1>
          <p>
            {projectLoading
              ? "Restoring the selected project and its current results."
              : analysisError ?? "This analysis could not be found."}
          </p>
          {!projectLoading && (
            <button type="button" className="analyze-button" onClick={showFreshLanding}>
              Back to new analysis
            </button>
          )}
        </section>
      </main>
    );
  }

  const musicSheetReady = Boolean(
    project.score?.current && project.assets.musicxml_download,
  );
  const musicSheetMessage = project.score?.download_message
    ?? "Finish reviewing the lyrics to generate the music sheet.";

  return (
    <main className="app-shell">
      {processingView && processingModalOpen && (
        <ProcessingProgressModal
          progress={processingView}
          onContinueBackground={continueProcessingInBackground}
          onRetry={
            processingView.phase === "confirmed" && canGenerateGuidance(workflow)
              ? () => void generateGuidance()
              : undefined
          }
          onReturn={() => setProcessingModalOpen(false)}
        />
      )}
      {processingView && !processingModalOpen && (
        <CompactProcessingIndicator
          progress={processingView}
          onOpen={reopenProcessingModal}
        />
      )}
      <audio
        key={`original-${project.audio_assets.original.version ?? "pending"}`}
        ref={originalAudio}
        src={project.audio_assets.original.url || undefined}
        preload="metadata"
        onTimeUpdate={handlePrimaryTimeUpdate}
        onEnded={handlePrimaryAudioEnded}
        onError={() => handleConfirmedAudioError("original")}
      />
      <audio
        key={`vocals-${project.audio_assets.vocals.version ?? "pending"}`}
        ref={vocalAudio}
        src={project.audio_assets.vocals.url || undefined}
        preload="metadata"
        onTimeUpdate={handlePrimaryTimeUpdate}
        onEnded={handlePrimaryAudioEnded}
        onError={() => handleConfirmedAudioError("vocals")}
      />
      <audio
        key={`accompaniment-${project.audio_assets.accompaniment.version ?? "pending"}`}
        ref={accompanimentAudio}
        src={project.audio_assets.accompaniment.url || undefined}
        preload="metadata"
        onError={() => handleConfirmedAudioError("accompaniment")}
      />
      <div className="ambient ambient-one" />
      <div className="ambient ambient-two" />

      <section className="workspace">
        <header className="topbar">
          <div>
            <span className="eyebrow"><i /> AI VOCAL INTELLIGENCE</span>
            <h1>Make every phrase <em>visible.</em></h1>
          </div>
          <div className="top-actions">
            <button className="project-toggle" onClick={showHistory}>
              Previous analyses
            </button>
            <span className="language-pill">ENGLISH ONLY</span>
            <button className="new-analysis" onClick={showFreshLanding}>
              <span>＋</span> Analyse a new song
            </button>
          </div>
        </header>

        {processingNotice && (
          <div className="processing-phase-notice" role="status">
            <span aria-hidden="true">✓</span>
            <p>{processingNotice}</p>
          </div>
        )}

        <section className="project-header panel reveal-one">
          <div className="project-identity">
            <button
              className={isPlaying ? "play-button playing" : "play-button"}
              onClick={() => void togglePlayback()}
              disabled={!audioReady}
              aria-label={isPlaying ? "Pause preview" : "Play preview"}
            >
              {isPlaying ? "Ⅱ" : "▶"}
            </button>
            <div>
              <div className="file-line">
                <span className="live-dot" />
                <span>{workflow ? workflowStateLabel(workflow).toUpperCase() : "LOCAL DEMO PROJECT"}</span>
              </div>
              <h2>{project.title} — Vocal Study</h2>
              <p>{project.original_filename} · {formatTime(project.duration)} · Lead vocal isolated</p>
              {!audioReady && (
                <p className={audioFailed ? "audio-availability failed" : "audio-availability"}>
                  {audioFailed
                    ? "Audio playback is unavailable for this analysis."
                    : "Audio is still being prepared."}
                </p>
              )}
              {audioPlaybackError && <p className="audio-availability failed">{audioPlaybackError}</p>}
            </div>
          </div>
          <div className="metric-row">
            <div><span>Tempo</span><strong>{project.tempo}</strong><small>BPM</small></div>
            <div><span>Key</span><strong>{project.key.split(" ")[0]}</strong><small>{project.key.split(" ").slice(1).join(" ").toUpperCase()}</small></div>
            <div><span>Lyrics</span><strong>{project.word_count}</strong><small>WORDS</small></div>
            <div><span>Notes</span><strong>{project.note_count}</strong><small>EVENTS</small></div>
          </div>
        </section>

        <section className="wave-panel panel reveal-two">
          <div className="timecode">{formatTime(currentTime)}</div>
          <button
            className={isPlaying ? "waveform active" : "waveform"}
            aria-label="Seek through audio"
            disabled={!audioReady}
            onClick={(event) => {
              const bounds = event.currentTarget.getBoundingClientRect();
              seekTo(((event.clientX - bounds.left) / bounds.width) * project.duration);
            }}
          >
            {waveformBars.map((bar, index) => (
              <i key={index} style={{ height: `${bar.height}%`, animationDelay: bar.delay }} />
            ))}
            <span className="wave-playhead" style={{ left: `${Math.min(100, (currentTime / Math.max(project.duration, 1)) * 100)}%` }} />
          </button>
          <div className="track-controls">
            <span>VOCAL</span><input aria-label="Vocal level" type="range" value={vocalLevel} disabled={project.audio_assets.vocals.status !== "available"} onChange={(event) => setVocalLevel(Number(event.target.value))} />
            <span>ACCOMP.</span><input aria-label="Accompaniment level" type="range" value={accompanimentLevel} disabled={project.audio_assets.accompaniment.status !== "available"} onChange={(event) => setAccompanimentLevel(Number(event.target.value))} />
            <b>{formatTime(project.duration)}</b>
          </div>
        </section>

        <section className="pipeline panel reveal-three" aria-label="Analysis pipeline">
          <div className="pipeline-title">
            <span>ANALYSIS PIPELINE</span>
            <small className={analysisError ? "analysis-message error" : "analysis-message"}>
              {analysisError ?? (projectLoading ? "Loading project…" : analysisMessage)}
            </small>
            <b>Overall progress: {overallWorkflowProgress(workflow)}%</b>
          </div>
          <div className="pipeline-steps">
            {workflowSteps.map((step, index) => {
              const status = stageStatus(step.id);
              return (
                <div className={`pipeline-item ${status === "completed" ? "complete" : status === "running" ? "current" : status === "failed" ? "failed" : ""}`} key={step.id}>
                  <i>{status === "completed" ? "✓" : index + 1}</i>
                  <span>{step.label}</span>
                  {index < workflowSteps.length - 1 && <em />}
                </div>
              );
            })}
          </div>
        </section>

        <section className="workflow-grid reveal-four" ref={workflowSection}>
          <LyricsReview
            lyrics={lyrics}
            editorValue={editorValue}
            workflow={workflow}
            loading={lyricsLoading}
            saving={savingDraft}
            confirming={confirmingLyrics}
            dirty={dirtyLyrics}
            feedback={lyricsFeedback}
            error={lyricsError}
            onChange={(value) => {
              setEditorValue(value);
              setLyricsFeedback(null);
              if (workflow?.lyric_review_status === "confirmed") {
                setAnalysisMessage("Confirmed lyrics have local edits and require confirmation again.");
              }
            }}
            onSave={() => void saveDraft()}
            onConfirm={() => setShowConfirmation(true)}
          />
          <WorkflowStatus
            status={workflow}
            loading={projectLoading}
            onGenerateGuidance={() => void generateGuidance()}
            guidanceStarting={guidanceStarting}
            guidanceEnabled={canGenerateGuidance(workflow) && !dirtyLyrics}
            guidanceExploreEnabled={guidancePlaybackReady && !guidanceLoading}
            onExploreGuidance={() => guidanceSection.current?.scrollIntoView({
              behavior: "smooth",
              block: "start",
            })}
            error={analysisError}
          />
        </section>

        <div ref={guidanceSection}>
          <GuidanceExplorer
            key={project.project_id}
            projectId={project.project_id}
            workflow={workflow}
            analysis={guidanceAnalysis}
            loading={guidanceLoading}
            error={guidanceError}
            dirtyLyrics={dirtyLyrics}
            currentTime={currentTime}
            activePhraseIndex={activePlaybackPhrase}
            selectedReviewPhraseIndex={selectedReviewPhrase}
            onRetry={() => {
              if (workflow) void loadGuidance(project.project_id, workflow);
            }}
            onSelectPhrase={selectGuidancePhrase}
            onPlayFromPhrase={(index, startTime) => void playGuidancePhrase(index, startTime)}
            onGuidanceChanged={async () => {
              if (workflow) await loadGuidance(project.project_id, workflow);
            }}
          />
        </div>

        <section className="results-grid score-only">
          <article className="score-card panel">
            <div className="card-head">
              <div><span className="section-kicker">TRANSCRIPTION WORKSPACE</span><h3>Lead vocal score</h3></div>
              <div className="tabs" role="tablist" aria-label="Transcription workspace views">
                {TRANSCRIPTION_TABS.map((tab) => (
                  <button
                    key={tab}
                    id={`transcription-tab-${tab.toLowerCase()}`}
                    type="button"
                    onClick={() => selectTranscriptionTab(tab)}
                    onKeyDown={(event) => handleTranscriptionTabKey(event, tab)}
                    className={activeTab === tab ? "active" : ""}
                    role="tab"
                    aria-selected={activeTab === tab}
                    aria-controls="transcription-workspace-panel"
                    tabIndex={activeTab === tab ? 0 : -1}
                  >{tab}</button>
                ))}
              </div>
            </div>

            <div
              className="score-surface"
              id="transcription-workspace-panel"
              role="tabpanel"
              aria-labelledby={`transcription-tab-${activeTab.toLowerCase()}`}
            >
              {activeTab === "Score" && (
                <div className="score-view">
                  <div className="score-meta"><span>Lead Vocal</span><b>♩ = {project.tempo}</b><b>{project.key}</b><b>4 / 4</b></div>
                  <MusicXmlScore
                    key={project.assets.musicxml || `${project.project_id}-stale`}
                    url={project.assets.musicxml}
                  />
                  <div className="score-caution">
                    <span>◇</span>
                    <div>
                      <b>{project.score?.current === false ? "Updating lead vocal score" : "Generated project score"}</b>
                      <p>
                        {project.score?.current === false
                          ? "The previous score is hidden until corrected lyrics are aligned and attached."
                          : "This is the latest score generated from your confirmed lyrics."}
                      </p>
                    </div>
                  </div>
                </div>
              )}
              {activeTab === "Lyrics" && (
                <div className="lyrics-view">
                  <span className="lyrics-label">{project.phrase_count} PHRASES · {project.word_count} ALIGNED WORDS</span>
                  {project.lyrics.length
                    ? project.lyrics.map((line, index) => <p key={`${line}-${index}`}>{line}</p>)
                    : <p>Aligned lyrics will appear after explicit review and alignment.</p>}
                </div>
              )}
              {activeTab === "Stems" && (
                <div className="stems-view">
                  <div className="stem-row"><MiniMark compact /><div><b>Lead vocal</b><span>htdemucs · stereo WAV</span></div><em>−2.1 dB</em><input aria-label="Lead vocal stem" type="range" value={vocalLevel} disabled={project.audio_assets.vocals.status !== "available"} onChange={(event) => setVocalLevel(Number(event.target.value))} /></div>
                  <div className="stem-row muted"><MiniMark compact /><div><b>Accompaniment</b><span>instrumental remainder</span></div><em>−10.4 dB</em><input aria-label="Accompaniment stem" type="range" value={accompanimentLevel} disabled={project.audio_assets.accompaniment.status !== "available"} onChange={(event) => setAccompanimentLevel(Number(event.target.value))} /></div>
                </div>
              )}
            </div>
            {activeTab === "Score" && (
              <div className="score-download-panel">
                <div className="music-sheet-download">
                  <div>
                    <span className="section-kicker">YOUR SCORE</span>
                    <h4>Keep the music sheet</h4>
                    <p>Editable score for MuseScore and other notation applications</p>
                    <small>.musicxml</small>
                  </div>
                  {musicSheetReady ? (
                    <a
                      className="music-sheet-button"
                      href={project.assets.musicxml_download}
                      download={project.score?.download_filename}
                    >
                      Download music sheet
                    </a>
                  ) : (
                    <button type="button" className="music-sheet-button" disabled>
                      Download music sheet
                    </button>
                  )}
                </div>
                {!musicSheetReady && (
                  <p className="music-sheet-status" role="status">
                    {musicSheetMessage}
                  </p>
                )}
                <details className="other-downloads">
                  <summary>Other downloads</summary>
                  <div>
                    <span>
                      <b>Download MIDI</b>
                      <small>Note and timing data for music software</small>
                    </span>
                    {project.assets.midi_download ? (
                      <a href={project.assets.midi_download} download>Download MIDI</a>
                    ) : (
                      <button type="button" disabled>Download MIDI</button>
                    )}
                  </div>
                </details>
              </div>
            )}
          </article>

        </section>
      </section>

      <LyricsConfirmationDialog
        open={showConfirmation}
        busy={confirmingLyrics}
        onCancel={() => setShowConfirmation(false)}
        onConfirm={() => void confirmCurrentLyrics()}
      />
    </main>
  );
}
