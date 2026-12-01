export const TRANSCRIPTION_TABS = ["Score", "Lyrics", "Stems"] as const;

export type TranscriptionTab = (typeof TRANSCRIPTION_TABS)[number];

export function normalizeTranscriptionTab(value: unknown): TranscriptionTab {
  if (typeof value !== "string") return "Score";
  const match = TRANSCRIPTION_TABS.find(
    (tab) => tab.toLowerCase() === value.trim().toLowerCase(),
  );
  return match ?? "Score";
}

export function transcriptionTabStorageKey(projectId: string) {
  return `vocalis:${projectId}:transcription-workspace-tab`;
}
