import type { GuidancePhrase } from "./vocalis-api";

export type LyricWord = GuidancePhrase["lyric_rendering"]["words"][number];
export type LyricGuidanceMark = GuidancePhrase["lyric_rendering"]["guidance_marks"][number];

export function activeWordIdAtTime(words: LyricWord[], currentTime: number) {
  return words.find((word) => (
    word.start_time_s != null
    && word.end_time_s != null
    && currentTime >= word.start_time_s
    && currentTime < word.end_time_s
  ))?.word_id ?? null;
}

export function marksForWord(marks: LyricGuidanceMark[], wordId: string) {
  return marks.filter((mark) => mark.word_ids.includes(wordId));
}

export function marksEndingAtWord(marks: LyricGuidanceMark[], wordId: string) {
  return marks.filter((mark) => (
    mark.word_ids.length > 0
    && mark.word_ids[mark.word_ids.length - 1] === wordId
  ));
}

export function phraseLevelMarks(marks: LyricGuidanceMark[]) {
  return marks.filter((mark) => mark.scope === "phrase");
}

export function techniqueIcon(name: string, kind: LyricGuidanceMark["kind"]) {
  const normalized = name.toLowerCase();
  if (normalized.includes("decrescendo")) return "↘";
  if (normalized.includes("crescendo")) return "↗";
  if (kind === "detected") return "◉";
  if (normalized.includes("vibrato")) return "≈";
  if (normalized.includes("breath")) return "◌";
  if (normalized.includes("glide") || normalized.includes("portamento")) return "↗";
  if (normalized.includes("onset")) return "•";
  if (normalized.includes("mix")) return "M";
  if (normalized.includes("head") || normalized.includes("falsetto")) return "H";
  if (normalized.includes("belt")) return "▲";
  return "✦";
}
