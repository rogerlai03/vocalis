const ANALYSIS_PREFIX = "/analysis/";

export function analysisPath(projectId: string) {
  return `${ANALYSIS_PREFIX}${encodeURIComponent(projectId)}`;
}

export function projectIdFromPathname(pathname: string) {
  const match = pathname.match(/^\/analysis\/([^/]+)\/?$/);
  if (!match) return null;
  try {
    return decodeURIComponent(match[1]);
  } catch {
    return null;
  }
}

export function selectedPhraseStorageKey(projectId: string) {
  return `vocalis:selected-review-phrase:${projectId}`;
}

export function scrollStorageKey(projectId: string) {
  return `vocalis:project-scroll:${projectId}`;
}
