import type { AudioAsset, ProjectData } from "./vocalis-api";

export type AudioPlaybackMode = "stems" | "original" | "unavailable";

export function audioPlaybackMode(
  assets: ProjectData["audio_assets"],
): AudioPlaybackMode {
  if (
    assets.vocals.status === "available"
    && assets.accompaniment.status === "available"
  ) {
    return "stems";
  }
  if (assets.original.status === "available") return "original";
  return "unavailable";
}

export function audioAssetKey(asset: AudioAsset): string {
  return `${asset.status}:${asset.version ?? "none"}:${asset.url}`;
}

export function audioSourcesKey(assets: ProjectData["audio_assets"]): string {
  return [
    audioAssetKey(assets.original),
    audioAssetKey(assets.vocals),
    audioAssetKey(assets.accompaniment),
  ].join("|");
}

export function audioIsPreparing(assets: ProjectData["audio_assets"]): boolean {
  return Object.values(assets).some((asset) => (
    asset.status === "preparing" || asset.status === "temporarily_unavailable"
  ));
}

export function allPlayableAudioFailed(
  assets: ProjectData["audio_assets"],
): boolean {
  return Object.values(assets).every((asset) => asset.status === "failed");
}
