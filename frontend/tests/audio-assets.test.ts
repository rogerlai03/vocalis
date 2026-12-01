import assert from "node:assert/strict";
import test from "node:test";

import {
  allPlayableAudioFailed,
  audioIsPreparing,
  audioPlaybackMode,
  audioSourcesKey,
} from "../lib/audio-assets.ts";
import type { ProjectData } from "../lib/vocalis-api.ts";

function asset(
  status: ProjectData["audio_assets"]["original"]["status"],
  version: string | null = null,
  url = "",
) {
  return { status, version, url };
}

test("initial unavailable sources remain a preparation state", () => {
  const assets = {
    original: asset("preparing"),
    vocals: asset("preparing"),
    accompaniment: asset("preparing"),
  };
  assert.equal(audioPlaybackMode(assets), "unavailable");
  assert.equal(audioIsPreparing(assets), true);
  assert.equal(allPlayableAudioFailed(assets), false);
});

test("original playback activates independently before stems", () => {
  const assets = {
    original: asset("available", "original-v1", "/original?v=original-v1"),
    vocals: asset("preparing"),
    accompaniment: asset("preparing"),
  };
  assert.equal(audioPlaybackMode(assets), "original");
});

test("complete stems replace the original fallback", () => {
  const assets = {
    original: asset("available", "original-v1", "/original?v=original-v1"),
    vocals: asset("available", "vocal-v1", "/vocals?v=vocal-v1"),
    accompaniment: asset("available", "backing-v1", "/backing?v=backing-v1"),
  };
  assert.equal(audioPlaybackMode(assets), "stems");
});

test("asset versions produce stable reload keys only when sources change", () => {
  const first = {
    original: asset("available", "original-v1", "/original?v=original-v1"),
    vocals: asset("preparing"),
    accompaniment: asset("preparing"),
  };
  const same = structuredClone(first);
  const activated = {
    ...same,
    vocals: asset("available", "vocal-v1", "/vocals?v=vocal-v1"),
  };
  assert.equal(audioSourcesKey(first), audioSourcesKey(same));
  assert.notEqual(audioSourcesKey(first), audioSourcesKey(activated));
});

test("persistent absence is distinct from processing", () => {
  const assets = {
    original: asset("failed"),
    vocals: asset("failed"),
    accompaniment: asset("failed"),
  };
  assert.equal(audioIsPreparing(assets), false);
  assert.equal(allPlayableAudioFailed(assets), true);
});
