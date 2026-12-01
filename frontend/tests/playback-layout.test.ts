import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);

test("waveform and controls use flexible playback columns", async () => {
  const css = await readFile(new URL("app/globals.css", root), "utf8");
  const focused = css.slice(css.indexOf("/* Focused playback-bar layout"));

  assert.match(focused, /grid-template-columns: max-content minmax\(0, 1fr\) minmax\(300px, 34%\)/);
  assert.doesNotMatch(focused, /grid-template-columns:[^;]*360px/);
  assert.match(focused, /\.waveform \{ min-width: 0/);
  assert.match(focused, /\.waveform > i \{[\s\S]*flex: 1 1 0;[\s\S]*max-width: none;/);
  assert.match(focused, /\.track-controls b \{ justify-self: end; white-space: nowrap;/);
});

test("smaller playback layouts retain waveform, levels, and right-aligned duration", async () => {
  const css = await readFile(new URL("app/globals.css", root), "utf8");
  const focused = css.slice(css.indexOf("/* Focused playback-bar layout"));
  const page = await readFile(new URL("app/page.tsx", root), "utf8");

  assert.match(focused, /@media \(max-width: 1180px\)[\s\S]*grid-template-columns: max-content minmax\(0, 1fr\)/);
  assert.match(focused, /@media \(max-width: 640px\)[\s\S]*"vocal-label vocal-range duration"[\s\S]*"accompaniment-label accompaniment-range duration"/);
  assert.match(page, /aria-label="Seek through audio"/);
  assert.match(page, /aria-label="Vocal level"/);
  assert.match(page, /aria-label="Accompaniment level"/);
  assert.match(page, /<b>\{formatTime\(project\.duration\)\}<\/b>/);
});

test("playback cursor remains derived from current audio time", async () => {
  const page = await readFile(new URL("app/page.tsx", root), "utf8");
  assert.match(page, /className="wave-playhead" style=\{\{ left: `\$\{Math\.min\(100, \(currentTime \/ Math\.max\(project\.duration, 1\)\) \* 100\)\}%` \}\}/);
  assert.match(page, /seekTo\(\(\(event\.clientX - bounds\.left\) \/ bounds\.width\) \* project\.duration\)/);
});
