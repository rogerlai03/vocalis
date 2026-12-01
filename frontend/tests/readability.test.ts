import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);

async function source(path: string) {
  return readFile(new URL(path, root), "utf8");
}

test("defines and applies the shared learner readability scale", async () => {
  const css = await source("app/globals.css");
  for (const token of [
    "--type-body: 16px",
    "--type-secondary: 14px",
    "--type-label: 13px",
    "--type-button: 15px",
    "--type-field: 16px",
    "--type-lyric:",
    "--type-tooltip: 15px",
    "--type-tooltip-heading: 18px",
    "--size-guidance-mark: 34px",
    "--control-height: 44px",
  ]) assert.match(css, new RegExp(token.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")));

  assert.match(css, /body \{[^}]*var\(--type-body\)/s);
  assert.match(css, /\.guided-lyric-copy \{[^}]*font-size: var\(--type-lyric\)/s);
  assert.match(css, /\.lyric-play-from-here,[\s\S]*min-height: var\(--control-height\)/);
  assert.match(css, /\.guidance-tooltip-overlay \{[^}]*font-size: var\(--type-tooltip\)/s);
  assert.match(css, /\.guidance-tooltip-overlay b \{[^}]*var\(--type-tooltip-heading\)/s);
});

test("keeps the lyric workspace wide and the manual editor readable", async () => {
  const css = await source("app/globals.css");
  assert.match(css, /\.guided-lyrics-workspace \{ grid-template-columns: minmax\(0, 1fr\)/);
  assert.match(css, /\.guided-lyrics-workspace\.editing \{ grid-template-columns: minmax\(520px, 1fr\) minmax\(380px, \.68fr\)/);
  assert.match(css, /@media \(max-width: 1450px\)[\s\S]*\.guided-lyrics-workspace\.editing \{ grid-template-columns: 1fr/);
  assert.match(css, /\.guidance-edit-panel textarea \{ min-height: 150px/);
  assert.match(css, /\.guidance-edit-panel label small \{[^}]*font-size: 13px/s);
});

test("provides responsive, overflow-safe and accessible presentation", async () => {
  const css = await source("app/globals.css");
  assert.match(css, /guided-lyric-copy,[\s\S]*min-width: 0/);
  assert.match(css, /overflow-wrap: anywhere/);
  assert.match(css, /@media \(max-width: 760px\)[\s\S]*grid-template-columns: 58px minmax\(0, 1fr\)/);
  assert.match(css, /@media \(max-width: 480px\)[\s\S]*font-size: 24px/);
  assert.match(css, /textarea:focus-visible, summary:focus-visible/);
  assert.match(css, /@media \(prefers-reduced-motion: reduce\)[\s\S]*animation-duration: \.01ms !important/);
});

test("readability pass preserves lyric selection and explicit playback behavior", async () => {
  const explorer = await source("components/GuidanceExplorer.tsx");
  const lineStart = explorer.indexOf("function LyricLine");
  const secondaryStart = explorer.indexOf("function SecondaryGuidance", lineStart);
  const line = explorer.slice(lineStart, secondaryStart);
  assert.match(line, /onClick=\{onSelect\}/);
  assert.doesNotMatch(line, /seekTo|togglePlayback|\.play\(/);
  assert.match(line, /className="lyric-play-from-here"[\s\S]*onPlay\(\)/);
  assert.match(explorer, /secondary-guidance-panel/);
  assert.match(explorer, /GuidanceEditor/);
  assert.match(explorer, /createPortal/);
});
