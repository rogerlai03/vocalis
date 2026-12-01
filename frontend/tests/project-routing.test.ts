import assert from "node:assert/strict";
import test from "node:test";

import {
  analysisPath,
  projectIdFromPathname,
  scrollStorageKey,
  selectedPhraseStorageKey,
} from "../lib/project-routing.ts";

test("project routes encode and restore the exact project ID", () => {
  assert.equal(analysisPath("song_demo-01"), "/analysis/song_demo-01");
  assert.equal(analysisPath("song with spaces"), "/analysis/song%20with%20spaces");
  assert.equal(projectIdFromPathname("/analysis/song_demo-01"), "song_demo-01");
  assert.equal(projectIdFromPathname("/analysis/song%20demo/"), "song demo");
});

test("root and malformed paths never select an existing project", () => {
  assert.equal(projectIdFromPathname("/"), null);
  assert.equal(projectIdFromPathname("/analysis/"), null);
  assert.equal(projectIdFromPathname("/history"), null);
  assert.equal(projectIdFromPathname("/analysis/a/extra"), null);
});

test("review selection and scroll state use project-specific session keys", () => {
  assert.equal(
    selectedPhraseStorageKey("demo"),
    "vocalis:selected-review-phrase:demo",
  );
  assert.equal(scrollStorageKey("demo"), "vocalis:project-scroll:demo");
});
