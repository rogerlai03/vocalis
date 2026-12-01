import assert from "node:assert/strict";
import test from "node:test";

import {
  resolveVisibleMarkId,
  togglePinnedMarkId,
} from "../lib/guidance-tooltip-state.ts";

test("hover-only guidance opens and closes without stale state", () => {
  assert.equal(resolveVisibleMarkId("mark-a", null), "mark-a");
  assert.equal(resolveVisibleMarkId(null, null), null);
});

test("a pinned mark survives pointer leave and toggles closed", () => {
  const pinned = togglePinnedMarkId(null, "mark-a");
  assert.equal(resolveVisibleMarkId(null, pinned), "mark-a");
  assert.equal(togglePinnedMarkId(pinned, "mark-a"), null);
});

test("clicking another mark switches the single visible pinned tooltip", () => {
  const first = togglePinnedMarkId(null, "mark-a");
  const second = togglePinnedMarkId(first, "mark-b");
  assert.equal(second, "mark-b");
  assert.equal(resolveVisibleMarkId("mark-a", second), "mark-b");
});
