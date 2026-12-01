import assert from "node:assert/strict";
import test from "node:test";

import { placeTooltip } from "../lib/tooltip-position.ts";

const tooltip = { width: 360, height: 180 };
const viewport = { width: 1000, height: 700 };

test("tooltip stays inside left and right viewport edges", () => {
  const left = placeTooltip(
    { top: 300, bottom: 327, left: 2, right: 29, width: 27, height: 27 },
    tooltip,
    viewport,
  );
  const right = placeTooltip(
    { top: 300, bottom: 327, left: 971, right: 998, width: 27, height: 27 },
    tooltip,
    viewport,
  );
  assert.equal(left.left, 12);
  assert.equal(right.left, 628);
});

test("tooltip flips below a top-edge mark and above a bottom-edge mark", () => {
  const top = placeTooltip(
    { top: 4, bottom: 31, left: 400, right: 427, width: 27, height: 27 },
    tooltip,
    viewport,
  );
  const bottom = placeTooltip(
    { top: 665, bottom: 692, left: 400, right: 427, width: 27, height: 27 },
    tooltip,
    viewport,
  );
  assert.equal(top.placement, "below");
  assert.ok(top.top >= 12);
  assert.equal(bottom.placement, "above");
  assert.ok(bottom.top + tooltip.height <= viewport.height - 12);
});
