import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const pagePath = new URL("../app/page.tsx", import.meta.url);
const cssPath = new URL("../app/globals.css", import.meta.url);

test("project workspace has no left navigation rail or account avatar", async () => {
  const page = await readFile(pagePath, "utf8");
  assert.doesNotMatch(page, /className="side-rail"/);
  assert.doesNotMatch(page, /className="avatar"/);
  assert.doesNotMatch(page, />LZ</);
  assert.doesNotMatch(page, /aria-label="Model lab"/);
  assert.doesNotMatch(page, /aria-label="Evaluation"/);
});

test("workspace expands into the removed rail column", async () => {
  const css = await readFile(cssPath, "utf8");
  assert.match(
    css,
    /\.app-shell\s*\{[^}]*grid-template-columns:\s*minmax\(0,\s*1fr\)/s,
  );
  assert.doesNotMatch(css, /\.side-rail\s*\{/);
  assert.doesNotMatch(css, /\.avatar\s*\{/);
});
