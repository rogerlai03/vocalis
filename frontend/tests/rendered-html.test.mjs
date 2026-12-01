import assert from "node:assert/strict";
import { access, readFile } from "node:fs/promises";
import test from "node:test";

const root = new URL("../", import.meta.url);

async function render() {
  const workerUrl = new URL("../dist/server/index.js", import.meta.url);
  workerUrl.searchParams.set("test", `${process.pid}-${Date.now()}`);
  const { default: worker } = await import(workerUrl.href);

  return worker.fetch(
    new Request("http://localhost/", { headers: { accept: "text/html" } }),
    { ASSETS: { fetch: async () => new Response("Not found", { status: 404 }) } },
    { waitUntil() {}, passThroughOnException() {} },
  );
}

test("starts with a fresh-song analysis instead of an existing project", async () => {
  const response = await render();
  assert.equal(response.status, 200);
  const html = await response.text();
  assert.match(html, /<title>Vocalis/);
  assert.match(html, /Upload a new song/);
  assert.match(html, /Analyse a new song/);
  assert.match(html, /Fresh analysis enabled/);
  assert.match(html, /Previous analyses/);
  assert.doesNotMatch(html, /Talking to the Moon/);
  assert.doesNotMatch(html, /Select a project/);
});

test("workflow progress circle contains only the percentage", async () => {
  const [card, css] = await Promise.all([
    readFile(new URL("components/WorkflowStatus.tsx", root), "utf8"),
    readFile(new URL("app/globals.css", root), "utf8"),
  ]);
  assert.match(card, /className="workflow-progress-summary"/);
  assert.match(card, /<span>Overall progress<\/span>/);
  assert.match(card, /className=\{`state-orb[\s\S]*<strong>\{overallProgress\}%<\/strong>/);
  assert.doesNotMatch(card, /<strong>Overall progress:/);
  assert.match(css, /\.workflow-progress-summary[^}]*min-width:/);
  assert.match(css, /\.workflow-progress-summary > span[^}]*white-space: nowrap/);
  assert.match(css, /@media \(max-width: 540px\)[\s\S]*\.workflow-status-top[^}]*grid-template-columns:/);
});

test("uses project-specific routes and separates review selection from playback", async () => {
  const [page, explorer, route] = await Promise.all([
    readFile(new URL("app/page.tsx", root), "utf8"),
    readFile(new URL("components/GuidanceExplorer.tsx", root), "utf8"),
    readFile(new URL("app/analysis/[projectId]/page.tsx", root), "utf8"),
  ]);
  assert.match(route, /export \{ default \} from "\.\.\/\.\.\/page"/);
  assert.match(page, /projectIdFromPathname\(window\.location\.pathname\)/);
  assert.match(page, /analysisPath\(upload\.project_id\)/);
  assert.match(page, /analysisPath\(projectId\)/);
  assert.match(page, /This analysis could not be found/);
  assert.match(page, /Loading your analysis/);
  assert.match(page, /activePlaybackPhrase/);
  assert.match(page, /selectedReviewPhrase/);

  const selectStart = page.indexOf("function selectGuidancePhrase");
  const playStart = page.indexOf("async function playGuidancePhrase", selectStart);
  const selectBody = page.slice(selectStart, playStart);
  const playEnd = page.indexOf("function acceptFile", playStart);
  const playBody = page.slice(playStart, playEnd);
  assert.match(selectBody, /setSelectedReviewPhrase/);
  assert.doesNotMatch(selectBody, /seekTo|togglePlayback|\.play\(|\.pause\(/);
  assert.match(playBody, /seekTo\(startTime\)/);
  assert.match(playBody, /togglePlayback/);
  assert.match(explorer, /const playing = index === activePhraseIndex/);
  assert.match(explorer, /active=\{playing\}/);
  assert.match(explorer, /selected=\{index === selectedIndex\}/);
  assert.match(explorer, /activeWordIdAtTime\(words, currentTime\)/);
  assert.doesNotMatch(explorer, /onSelectPhrase\(index, phrase\.start_time_s\)/);
});

test("refreshes versioned audio assets during processing without autoplay", async () => {
  const page = await readFile(new URL("app/page.tsx", root), "utf8");
  assert.match(page, /refreshProjectSnapshot\(workflow\.project_id\)/);
  assert.match(page, /audioSourcesKey\(project\.audio_assets\)/);
  assert.match(page, /\.current\?\.load\(\)/);
  assert.match(page, /setAudioPlaybackError\(null\)/);
  assert.match(page, /disabled=\{!audioReady\}/);
  assert.match(page, /Audio is still being prepared\./);
  assert.match(page, /project\.audio_assets\.original\.version/);
  assert.match(page, /project\.audio_assets\.vocals\.version/);
  assert.match(page, /project\.audio_assets\.accompaniment\.version/);
  assert.doesNotMatch(page, /autoPlay/);

  const sourceEffectEnd = page.indexOf("async function togglePlayback");
  const sourceEffectStart = page.lastIndexOf("useEffect(() =>", sourceEffectEnd);
  const sourceEffect = page.slice(sourceEffectStart, sourceEffectEnd);
  assert.match(sourceEffect, /\[audioSourceKey\]/);
  assert.doesNotMatch(sourceEffect, /\.play\(/);
});

test("uses an accessible real-workflow progress modal without fake timing", async () => {
  const [page, modal, progress] = await Promise.all([
    readFile(new URL("app/page.tsx", root), "utf8"),
    readFile(new URL("components/ProcessingProgressModal.tsx", root), "utf8"),
    readFile(new URL("lib/processing-progress.ts", root), "utf8"),
  ]);
  assert.match(page, /processingProgress\(workflow\)/);
  assert.match(page, /refreshStatus\(workflow\.project_id\)/);
  assert.match(page, /refreshProjectSnapshot\(workflow\.project_id\)/);
  assert.match(page, /progressSessionKey/);
  assert.match(page, /previousRecord && workflow/);
  assert.match(page, /Your draft lyrics are ready to review/);
  assert.match(page, /Your guided lyrics are ready/);
  assert.match(modal, /role="dialog"/);
  assert.match(modal, /aria-modal="true"/);
  assert.match(modal, /aria-live="polite"/);
  assert.match(modal, /previousFocus/);
  assert.match(modal, /Continue in background/);
  assert.match(modal, /CompactProcessingIndicator/);
  assert.match(modal, /Elapsed time/);
  assert.doesNotMatch(modal, /remaining|ETA|time left/i);
  assert.match(progress, /vocal_dynamics_v1/);
  assert.match(progress, /score_generation/);
  assert.match(progress, /emotion_inference/);
  assert.doesNotMatch(progress, /setTimeout|setInterval/);
  assert.doesNotMatch(page, /autoPlay/);
});

test("ships the generated MusicXML and local demo stems", async () => {
  await Promise.all([
    access(new URL("public/demo/talking-to-the-moon.musicxml", root)),
    access(new URL("public/demo/talking-to-the-moon-vocals.wav", root)),
    access(new URL("public/demo/talking-to-the-moon-accompaniment.wav", root)),
  ]);

  const page = await readFile(new URL("app/page.tsx", root), "utf8");
  assert.match(page, /OpenSheetMusicDisplay/);
  assert.match(page, /function MusicXmlScore/);
  assert.doesNotMatch(page, /renderer\.cursor/);
  assert.doesNotMatch(page, /Follow playback/);
  assert.doesNotMatch(page, /navigationUrl/);
  assert.doesNotMatch(page, /onScoreSeek/);
  const scoreStart = page.indexOf("function MusicXmlScore");
  const scoreEnd = page.indexOf("function MiniMark", scoreStart);
  const staticScore = page.slice(scoreStart, scoreEnd);
  assert.doesNotMatch(staticScore, /onClick/);
  assert.doesNotMatch(staticScore, /currentTime/);
  assert.doesNotMatch(staticScore, /scrollIntoView/);
  assert.match(page, /togglePlayback/);
  assert.match(page, /key=\{project\.assets\.musicxml/);
  assert.match(page, /Updating lead vocal score/);
  assert.match(page, /Download music sheet/);
  assert.match(page, /Editable score for MuseScore and other notation applications/);
  assert.match(page, />\.musicxml</);
  assert.match(page, /Other downloads/);
  assert.match(page, /Note and timing data for music software/);
  assert.doesNotMatch(page, /Export MusicXML/);
  assert.ok(
    page.indexOf("Download music sheet") < page.indexOf("Download MIDI"),
    "Music-sheet download must appear before MIDI",
  );
  assert.match(page, /GuidanceExplorer/);
  assert.match(page, /selectGuidancePhrase/);
  assert.match(page, /seekTo\(startTime\)/);
  assert.match(page, /phraseAtPlaybackTime/);
  assert.doesNotMatch(page, /const scoreNotes = \[/);
  assert.doesNotMatch(page, /available\[0\]\.project_id/);
  assert.match(page, /useState<AppView>\("new_analysis"\)/);

  const confirmationStart = page.indexOf("async function confirmCurrentLyrics");
  const confirmationEnd = page.indexOf("async function generateGuidance");
  const confirmationFlow = page.slice(confirmationStart, confirmationEnd);
  assert.match(confirmationFlow, /loadProject\(workflow\.project_id\)/);
});

test("ships lyric-centred guidance with inline marks and lazy evidence", async () => {
  const [page, workflow, explorer, evidence, editor] = await Promise.all([
    readFile(new URL("app/page.tsx", root), "utf8"),
    readFile(new URL("components/WorkflowStatus.tsx", root), "utf8"),
    readFile(new URL("components/GuidanceExplorer.tsx", root), "utf8"),
    readFile(new URL("components/GuidanceEvidencePanel.tsx", root), "utf8"),
    readFile(new URL("components/GuidanceEditor.tsx", root), "utf8"),
  ]);

  assert.match(workflow, /Open guided lyrics/);
  assert.doesNotMatch(workflow, /Stage 6C\.2/);
  assert.match(page, /getProjectAnalysis/);
  assert.match(page, /guidancePlaybackReady/);
  assert.match(page, /<GuidanceExplorer\s+key=\{project\.project_id\}/s);
  assert.match(explorer, /GUIDED LYRICS/);
  assert.match(explorer, /guided-lyric-copy/);
  assert.match(explorer, /karaoke-word/);
  assert.match(explorer, /GuidanceMark/);
  assert.match(explorer, /role="tooltip"/);
  assert.match(explorer, /createPortal/);
  assert.match(explorer, /placeTooltip/);
  assert.match(explorer, /onPointerEnter/);
  assert.match(explorer, /transientMarkId/);
  assert.match(explorer, /pinnedMarkId/);
  assert.match(explorer, /availableMarkIds\.has\(requestedOpenMarkId\)/);
  assert.match(explorer, /closeOnOutsidePointer/);
  assert.match(explorer, /closeOnEscape/);
  assert.match(explorer, /onPointerEnter=\{openTransiently\}/);
  assert.match(explorer, /onPointerLeave=\{closeTransiently\}/);
  assert.match(explorer, /onFocus/);
  assert.match(explorer, /what_to_do/);
  assert.match(explorer, /where_to_apply/);
  assert.match(explorer, /why_it_fits/);
  assert.match(explorer, /secondary-guidance-panel/);
  assert.match(explorer, /Quick practice/);
  assert.doesNotMatch(explorer, />Confidence</);
  assert.doesNotMatch(explorer, /Emotion unclear/);
  assert.doesNotMatch(explorer, /The NLP result suggests/);
  assert.doesNotMatch(explorer, /Phrase timing supports/);
  assert.doesNotMatch(explorer, /confidence_score/);
  assert.doesNotMatch(explorer, /probabilities/);
  assert.doesNotMatch(explorer, /musical_feasibility_score/);
  assert.doesNotMatch(explorer, />Imagine</);
  assert.doesNotMatch(explorer, />In simple words</);
  assert.doesNotMatch(explorer, />Emotional direction</);
  assert.doesNotMatch(explorer, /Evidence is limited, so this phrase/);
  assert.doesNotMatch(explorer, /This result is provisional because/);
  assert.match(explorer, /Play from here/);
  assert.match(evidence, /Why did the system choose this\?/);
  assert.doesNotMatch(page, /<h3>Technique map<\/h3>/);
  assert.match(page, /results-grid score-only/);
  assert.match(explorer, /Edit guidance/);
  assert.match(explorer, /AI-generated guidance may contain mistakes/);
  assert.equal(explorer.split("AI-generated guidance may contain mistakes").length - 1, 1);
  assert.match(explorer, /onEditWord/);
  assert.match(explorer, /event\.shiftKey/);
  assert.match(explorer, /Annotate this line/);
  assert.match(editor, /Restore AI suggestion/);
  assert.match(editor, /Hide mark/);
  assert.match(editor, /Delete teacher note/);
  assert.match(editor, /Manual register choice/);

  const lineStart = explorer.indexOf("function LyricLine");
  const secondaryStart = explorer.indexOf("function SecondaryGuidance", lineStart);
  const lineBody = explorer.slice(lineStart, secondaryStart);
  assert.match(lineBody, /onClick=\{onSelect\}/);
  assert.doesNotMatch(lineBody, /seekTo|togglePlayback|\.play\(/);
  const playButtonStart = lineBody.indexOf("className=\"lyric-play-from-here\"");
  assert.ok(playButtonStart > -1);
  assert.match(lineBody.slice(playButtonStart), /onPlay\(\)/);

  const toggleStart = evidence.indexOf("async function toggle");
  const renderStart = evidence.indexOf("return (", toggleStart);
  const toggleBody = evidence.slice(toggleStart, renderStart);
  assert.match(toggleBody, /getPhraseEvidence/);
  assert.doesNotMatch(evidence.slice(0, toggleStart), /getPhraseEvidence\(projectId/);
});

test("shows one actionable AI transcript notice until lyrics are confirmed", async () => {
  const review = await readFile(new URL("components/LyricsReview.tsx", root), "utf8");
  const notice = "AI-generated lyrics may contain mistakes. Please review and correct the transcription before confirming.";
  assert.equal(review.split(notice).length - 1, 1);
  assert.match(review, /reviewStatus !== "confirmed"/);
  assert.doesNotMatch(review, /AI may be wrong/);
});

test("keeps stored projects behind an explicit Previous analyses view", async () => {
  const [page, history] = await Promise.all([
    readFile(new URL("app/page.tsx", root), "utf8"),
    readFile(new URL("components/PreviousAnalyses.tsx", root), "utf8"),
  ]);

  assert.match(history, /Previous analyses/);
  assert.match(history, /Open result/);
  assert.match(history, /Delete/);
  assert.match(page, /window\.confirm/);
  assert.match(page, /setView\("history"\)/);
  assert.doesNotMatch(page, /ProjectSelector/);
});
