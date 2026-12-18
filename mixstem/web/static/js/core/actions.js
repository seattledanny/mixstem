/**
 * Every state transition the UI can cause, in one place.
 *
 * Screens render; actions mutate. Keeping the two apart is what lets the same
 * plan drive QUICK, TUNE and ARRANGE without three copies of "what happens when
 * a bar count changes".
 */

import { api, ApiError, analysisIdFor } from './api.js';
import { getState, set, clearTrack, defaultTemplateName, renderOptions, previewReady } from './store.js';
import { pollJob, queuePoller } from './jobs.js';
import { debounce } from './dom.js';
import { deriveTimeline } from '../components/timeline.js';
import { toast, toastError } from '../components/toast.js';
import * as audio from './audio.js';

let analyzePoller = null;

/* ─── Chrome ─────────────────────────────────────────────────────────────── */

export function setView(view) {
  if (getState().view === view) return;
  audio.stop();
  set({ view });
}

export function setTier(tier) {
  if (getState().tier === tier) return;
  set({ tier });
}

/** Collapse / expand the Craft Bar's tune drawer. */
export function toggleCraftTune() {
  set({ craftTuneOpen: !getState().craftTuneOpen });
}

/* ─── Timeline playback ──────────────────────────────────────────────────── */

/** Seconds per bar from the beatgrid, with a safe fallback. */
function secondsPerBar(beatgrid) {
  if (!beatgrid) return 0;
  if (beatgrid.seconds_per_bar) return beatgrid.seconds_per_bar;
  const bpm = beatgrid.bpm || 0;
  return bpm ? (60 / bpm) * (beatgrid.beats_per_bar || 4) : 0;
}

/**
 * Where in the SOURCE file a block's audio comes from, in seconds.
 * Source blocks carry `src_start_bar`; a generated drum loop carries the bar it
 * loops from. A pure generated block with neither plays from the top.
 */
export function blockSourceStartSec(block, beatgrid) {
  const bar = block?.src_start_bar ?? block?.loop_from?.start_bar ?? 0;
  return bar * secondsPerBar(beatgrid);
}

/**
 * Audition a block: stream the source file and play the region this block was
 * lifted from, for the block's own length. Instant (range-served), and honest —
 * within a block the source and the edit are the same audio, so the playhead
 * tracks exactly. Clicking the playing block again stops it.
 */
export async function playFromBlock(index) {
  const state = getState();
  const tl = state.timeline;
  if (!tl?.blocks) return;
  const block = tl.blocks[index];
  if (!block) return;

  const token = `block:${index}`;
  if (audio.playingToken() === token) { audio.stop(); set({ playingBlock: null }); return; }

  // With a rendered preview in hand, audition the ACTUAL edit (re-drum and all) from
  // this block's OUTPUT position, playing on to the end so the seams are audible.
  // Otherwise fall back to auditioning the SOURCE region the block was lifted from.
  let src, startSec, endSec;
  if (previewReady()) {
    const spb = tl.seconds_per_bar || 0;
    startSec = (block.start_bar || 0) * spb;
    endSec = null;                              // play through to the end of the edit
    src = state.previewUrl;
  } else {
    const beatgrid = state.analysis?.beatgrid;
    if (!beatgrid || !state.trackPath) return;
    const spb = secondsPerBar(beatgrid);
    startSec = blockSourceStartSec(block, beatgrid);
    endSec = startSec + Math.max(1, block.span_bars || 4) * spb;
    src = api.audioUrl(state.trackPath);
  }

  // Play also selects, so the block inspector reflects what's sounding. Set
  // (not toggle) so re-clicking to stop doesn't also deselect.
  set({ playingBlock: index, selectedBlock: index });
  try {
    await audio.playRange(token, { src, startSec, endSec });
  } catch (err) {
    set({ playingBlock: null });
    toastError(friendly(err, 'That section would not play.'));
  }
}

/**
 * Render the current edit — template, bars AND re-drum — to a throwaway preview,
 * then start it playing. Once ready, clicking any timeline block auditions the
 * rendered edit from that section (see playFromBlock). The first preview of a track
 * pays the stem-separation cost; later ones reuse the kept stems and are quick.
 */
export async function previewEdit() {
  const state = getState();
  if (!state.trackPath || !state.plan || state.previewPending) return;

  audio.stop();
  set({ previewPending: true, previewStale: false, playingBlock: null });
  try {
    const { job_id } = await api.render({
      path: state.trackPath,
      template_name: state.templateName,
      overrides: state.overrides,
      plan: state.plan || null,
      preview: true,
      ...renderOptions(),
    });
    if (!job_id) throw new Error('preview render was not queued');
    set({ previewJobId: job_id });

    pollJob(job_id, null, (job) => {
      // A newer preview was started meanwhile — ignore this stale completion.
      if (getState().previewJobId !== job_id) return;
      set({ previewPending: false });
      const outPath = job?.result?.output_path;
      if (job?.state === 'done' && outPath) {
        set({ previewUrl: api.audioUrl(outPath), previewStale: false });
        toast('Preview ready — click a section to hear it');
        playFromBlock(getState().selectedBlock ?? 0);
      } else {
        toastError(job?.error || 'The preview could not be rendered.');
      }
    });
  } catch (err) {
    set({ previewPending: false });
    toastError(friendly(err, 'The preview could not be started.'));
  }
}

/** Mark any existing preview out of date — the edit changed under it. */
export function invalidatePreview() {
  if (getState().previewUrl && !getState().previewStale) set({ previewStale: true });
}

/** Transport play/pause: resume/pause the current audition, else start at block 0. */
export async function togglePlayback() {
  const token = audio.playingToken();
  if (token) {
    if (audio.isPaused()) { await audio.resume(); } else { audio.pause(); }
    set({});                                        // repaint the transport button
    return;
  }
  await playFromBlock(0);
}

/** Restart the current (or first) block from its top. */
export async function restartPlayback() {
  const index = getState().playingBlock ?? 0;
  audio.stop();
  await playFromBlock(index);
}

/* ─── Loading a record ───────────────────────────────────────────────────── */

/**
 * Take a filesystem path all the way to a ready-to-render plan.
 *
 * Everything downstream keys off `trackPath` — ARCHITECTURE §3: the path is the
 * canonical identifier across the whole Groovix suite.
 */
export async function loadTrackPath(path) {
  if (!path) return;
  analyzePoller?.stop();
  audio.stop();

  set({
    phase: 'loading',
    phaseMessage: 'Reading the file…',
    editError: null,
    trackPath: path,
    track: { path, filename: path.split(/[\\/]/).pop(), title: null, artist: null, duration_sec: 0 },
    analysis: null,
    analyzeJob: null,
    analyzeJobId: null,
    plan: null,
    timeline: null,
    splices: null,
    planWarnings: [],
    planError: null,
    selectedBlock: null,
    dismissed: new Set(),
    view: 'edit',
  });

  try {
    const result = await api.analyze(path);
    const jobId = result?.job_id || result?.id;
    if (!jobId) throw new ApiError('The engine accepted the track but returned no job.', { status: 200 });
    set({ phase: 'analysing', analyzeJobId: jobId, phaseMessage: 'Queued' });

    analyzePoller = pollJob(
      jobId,
      (job) => set({ analyzeJob: job, phaseMessage: job.message || '' }),
      (job) => finishAnalysis(job, path),
    );
    queuePoller.refresh();
  } catch (err) {
    set({ phase: 'error', editError: friendly(err, 'MixStem could not start on that file.') });
  }
}

async function finishAnalysis(job, path) {
  if (job.state === 'failed') {
    set({ phase: 'error', editError: job.error || 'Analysis failed.' });
    return;
  }
  try {
    // The runner may inline the analysis on the job; otherwise ask for it.
    const analysis = job.analysis || await api.analysis(path);
    if (!analysis?.beatgrid) throw new ApiError('Analysis came back without a beatgrid.', { status: 200 });
    set({
      analysis,
      track: analysis.track || getState().track,
      phase: 'ready',
      phaseMessage: '',
      // Land straight in ARRANGE: the preset strip lives at its top, so picking a
      // shape and seeing the timeline redraw happen on one screen (design note,
      // 2026-07-27). QUICK/TUNE are still reachable from the segmented control.
      tier: 'arrange',
    });
    await requestPlan();
  } catch (err) {
    set({ phase: 'error', editError: friendly(err, 'The analysis finished but could not be read.') });
  }
}

export function unloadTrack() {
  analyzePoller?.stop();
  analyzePoller = null;
  stopStemsPoll();
  audio.stop();
  // Reclaim the session stems this track kept for the builder. Fire-and-forget:
  // a failed cleanup must never block unloading, and the engine also clears on
  // its own track-unload path (this is the belt to that suspenders).
  const path = getState().trackPath;
  if (path) api.stemsClear(path).catch(() => {});
  clearTrack();
}

/* ─── Planning ───────────────────────────────────────────────────────────── */

let planRequestId = 0;

/**
 * Rebuild the arrangement plan for the current template + overrides.
 *
 * Guarded by a monotonic request id: a slow re-plan for "16 bars" must not land
 * after a fast one for "32" and put the timeline back.
 */
export async function requestPlan() {
  const state = getState();
  if (!state.trackPath || !state.analysis) return;

  const id = ++planRequestId;
  set({ planPending: true, planError: null });

  try {
    const data = await api.plan({
      path: state.trackPath,
      template_name: state.templateName,
      overrides: state.overrides,
    });
    if (id !== planRequestId) return;                  // superseded

    const plan = data?.plan || data;
    if (!plan?.blocks?.length) throw new ApiError('The plan came back with no blocks.', { status: 200 });

    set({
      plan,
      timeline: data?.timeline || deriveTimeline(plan),
      splices: Array.isArray(data?.splices) ? data.splices : null,
      planWarnings: data?.warnings || [],
      planPending: false,
      planError: null,
      // The arrangement moved — any rendered preview no longer matches it.
      previewStale: getState().previewUrl ? true : getState().previewStale,
    });
  } catch (err) {
    if (id !== planRequestId) return;
    set({
      planPending: false,
      planError: err instanceof ApiError && err.isMissing
        ? 'Arrangement planning is not available in this build.'
        : friendly(err, 'The arrangement could not be built.'),
    });
  }
}

const requestPlanSoon = debounce(requestPlan, 320);

export function setTemplate(name) {
  const state = getState();
  if (state.templateName === name && !Object.keys(state.overrides).length) return;
  // Picking a preset is a fresh start: the point of QUICK is one click, not one
  // click plus whatever you left behind in TUNE.
  set({ templateName: name, overrides: {}, selectedBlock: null });
  requestPlan();
}

/** Set one TUNE parameter. Unknown keys are the builder's problem to ignore. */
export function setOverride(key, value) {
  const state = getState();
  if (state.overrides[key] === value) return;
  set({ overrides: { ...state.overrides, [key]: value } });
  requestPlanSoon();
}

export function resetOverrides() {
  if (!Object.keys(getState().overrides).length) return;
  set({ overrides: {}, selectedBlock: null });
  requestPlan();
}

/**
 * Set a render-time option (`loopVariation` | `crossfadeMs`).
 *
 * These do not change the arrangement, only how it is stitched, so they never
 * trigger a re-plan — a slider drag must not queue arrangement builds.
 */
export function setRenderOption(key, value) {
  if (getState()[key] === value) return;
  set({ [key]: value, previewStale: getState().previewUrl ? true : getState().previewStale });
}

export function selectBlock(index) {
  set({ selectedBlock: getState().selectedBlock === index ? null : index });
}

/* ─── Warnings ───────────────────────────────────────────────────────────── */

export function dismissWarning(warning) {
  const state = getState();
  const dismissed = new Set(state.dismissed);
  dismissed.add(`${warning.code}|${warning.message}`);
  set({ dismissed });
}

/**
 * Act on a banner's offered fallback.
 *
 * `per_section_grids` sends `grid_mode: "per_section"` as an override — the
 * builder is contractually required to ignore override keys it doesn't know,
 * so an engine without per-section grids degrades to "nothing changed" rather
 * than a 500.
 */
export function applyWarningAction(actionId, warning) {
  if (actionId === 'per_section_grids') {
    setOverride('grid_mode', 'per_section');
    dismissWarning(warning);
    toast('Rebuilding with per-section grids');
    return;
  }
  if (actionId === 'skip') {
    unloadTrack();
    return;
  }
  if (actionId === 'reanalyse') {
    const path = getState().trackPath;
    if (path) loadTrackPath(path);
  }
}

/* ─── Rendering ──────────────────────────────────────────────────────────── */

export async function startRender() {
  const state = getState();
  if (!state.trackPath) return;

  try {
    const result = await api.render({
      path: state.trackPath,
      template_name: state.templateName,
      overrides: state.overrides,
      plan: state.plan || null,
      ...renderOptions(),
    });
    const jobId = result?.job_id || result?.id;
    toast(jobId ? 'Queued for render' : 'Render started');
    if (jobId) set({ selectedJobId: jobId });
    setView('queue');
    queuePoller.refresh();
  } catch (err) {
    toastError(friendly(err, 'The render could not be queued.'));
  }
}

export async function previewIntro() {
  const state = getState();
  if (!state.trackPath) return;
  const token = 'preview:intro';
  if (audio.playingToken() === token) { audio.stop(); return; }
  try {
    const source = await api.previewIntro({
      path: state.trackPath,
      template_name: state.templateName,
      overrides: state.overrides,
      ...renderOptions(),
    });
    await audio.play(token, source);
  } catch (err) {
    toastError(friendly(err, 'The intro preview is not available.'));
  }
}

export async function revealOutput(path) {
  try {
    await api.reveal(path);
  } catch (err) {
    toastError(friendly(err, 'Could not open that in Finder.'));
  }
}

export async function cancelJob(id) {
  try {
    await api.cancelJob(id);
    queuePoller.refresh();
  } catch (err) {
    toastError(friendly(err, 'That job could not be cancelled.'));
  }
}

/* ─── Custom Section Builder ─────────────────────────────────────────────────
 * The slide-in panel on ARRANGE. It edits the store's `sectionSpec` (a
 * CustomSectionSpec.to_dict() shape), previews it, and drops the resulting block
 * into the timeline. Stems are kept for the session server-side, so auditioning
 * layers is instant once the six-stem separation has run once.
 * ──────────────────────────────────────────────────────────────────────────── */

const SECTION_SRC_TOKEN = 'section:src';
const SECTION_PREVIEW_TOKEN = 'section:preview';
let stemsPollTimer = null;

/** A fresh working spec: full band kept, other muted, nothing pitched. */
function defaultSectionSpec() {
  const layer = (on) => ({ on, level_db: 0, pitch_st: 0 });
  return {
    name: 'Chorus',
    length_bars: 8,
    src_start_bar: 0,
    source_label: null,
    section_pitch_st: 0,
    layers: {
      drums: layer(true),
      bass: layer(true),
      other: layer(false),
      vocals: layer(true),
      guitar: layer(true),
      piano: layer(true),
    },
  };
}

/** Merge a per-stem patch ({stem:{…}}) onto the existing layer map immutably. */
function mergeLayers(base, patch) {
  const out = { ...(base || {}) };
  for (const [stem, p] of Object.entries(patch)) {
    out[stem] = { ...(out[stem] || { on: false, level_db: 0, pitch_st: 0 }), ...p };
  }
  return out;
}

/**
 * Open the builder beside the timeline, inserting at `atIndex` (default: the end
 * of the arrangement). Kicks off the source scan + stem-status poll.
 */
export function openSectionBuilder(atIndex = null) {
  const state = getState();
  if (!state.timeline) return;
  const at = atIndex == null ? (state.timeline.blocks?.length ?? 0) : atIndex;
  set({
    sectionPanelOpen: true,
    sectionInsertAt: at,
    sectionSpec: state.sectionSpec || defaultSectionSpec(),
    sectionPreview: null,
    sectionError: null,
  });
  loadSectionSources();
  refreshStemsStatus();
  startStemsPoll();
}

export function closeSectionBuilder() {
  stopStemsPoll();
  if (audio.playingToken() === SECTION_PREVIEW_TOKEN || audio.playingToken() === SECTION_SRC_TOKEN) {
    audio.stop();
  }
  set({ sectionPanelOpen: false, sectionPreview: null, sectionError: null });
}

/** Patch the working spec (top-level fields; `layers` is deep-merged). */
export function updateSectionSpec(patch) {
  const spec = getState().sectionSpec || defaultSectionSpec();
  const next = { ...spec, ...patch };
  if (patch.layers) next.layers = mergeLayers(spec.layers, patch.layers);
  // Any edit invalidates a rendered preview — it no longer matches the spec.
  set({ sectionSpec: next, sectionPreview: null });
}

/** Patch a single stem layer. */
export function updateLayer(stem, patch) {
  updateSectionSpec({ layers: { [stem]: patch } });
}

export function resetSectionSpec() {
  if (audio.playingToken() === SECTION_PREVIEW_TOKEN) audio.stop();
  set({ sectionSpec: defaultSectionSpec(), sectionPreview: null, sectionError: null });
}

/* ─── Re-drum (step-sequencer panel) ─────────────────────────────────────── */

/** The instrument rows the grid shows, in display order. `eight08` renders as "808". */
export const REDRUM_ROWS = ['kick', 'snare', 'clap', 'hat', 'eight08'];
const REDRUM_STEPS = 16;
/** Velocity a step toggles on to. Binary on/off keeps the grid quick to read/program. */
const REDRUM_ON = 110;

function blankRedrum() {
  const pattern = {};
  for (const row of REDRUM_ROWS) pattern[row] = new Array(REDRUM_STEPS).fill(0);
  return {
    pattern,
    kit: '808',
    mode: 'layer',
    targets: [],          // empty = every block
    steps_per_bar: REDRUM_STEPS,
    level_db: 0,
  };
}

/** The working spec, creating a blank one on first touch. */
function ensureRedrum() {
  const spec = getState().redrum[0];
  return spec ? spec : blankRedrum();
}

function commitRedrum(spec) {
  // Any re-drum edit invalidates a rendered preview — it no longer reflects the beat.
  set({ redrum: [spec], previewStale: getState().previewUrl ? true : getState().previewStale });
}

export function toggleRedrumPanel() {
  const open = !getState().redrumOpen;
  // Opening an empty panel seeds a blank spec so the grid has something to draw.
  const patch = { redrumOpen: open };
  if (open && !getState().redrum.length) patch.redrum = [blankRedrum()];
  set(patch);
}

/** Toggle one step cell on/off. */
export function redrumToggleStep(row, index) {
  const spec = ensureRedrum();
  const pattern = { ...spec.pattern };
  const steps = (pattern[row] || new Array(REDRUM_STEPS).fill(0)).slice();
  steps[index] = steps[index] > 0 ? 0 : REDRUM_ON;
  pattern[row] = steps;
  commitRedrum({ ...spec, pattern });
}

/** Patch kit / mode / level_db / steps_per_bar. */
export function redrumPatch(patch) {
  commitRedrum({ ...ensureRedrum(), ...patch });
}

/** Add or remove a block name from the target list (empty list = all blocks). */
export function redrumToggleTarget(name) {
  const spec = ensureRedrum();
  const targets = spec.targets.includes(name)
    ? spec.targets.filter((t) => t !== name)
    : [...spec.targets, name];
  commitRedrum({ ...spec, targets });
}

/** Clear every hit but keep the kit/mode/target choices. */
export function redrumClearGrid() {
  const spec = ensureRedrum();
  const pattern = {};
  for (const row of REDRUM_ROWS) pattern[row] = new Array(REDRUM_STEPS).fill(0);
  commitRedrum({ ...spec, pattern });
}

/** Load one of a few starter grooves into the current kit/mode/targets. */
export function redrumLoadPreset(name) {
  const spec = ensureRedrum();
  const on = REDRUM_ON;
  const zero = () => new Array(REDRUM_STEPS).fill(0);
  const pattern = {};
  for (const row of REDRUM_ROWS) pattern[row] = zero();
  if (name === 'four_on_floor') {
    pattern.kick = pattern.kick.map((_, i) => (i % 4 === 0 ? on : 0));
    pattern.hat = pattern.hat.map((_, i) => (i % 2 === 0 ? 80 : 0));
    pattern.clap = pattern.clap.map((_, i) => (i === 4 || i === 12 ? on : 0));
  } else if (name === 'boom_bap') {
    pattern.kick = pattern.kick.map((_, i) => (i === 0 || i === 10 ? on : 0));
    pattern.snare = pattern.snare.map((_, i) => (i === 4 || i === 12 ? on : 0));
    pattern.hat = pattern.hat.map((_, i) => (i % 2 === 0 ? 70 : 0));
  } else if (name === 'trap') {
    pattern.kick = pattern.kick.map((_, i) => (i === 0 || i === 6 || i === 10 ? on : 0));
    pattern.snare = pattern.snare.map((_, i) => (i === 8 ? on : 0));
    pattern.hat = pattern.hat.map(() => 60);
    pattern.eight08 = pattern.eight08.map((_, i) => (i === 0 || i === 10 ? on : 0));
  }
  commitRedrum({ ...spec, pattern });
}

/* ─── Beat lock (spacebar tap-tempo) ─────────────────────────────────────── */

/** The <audio> token the tap-along uses — the raw source track, range-served. */
const TAP_TOKEN = 'redrum:tap';

/**
 * Live BPM from the taps so far, or null with < 2 taps. Median of intervals —
 * robust to one late/early tap the way the backend's own fit is (it re-derives
 * authoritatively on Apply; this is just the running read-out).
 */
export function tapBpm(taps = getState().tapSession?.taps || []) {
  if (!taps || taps.length < 2) return null;
  const gaps = [];
  for (let i = 1; i < taps.length; i += 1) gaps.push(taps[i] - taps[i - 1]);
  gaps.sort((a, b) => a - b);
  const mid = gaps[Math.floor(gaps.length / 2)];
  return mid > 0 ? 60 / mid : null;
}

/** Start tapping: play the source track so the DJ can tap the space bar on its beat. */
export async function startTapAlong() {
  const state = getState();
  if (!state.trackPath) return;
  try {
    await audio.play(TAP_TOKEN, { src: api.audioUrl(state.trackPath) });
  } catch (err) {
    toastError(friendly(err, 'Could not play the track to tap against.'));
    return;
  }
  set({ tapSession: { taps: [] } });
}

/** Record one space-bar tap at the current playback position. */
export function recordTap() {
  const session = getState().tapSession;
  if (!session) return;
  const t = audio.currentTime();
  set({ tapSession: { taps: [...session.taps, t] } });
}

/** Throw away the taps but keep tapping (the track keeps playing). */
export function resetTaps() {
  if (getState().tapSession) set({ tapSession: { taps: [] } });
}

/** Abandon the tap session and stop the track. */
export function cancelTapAlong() {
  if (audio.playingToken() === TAP_TOKEN) audio.stop();
  set({ tapSession: null });
}

/**
 * Lock the DJ's taps as the beatgrid: POST them, then fold the returned grid +
 * rebuilt plan back into state so the ruler and timeline redraw against it.
 */
export async function applyTaps() {
  const state = getState();
  const taps = state.tapSession?.taps || [];
  if (taps.length < 2) {
    toastError('Tap at least two beats on the downbeat, then lock.');
    return;
  }
  const analysisId = analysisIdFor(state.trackPath);
  if (!analysisId) {
    toastError('This track needs to finish analysing before its grid can be locked.');
    return;
  }
  try {
    const data = await api.beatgridManual({
      analysis_id: analysisId,
      taps,
      downbeat_index: 0,             // the first tap is beat 1 of the bar
      template: state.templateName,
      overrides: state.overrides,
    });
    const plan = data?.plan || (data?.blocks ? data : null);
    const beatgrid = data?.beatgrid || null;
    const prev = getState();
    set({
      analysis: beatgrid ? { ...prev.analysis, beatgrid } : prev.analysis,
      plan: plan?.blocks?.length ? plan : prev.plan,
      timeline: plan?.blocks?.length ? (data?.timeline || deriveTimeline(plan)) : prev.timeline,
      splices: Array.isArray(data?.splices) ? data.splices : prev.splices,
      tapSession: null,
      previewStale: prev.previewUrl ? true : prev.previewStale,
    });
    if (audio.playingToken() === TAP_TOKEN) audio.stop();
    toast(beatgrid ? `Grid locked · ${beatgrid.bpm.toFixed(1)} BPM` : 'Grid locked');
  } catch (err) {
    toastError(friendly(err, 'Could not lock the grid from those taps.'));
  }
}

/** Load detected source regions for the navigator. Degrades to an empty list. */
export async function loadSectionSources() {
  const path = getState().trackPath;
  if (!path) return;
  set({ sectionSourcesLoading: true, sectionSourcesError: null });
  try {
    const data = await api.sectionSources(path);
    if (getState().trackPath !== path) return;                 // track changed under us
    set({ sectionSources: Array.isArray(data?.sections) ? data.sections : [], sectionSourcesLoading: false });
  } catch (err) {
    set({
      sectionSourcesLoading: false,
      sectionSourcesError: err instanceof ApiError && err.isMissing
        ? 'Section navigation is not available in this build.'
        : friendly(err, 'Could not read the song sections.'),
    });
  }
}

/** One-shot stem-readiness read for the panel header. */
export async function refreshStemsStatus() {
  const path = getState().trackPath;
  if (!path) return;
  try {
    const status = await api.stemsStatus(path);
    if (getState().trackPath !== path) return;
    set({ stemsStatus: status || { ready: false, six_stem: false, message: 'Stem status unknown.' } });
  } catch (err) {
    set({ stemsStatus: { ready: false, six_stem: false, message: friendly(err, 'Stem status unavailable.') } });
  }
}

/** Poll stem status while the panel is open and the six stems are not yet ready. */
function startStemsPoll() {
  stopStemsPoll();
  stemsPollTimer = setInterval(async () => {
    const state = getState();
    if (!state.sectionPanelOpen) { stopStemsPoll(); return; }
    if (state.stemsStatus?.ready) { stopStemsPoll(); return; }
    await refreshStemsStatus();
    if (getState().stemsStatus?.ready) stopStemsPoll();
  }, 2500);
}

function stopStemsPoll() {
  if (stemsPollTimer) { clearInterval(stemsPollTimer); stemsPollTimer = null; }
}

/**
 * Start the six-stem separation. It is a real, minutes-long job (the 6-stem model
 * is ~4× slower than 4-stem and downloads ~1 GB of weights the first time), so
 * this submits `/api/stems/prepare` and polls the job — never blocks a request.
 * The kept stems make every later preview instant.
 */
export async function prepareSectionStems() {
  const path = getState().trackPath;
  if (!path || getState().stemsPreparing) return;
  set({ stemsPreparing: true, sectionError: null });
  try {
    const { job } = await api.stemsPrepare(path);
    refreshStemsStatus();
    const jobId = job?.id;
    if (!jobId) { set({ stemsPreparing: false }); return; }
    pollJob(
      jobId,
      () => refreshStemsStatus(),
      (done) => {
        set({ stemsPreparing: false });
        refreshStemsStatus();
        if (done.state === 'failed') {
          set({ sectionError: done.error || 'The stem separation failed.' });
        }
      },
    );
  } catch (err) {
    set({ stemsPreparing: false, sectionError: friendly(err, 'The stems could not be prepared.') });
  }
}

/** Audition the selected source region straight off the record. */
export async function auditionSectionSource() {
  const state = getState();
  const path = state.trackPath;
  const spec = state.sectionSpec;
  if (!path || !spec) return;
  if (audio.playingToken() === SECTION_SRC_TOKEN) { audio.stop(); return; }

  const region = (state.sectionSources || []).find((s) => s.start_bar === spec.src_start_bar);
  const beatgrid = state.analysis?.beatgrid;
  const spb = secondsPerBar(beatgrid);
  const startSec = region ? region.start_sec : (spec.src_start_bar || 0) * spb;
  const endSec = region ? region.end_sec : startSec + Math.max(1, spec.length_bars || 8) * spb;
  try {
    await audio.playRange(SECTION_SRC_TOKEN, { src: api.audioUrl(path), startSec, endSec });
  } catch (err) {
    toastError(friendly(err, 'That region would not play.'));
  }
}

/** Render + play a preview of the current spec (re-click to stop). */
export async function previewSection() {
  const state = getState();
  const path = state.trackPath;
  const spec = state.sectionSpec;
  if (!path || !spec) return;
  if (audio.playingToken() === SECTION_PREVIEW_TOKEN) { audio.stop(); return; }

  set({ sectionPreviewPending: true, sectionError: null });
  try {
    const clip = await api.previewSection(path, spec);
    if (getState().trackPath !== path) return;
    set({ sectionPreviewPending: false, sectionPreview: { durationSec: clip.durationSec } });
    refreshStemsStatus();
    await audio.play(SECTION_PREVIEW_TOKEN, clip);
  } catch (err) {
    // The preview renders from KEPT stems; if they are not separated yet the
    // engine answers 409 no_stems. Start the (slow) separation and say so —
    // rather than surfacing a raw error the DJ cannot act on.
    const noStems = err instanceof ApiError && (err.code === 'no_stems' || err.status === 409);
    if (noStems) {
      set({ sectionPreviewPending: false, sectionError: 'Separating the six stems first — this can take a minute. Preview again when it is ready.' });
      prepareSectionStems();
      return;
    }
    set({ sectionPreviewPending: false, sectionError: friendly(err, 'That section would not preview.') });
  }
}

/**
 * Insert the custom block into the arrangement. The engine answers the same
 * shape /api/plan returns, so the timeline redraws with the new dashed block.
 */
export async function insertSection() {
  const state = getState();
  const path = state.trackPath;
  const spec = state.sectionSpec;
  if (!path || !spec) return;

  set({ sectionInserting: true, sectionError: null });
  try {
    const data = await api.insertSection(path, spec, state.sectionInsertAt ?? null, state.plan || null);
    const plan = data?.plan || data;
    if (!plan?.blocks?.length) throw new ApiError('The updated plan came back with no blocks.', { status: 200 });

    audio.stop();
    stopStemsPoll();
    set({
      plan,
      timeline: data?.timeline || deriveTimeline(plan),
      splices: Array.isArray(data?.splices) ? data.splices : state.splices,
      planWarnings: Array.isArray(data?.warnings) ? data.warnings : state.planWarnings,
      selectedBlock: null,
      sectionPanelOpen: false,
      sectionPreview: null,
      sectionInserting: false,
      sectionError: null,
      previewStale: getState().previewUrl ? true : getState().previewStale,
    });
    toast(`Added “${spec.name || 'Custom section'}”`);
  } catch (err) {
    set({ sectionInserting: false, sectionError: friendly(err, 'The section could not be added.') });
  }
}

/* ─── Boot ───────────────────────────────────────────────────────────────── */

export async function boot() {
  try {
    const state = await api.state();
    const templates = state?.templates || (await safeTemplates());
    set({
      booted: true,
      bootError: null,
      version: state?.version || '',
      drive: state?.drive || { mounted: false, name: '', track_count: 0, reason: '' },
      settings: state?.settings || {},
      templates,
      templateName: state?.settings?.default_template || defaultTemplateName(templates),
      // The engine's bootstrap `queue` is a STATS OBJECT ({rendered, remaining,
      // eta_sec, …}), not a job list — assigning it to `jobs` made every
      // `jobs.filter(…)` throw on first paint. The real list arrives a beat
      // later from queuePoller via GET /api/jobs; start empty rather than wrong.
      jobs: Array.isArray(state?.jobs) ? state.jobs : [],
      queueStats: state?.queue && !Array.isArray(state.queue) ? state.queue : null,
    });

    // A session restored from the server (pywebview reload mid-edit).
    const current = state?.current;
    if (current?.track?.path) {
      set({
        trackPath: current.track.path,
        track: current.track,
        analysis: current.analysis || null,
        plan: current.plan || null,
        timeline: current.timeline || (current.plan ? deriveTimeline(current.plan) : null),
        splices: Array.isArray(current.splices) ? current.splices : null,
        phase: current.analysis ? 'ready' : 'empty',
      });
    }
  } catch (err) {
    set({
      booted: true,
      bootError: friendly(err, 'MixStem started but its engine did not answer.'),
    });
  }
  queuePoller.start();
}

async function safeTemplates() {
  try {
    const data = await api.templates();
    return data?.templates || [];
  } catch {
    return [];
  }
}

/* ─── Helpers ────────────────────────────────────────────────────────────── */

/** Turn an ApiError into a sentence a DJ can act on. */
function friendly(err, fallback) {
  if (err instanceof ApiError) {
    if (err.isOffline) return 'MixStem\'s engine is not responding. Try restarting the app.';
    if (err.isMissing) return fallback;
    return err.message || fallback;
  }
  return err?.message || fallback;
}
