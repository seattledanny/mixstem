/**
 * Single mutable app state + a subscription list.
 *
 * WHY one store rather than per-screen state: the same track, analysis and plan
 * are read by QUICK, TUNE and ARRANGE simultaneously — the segmented control is
 * progressive disclosure of one object, not three screens with three copies. A
 * bar count typed in TUNE has to be the same number the ARRANGE timeline draws,
 * and the only way to guarantee that is for there to be exactly one of it.
 */

/** @typedef {'edit'|'queue'|'presets'} View */
/** @typedef {'quick'|'tune'|'arrange'} Tier */
/** @typedef {'empty'|'loading'|'analysing'|'ready'|'error'} EditPhase */

const state = {
  /* chrome */
  view: /** @type {View} */ ('edit'),
  tier: /** @type {Tier} */ ('quick'),
  booted: false,
  bootError: /** @type {string|null} */ (null),
  version: '',

  /* library drive — degrades to "not mounted", never to a crash */
  drive: { mounted: false, name: '', track_count: 0, reason: '' },

  settings: {},
  templates: /** @type {Array<object>} */ ([]),

  /* the record under edit */
  phase: /** @type {EditPhase} */ ('empty'),
  phaseMessage: '',
  editError: /** @type {string|null} */ (null),
  track: /** @type {object|null} */ (null),
  trackPath: /** @type {string|null} */ (null),
  analysis: /** @type {object|null} */ (null),
  analyzeJobId: /** @type {string|null} */ (null),
  analyzeJob: /** @type {object|null} */ (null),

  /* the arrangement */
  templateName: '',
  overrides: /** @type {Record<string, number>} */ ({}),
  plan: /** @type {object|null} */ (null),
  timeline: /** @type {object|null} */ (null),
  splices: /** @type {Array<object>|null} */ (null),
  planWarnings: /** @type {Array<object>} */ ([]),
  planPending: false,
  planError: /** @type {string|null} */ (null),
  selectedBlock: /** @type {number|null} */ (null),

  /* Craft Bar: presets always visible; the tune drawer collapses to give the
     timeline maximum height. Closed on land. */
  craftTuneOpen: false,
  /* Timeline playback: index of the block currently auditioning (source audio
     from that block's position), or null. The playhead itself is animated off
     the audio element, not stored here. */
  playingBlock: /** @type {number|null} */ (null),

  /* ─── Custom Section Builder (the slide-in panel on ARRANGE) ─────────────
     The panel edits `sectionSpec` — a CustomSectionSpec.to_dict() shape — and
     drops the resulting block in at `sectionInsertAt`. Everything here is scoped
     to one loaded track and cleared on unload. */
  sectionPanelOpen: false,
  /** Index in the output timeline the new block is inserted at (end = length). */
  sectionInsertAt: /** @type {number|null} */ (null),
  /** The working CustomSectionSpec, or null when the panel has never opened. */
  sectionSpec: /** @type {object|null} */ (null),
  /** Detected source regions for the navigator (from /api/section/sources). */
  sectionSources: /** @type {Array<object>} */ ([]),
  sectionSourcesLoading: false,
  sectionSourcesError: /** @type {string|null} */ (null),
  /** {ready, count, model, six_stem, message, …} from /api/stems/status. */
  stemsStatus: /** @type {object|null} */ (null),
  /** True while a /api/stems/prepare job is running (the slow 6-stem separation). */
  stemsPreparing: false,
  /** Result meta of the last section preview ({durationSec}), or null. */
  sectionPreview: /** @type {object|null} */ (null),
  sectionPreviewPending: false,
  sectionInserting: false,
  sectionError: /** @type {string|null} */ (null),

  /* Render-time tuning. Kept out of `overrides` because these are RenderRequest
     fields, not template parameters — the arrangement builder has no opinion on
     crossfade length. null means "inherit the saved setting". */
  loopVariation: /** @type {number|null} */ (null),
  crossfadeMs: /** @type {number|null} */ (null),

  /* ─── Re-drum (step-sequenced kit laid over/into the edit) ────────────────
     `redrum` is the list of ReDrumSpec.to_dict() shapes sent on render — 0 or 1
     in this UI; the engine takes many. `redrumOpen` is the panel's expand state.
     Scoped to one track, cleared on unload. */
  redrum: /** @type {Array<object>} */ ([]),
  redrumOpen: false,

  /* ─── Beat lock (spacebar tap-tempo) ──────────────────────────────────────
     While the DJ is tapping along to the playing track, `tapSession.taps` holds
     the space-bar timestamps (audio position, in seconds); null when not tapping.
     Applying them posts the manual-beatgrid route and folds the returned grid +
     plan back in. `redrumPlaying` is true while the drum-machine transport
     is looping the pattern (audio + the visual step sweep). Both cleared on unload. */
  tapSession: /** @type {{taps:number[]}|null} */ (null),
  redrumPlaying: false,

  /* ─── Edit preview ────────────────────────────────────────────────────────
     A throwaway full render of the current edit (template + bars + re-drum) the
     user auditions by clicking timeline blocks. `previewUrl` streams the rendered
     file; `previewStale` marks it out of date after any edit; cleared on unload. */
  previewUrl: /** @type {string|null} */ (null),
  previewPending: false,
  previewStale: false,
  previewJobId: /** @type {string|null} */ (null),

  /* dismissed warning codes — a banner the user has read stays read */
  dismissed: /** @type {Set<string>} */ (new Set()),

  /* queue */
  jobs: /** @type {Array<object>} */ ([]),
  selectedJobId: /** @type {string|null} */ (null),
  queueError: /** @type {string|null} */ (null),
  /* Aggregate counters for the §6 stat row (rendered / remaining / eta_sec / …).
     Kept apart from `jobs` because the engine reports them as one object, not as
     something derivable by counting the rows currently on screen. */
  queueStats: /** @type {object|null} */ (null),

  /* presets view */
  savedPresets: /** @type {Array<object>} */ ([]),
  edits: /** @type {Array<object>} */ ([]),
};

const listeners = new Set();
let depth = 0;

export function getState() { return state; }

/**
 * Merge a patch and notify.
 *
 * Re-entrancy guard: a subscriber that calls set() (e.g. a screen normalising
 * its own state on first paint) would otherwise recurse. Nested sets mutate but
 * defer notification to the outermost call.
 */
export function set(patch) {
  Object.assign(state, patch);
  if (depth > 0) return state;
  depth += 1;
  try {
    for (const fn of Array.from(listeners)) {
      try {
        fn(state);
      } catch (err) {
        // A broken screen must not take down the other screens' repaint.
        console.error('[mixstem] subscriber failed', err);
      }
    }
  } finally {
    depth -= 1;
  }
  return state;
}

export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** Reset everything that belongs to one record. Chrome + settings survive. */
export function clearTrack() {
  return set({
    phase: 'empty',
    phaseMessage: '',
    editError: null,
    track: null,
    trackPath: null,
    analysis: null,
    analyzeJobId: null,
    analyzeJob: null,
    plan: null,
    timeline: null,
    splices: null,
    planWarnings: [],
    planError: null,
    planPending: false,
    selectedBlock: null,
    overrides: {},
    dismissed: new Set(),
    playingBlock: null,
    /* The builder belongs to one track — never carry a spec across an unload. */
    sectionPanelOpen: false,
    sectionInsertAt: null,
    sectionSpec: null,
    sectionSources: [],
    sectionSourcesLoading: false,
    sectionSourcesError: null,
    stemsStatus: null,
    stemsPreparing: false,
    sectionPreview: null,
    sectionPreviewPending: false,
    sectionInserting: false,
    sectionError: null,
    /* Re-drum belongs to one track — never carry a beat across an unload. */
    redrum: [],
    redrumOpen: false,
    tapSession: null,
    redrumPlaying: false,
    /* The preview is a render of one track's edit — never survives an unload. */
    previewUrl: null,
    previewPending: false,
    previewStale: false,
    previewJobId: null,
  });
}

/** True when a rendered preview exists and still matches the current edit. */
export function previewReady() {
  return !!state.previewUrl && !state.previewStale;
}

/** The single working re-drum spec, or null. */
export function redrumSpec() {
  return state.redrum[0] || null;
}

/** True when the working spec has at least one programmed hit. */
export function redrumHasHits(spec = redrumSpec()) {
  if (!spec) return false;
  return Object.values(spec.pattern || {}).some((row) => row.some((v) => v > 0));
}

/* ─── Derived selectors ──────────────────────────────────────────────────── */

export function currentTemplate() {
  return state.templates.find((t) => t.name === state.templateName) || null;
}

export function defaultTemplateName(templates = state.templates) {
  const flagged = templates.find((t) => t.is_default);
  if (flagged) return flagged.name;
  return templates[0]?.name || 'Wedding Extended';
}

/** True once the user has changed any parameter away from the preset. */
export function isModified() {
  return Object.keys(state.overrides).length > 0;
}

/** Resolved render-time options: session value → saved setting → contract default. */
export function renderOptions() {
  return {
    loop_variation: state.loopVariation ?? state.settings.loop_variation ?? 0.62,
    crossfade_ms: state.crossfadeMs ?? state.settings.crossfade_ms ?? 12,
    // Only send a re-drum spec once it actually has hits — an empty grid is not an edit.
    redrum: redrumHasHits() ? state.redrum : [],
  };
}

export function beatgrid() {
  return state.analysis?.beatgrid || null;
}

/** The tempo the drum machine loops at: the (possibly DJ-locked) grid BPM, or null. */
export function trackBpm() {
  const bpm = state.analysis?.beatgrid?.bpm;
  return Number.isFinite(bpm) && bpm > 0 ? bpm : null;
}

/** Analysis + plan warnings, de-duplicated by code+message, minus dismissed. */
export function activeWarnings() {
  const all = [...(state.analysis?.warnings || []), ...(state.planWarnings || [])];
  const seen = new Set();
  const out = [];
  for (const w of all) {
    const key = `${w.code}|${w.message}`;
    if (seen.has(key) || state.dismissed.has(key)) continue;
    seen.add(key);
    out.push(w);
  }
  return out;
}

/** A blocking (severity "error") warning stops the render — mockup §7. */
export function isBlocked() {
  return activeWarnings().some((w) => w.severity === 'error');
}

export function jobById(id) {
  return state.jobs.find((j) => j.id === id) || null;
}

export function activeJobs() {
  return state.jobs.filter((j) => !j.is_terminal);
}
