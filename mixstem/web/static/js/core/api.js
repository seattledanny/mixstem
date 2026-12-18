/**
 * The HTTP surface MixStem's frontend consumes.
 *
 * ────────────────────────────────────────────────────────────────────────────
 * THIS FILE IS THE ADAPTER between the UI's vocabulary and web/app.py's routes.
 *
 * The screens were written path-keyed ("plan the arrangement for this file"),
 * while the engine is analysis-keyed ("plan arrangement <id>, whose beatgrid and
 * sections I already computed"). The engine is right: a plan cannot exist before
 * its analysis, and re-deriving a beatgrid on every TUNE keystroke would be
 * absurd. So rather than reshape a dozen screen modules, the translation lives
 * here — the one place route names and payload shapes are written down.
 *
 * The bridge is `analysisIdFor(path)`: /api/analyse returns a job whose id IS the
 * analysis id, so we remember it per path and spend it on the calls that need
 * one. `ensureAnalysis()` will queue and await an analysis if a screen asks to
 * plan a track the user has not analysed yet.
 *
 * REAL ROUTES (mixstem/web/app.py), for the record:
 *   GET  /api/status                       ← UI calls it "state"
 *   GET  /api/presets                      ← UI calls it "templates"
 *   POST /api/analyse   {path,…} → 202 {job}          (note the British spelling)
 *   GET  /api/job/<id>   ·  POST /api/job/<id>/cancel  (singular "job")
 *   GET  /api/jobs                         → {jobs[], stats}
 *   GET  /api/analysis/<id>                → AnalysisResult + stems/loops/plan
 *   POST /api/plan      {analysis_id, template?, overrides?}
 *   POST /api/render    {analysis_id, plan?, …} → 202 {job}
 *   POST /api/preview/splice {analysis_id, splice_index,…} → {clip:{url,…}}
 *   GET  /api/library/search?q=&limit=     ← UI calls it "library/tracks"
 *   POST /api/dialog/open-file             ← UI calls it "pick-file"
 *   GET|POST /api/settings · GET /api/edits · POST /api/reveal · POST /api/upload
 *   GET|POST /api/presets · DELETE /api/presets/<name>
 *
 * There is no /api/preview/intro on the engine. `previewIntro` therefore throws
 * an ApiError with status 501, which `ApiError.isMissing` already reports as
 * "this route does not exist yet" so the calling screen degrades quietly. It is
 * not faked with a splice preview, which would play the wrong audio.
 * ────────────────────────────────────────────────────────────────────────────
 */

export class ApiError extends Error {
  constructor(message, { status = 0, code = '', detail = '', url = '' } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.detail = detail;
    this.url = url;
  }

  /** True when the backend is unreachable rather than unhappy. */
  get isOffline() { return this.status === 0; }

  /** True for "this route does not exist yet" — lets screens degrade quietly. */
  get isMissing() { return this.status === 404 || this.status === 501; }
}

const JSON_HEADERS = { 'Content-Type': 'application/json', Accept: 'application/json' };

async function parseError(response, url) {
  let detail = '';
  let code = '';
  try {
    const text = await response.text();
    if (text) {
      try {
        const body = JSON.parse(text);
        detail = body.error || body.message || body.detail || text;
        code = body.code || '';
      } catch {
        detail = text.slice(0, 400);
      }
    }
  } catch {
    /* body already consumed or unreadable — the status is enough */
  }
  return new ApiError(detail || `Request failed (${response.status})`, {
    status: response.status, code, detail, url,
  });
}

async function request(url, options = {}) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (err) {
    // WHY status 0: pywebview kills the Flask thread on quit, and a failed
    // fetch during teardown must not paint a scary error over the whole app.
    throw new ApiError(`Can't reach MixStem's engine (${err.message})`, { status: 0, url });
  }
  if (!response.ok) throw await parseError(response, url);
  return response;
}

async function requestJson(url, options = {}) {
  const response = await request(url, options);
  if (response.status === 204) return null;
  const text = await response.text();
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch (err) {
    throw new ApiError(`Malformed JSON from ${url}`, { status: response.status, detail: err.message, url });
  }
}

export function get(path, params = null) {
  const url = params ? `${path}?${new URLSearchParams(params)}` : path;
  return requestJson(url, { method: 'GET', headers: { Accept: 'application/json' } });
}

export function post(path, body = null) {
  return requestJson(path, {
    method: 'POST',
    headers: JSON_HEADERS,
    body: body === null ? null : JSON.stringify(body),
  });
}

export function del(path) {
  return requestJson(path, { method: 'DELETE', headers: { Accept: 'application/json' } });
}

/** Multipart upload for a dropped/picked File the OS path isn't known for. */
export async function upload(file, onProgress = null) {
  const form = new FormData();
  form.append('file', file, file.name);
  if (!onProgress) return requestJson('/api/upload', { method: 'POST', body: form });

  // XHR rather than fetch: fetch still has no upload-progress event, and a
  // 40 MB AIFF over a local socket is fast but not instant.
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open('POST', '/api/upload');
    xhr.upload.addEventListener('progress', (e) => {
      if (e.lengthComputable) onProgress(e.loaded / e.total);
    });
    xhr.addEventListener('load', () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        try { resolve(JSON.parse(xhr.responseText || '{}')); }
        catch (err) { reject(new ApiError('Malformed JSON from /api/upload', { status: xhr.status, detail: err.message })); }
      } else {
        reject(new ApiError(xhr.responseText || `Upload failed (${xhr.status})`, { status: xhr.status }));
      }
    });
    xhr.addEventListener('error', () => reject(new ApiError('Upload failed', { status: 0 })));
    xhr.send(form);
  });
}

/**
 * Fetch a preview render and hand back something an <audio> can play.
 *
 * The endpoint may answer either way and both are legitimate: streaming the
 * WAV straight back is simplest for short seams, while returning `{url}` lets
 * the backend cache a rendered preview on disk. Returning an object URL for
 * the blob case means the caller has one revoke path for both.
 *
 * @returns {Promise<{src:string, revoke:()=>void, durationSec:number|null}>}
 */
export async function fetchPreview(path, body) {
  const response = await request(path, { method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(body) });
  const type = response.headers.get('Content-Type') || '';

  if (type.includes('application/json')) {
    const data = JSON.parse((await response.text()) || '{}');
    if (!data.url) throw new ApiError('Preview response carried no audio', { status: response.status, url: path });
    return { src: data.url, revoke: () => {}, durationSec: data.duration_sec ?? null };
  }

  const blob = await response.blob();
  if (!blob.size) throw new ApiError('Preview was empty', { status: response.status, url: path });
  const objectUrl = URL.createObjectURL(blob);
  return { src: objectUrl, revoke: () => URL.revokeObjectURL(objectUrl), durationSec: null };
}

/* ─── path → analysis id ──────────────────────────────────────────────────
 * The engine keys analyses, plans, renders and previews by analysis id; the
 * screens hold a file path. This map is the bridge. It is deliberately a plain
 * in-memory Map: an analysis id is only meaningful to the running engine
 * process, so persisting it across a restart would hand back a dead id.
 * ──────────────────────────────────────────────────────────────────────── */

const analysisIds = new Map();

/** Remember the id a freshly queued analysis was given. */
export function rememberAnalysis(path, id) {
  if (path && id) analysisIds.set(String(path), String(id));
  return id;
}

/** The analysis id known for `path`, or null. */
export function analysisIdFor(path) {
  return analysisIds.get(String(path)) || null;
}

export function forgetAnalysis(path) {
  analysisIds.delete(String(path));
}

/** Poll `/api/job/<id>` until it reaches a terminal state. */
async function waitForJob(id, { onTick = null, intervalMs = 400, timeoutMs = 900000 } = {}) {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const job = await get(`/api/job/${encodeURIComponent(id)}`);
    if (onTick) onTick(job);
    if (job && (job.is_terminal || job.state === 'done' || job.state === 'failed')) return job;
    if (Date.now() > deadline) {
      throw new ApiError('That track is taking too long to analyse', { status: 504 });
    }
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}

/**
 * Resolve `path` to an analysis id, running the analysis first if needed.
 *
 * WHY this exists: TUNE calls plan() on a track the user may have only just
 * dropped. Without this every such call would 400 with "unknown analysis_id"
 * and the screen would look broken for reasons the user cannot act on.
 */
export async function ensureAnalysis(path, { template = null, onTick = null } = {}) {
  const known = analysisIdFor(path);
  if (known) return known;
  const { job } = await post('/api/analyse', { path, template });
  const id = job && job.id;
  if (!id) throw new ApiError('The engine queued no analysis for that track', { status: 500 });
  rememberAnalysis(path, id);
  const done = await waitForJob(id, { onTick });
  if (done.state === 'failed') {
    forgetAnalysis(path);
    throw new ApiError(done.error || 'Analysis failed', { status: 500, detail: done.error || '' });
  }
  return id;
}

/**
 * Normalise a body the screens built ({path, template_name, overrides, …}) into
 * the engine's ({analysis_id, template, overrides, …}), analysing on demand.
 */
async function withAnalysisId(body = {}) {
  const { path, template_name: templateName, template, ...rest } = body;
  const tpl = template || templateName || null;
  const id = body.analysis_id || (await ensureAnalysis(path, { template: tpl }));
  const out = { ...rest, analysis_id: id };
  if (tpl) out.template = tpl;
  return out;
}

/* ─── Named endpoints ─────────────────────────────────────────────────────
 * Every call site goes through here so this stays the single place a route
 * name is written down. The left-hand names are the UI's; the right-hand
 * strings are what web/app.py actually serves.
 * ──────────────────────────────────────────────────────────────────────── */

export const api = {
  /** Bootstrap payload. Aliased to the engine's richer /api/status, with the
   *  `drive` and `templates` keys the shell reads mapped on top of it. */
  state: async () => {
    const s = await get('/api/status');
    const presets = s.presets || {};
    return {
      ...s,
      drive: s.library || { mounted: false },
      templates: presets.templates || [],
      params: presets.params || [],
      default_template: presets.default || null,
    };
  },

  templates: () => get('/api/presets'),

  /** Native picker. The engine returns {cancelled, paths[]}; the UI wants {path}. */
  pickFile: async () => {
    const r = await post('/api/dialog/open-file');
    return { path: r && !r.cancelled && r.paths && r.paths.length ? r.paths[0] : null };
  },

  upload,

  /** Queue an analysis. Returns {job_id, job} and records the id for this path. */
  analyze: async (path) => {
    const { job } = await post('/api/analyse', { path });
    rememberAnalysis(path, job && job.id);
    return { job_id: job && job.id, job };
  },

  /** Full analysis result for a path (running the analysis first if needed). */
  analysis: async (path) => {
    const id = await ensureAnalysis(path);
    return get(`/api/analysis/${encodeURIComponent(id)}`);
  },

  jobs: () => get('/api/jobs'),
  job: (id) => get(`/api/job/${encodeURIComponent(id)}`),
  cancelJob: (id) => post(`/api/job/${encodeURIComponent(id)}/cancel`),
  retryJob: (id) => post(`/api/job/${encodeURIComponent(id)}/retry`),
  pauseQueue: () => post('/api/queue/pause'),
  resumeQueue: () => post('/api/queue/resume'),

  plan: async (body) => post('/api/plan', await withAnalysisId(body)),

  /**
   * Lock a DJ-tapped beatgrid. Body: {analysis_id, taps:[sec,…], downbeat_index?,
   * template?, overrides?}. The engine fits a uniform, locked grid THROUGH the taps
   * (never folds octaves — tapping half-time is precisely the fix), re-keys the
   * sections and rebuilds the plan. Answers the /api/plan envelope PLUS a top-level
   * `beatgrid` (the new Beatgrid.to_dict()) so the ruler redraws against the DJ's grid.
   */
  beatgridManual: (body) => post('/api/beatgrid/manual', body),

  render: async (body) => {
    const { job } = await post('/api/render', await withAnalysisId(body));
    return { job_id: job && job.id, job };
  },

  /** Seam audition. The engine answers {clip:{url,…}}; fetchPreview handles that
   *  shape already, but the url is nested, so unwrap it here. */
  previewSplice: async (body) => {
    const r = await post('/api/preview/splice', await withAnalysisId(body));
    const clip = (r && r.clip) || {};
    if (!clip.url) throw new ApiError('Preview response carried no audio', { status: 500 });
    return { src: clip.url, revoke: () => {}, durationSec: clip.duration_sec ?? null };
  },

  /** Not implemented by the engine. Reported as missing rather than faked with
   *  a splice clip — playing the wrong audio is worse than playing none. */
  previewIntro: () => {
    throw new ApiError('Intro preview is not built yet', {
      status: 501, code: 'not_implemented', url: '/api/preview/intro',
    });
  },

  libraryTracks: (params) => get('/api/library/search', params),
  separatorStatus: () => get('/api/separator/status'),

  /**
   * Range-served source audio URL for an <audio> element. This is a plain URL,
   * not a JSON fetch — but it still lives here so every API route string in
   * the frontend is written down in exactly one file (the web-contract test).
   */
  audioUrl: (path) => `/api/audio?path=${encodeURIComponent(path)}`,

  /* ─── Custom Section Builder ──────────────────────────────────────────────
   * These take the file `path` directly (not an analysis id): the engine keys
   * the kept session stems by path, and the panel always has a loaded track.
   * Shapes are the locked API contract both surface + engine agents built to.
   * ──────────────────────────────────────────────────────────────────────── */

  /** Detected source regions for the navigator. → {sections:[{label,name,…}]} */
  sectionSources: (path) => get('/api/section/sources', { path }),

  /** 6-stem readiness for the panel header. → {ready,count,model,six_stem,message,…} */
  stemsStatus: (path) => get('/api/stems/status', { path }),

  /** Start the (slow) 6-stem separation as a job. → 202 {job}. */
  stemsPrepare: async (path) => {
    const r = await post('/api/stems/prepare', { path });
    return { job: r && r.job };
  },

  /** Reclaim the track's kept session stems (on unload). → {cleared, bytes_freed}. */
  stemsClear: (path) => post('/api/stems/clear', { path }),

  /** Short preview of a CustomSectionSpec. Answers {clip:{url,duration_sec}}. */
  previewSection: async (path, spec) => {
    const r = await post('/api/section/preview', { path, spec });
    const clip = (r && r.clip) || {};
    if (!clip.url) throw new ApiError('Section preview carried no audio', { status: 500 });
    return { src: clip.url, revoke: () => {}, durationSec: clip.duration_sec ?? null };
  },

  /**
   * Insert the custom block; answers the same shape as /api/plan (plan+timeline).
   * `plan` is the tier's current edited timeline — when present the engine lands
   * the insert in what the user is looking at rather than a rebuilt template.
   */
  insertSection: (path, spec, atIndex, plan = null) =>
    post('/api/section/insert', { path, spec, at_index: atIndex, plan }),

  presets: () => get('/api/presets'),
  savePreset: (body) => post('/api/presets', body),
  deletePreset: (name) => del(`/api/presets/${encodeURIComponent(name)}`),
  edits: () => get('/api/edits'),
  saveSettings: (patch) => post('/api/settings', patch),
  reveal: (path) => post('/api/reveal', { path }),
};
