/**
 * Job polling.
 *
 * Two pollers, because they answer different questions at different rates:
 *   · `pollJob(id)`  — one job, fast, for the analysis screen's step table.
 *   · `queuePoller`  — the whole queue, slower, and it STOPS COMPLETELY when
 *                      nothing is running. A render queue that keeps hitting
 *                      the API every second after the last track finished is
 *                      just heat.
 *
 * Both back off on failure and slow to a crawl when the window is hidden —
 * pywebview windows sit in the background for whole minutes during a batch.
 */

import { api, ApiError } from './api.js';
import { getState, set } from './store.js';

const FAST_MS = 700;        // single job in flight — the step table feels live
const QUEUE_MS = 1400;      // whole-queue refresh while work exists
const IDLE_MS = 6000;       // whole-queue refresh when everything is terminal
const HIDDEN_MULTIPLIER = 6;
const MAX_BACKOFF_MS = 15000;

/** JOB_STATES order from contracts.py — index() is a monotonic progress ordinal. */
export const JOB_STATES = ['queued', 'analysing', 'separating', 'arranging', 'rendering', 'done', 'failed'];

/** Human labels for the queue's short status cell. */
export const STATE_LABEL = {
  queued: 'Queued',
  analysing: 'Analysis',
  separating: 'Stems',
  arranging: 'Arrange',
  rendering: 'Render',
  done: 'Done',
  failed: 'Failed',
};

/** Maps a JobState onto the .qstat treatment classes. */
export function stateClass(jobState) {
  if (jobState === 'done') return 'done';
  if (jobState === 'failed') return 'err';
  if (jobState === 'queued') return 'queued';
  return 'run';
}

function scaled(ms) {
  return document.hidden ? ms * HIDDEN_MULTIPLIER : ms;
}

/**
 * Poll one job until it reaches a terminal state.
 *
 * @param {string} id
 * @param {(job:object)=>void} onUpdate  called on every successful read
 * @param {(job:object)=>void} [onDone]  called once, on done|failed
 * @returns {{stop:()=>void}}            stop() is idempotent
 */
export function pollJob(id, onUpdate, onDone = null) {
  let stopped = false;
  let timer = null;
  let failures = 0;

  const schedule = (ms) => {
    if (stopped) return;
    timer = setTimeout(tick, ms);
  };

  async function tick() {
    if (stopped) return;
    try {
      const job = await api.job(id);
      failures = 0;
      if (stopped) return;
      onUpdate?.(job);
      if (job?.is_terminal || job?.state === 'done' || job?.state === 'failed') {
        stopped = true;
        onDone?.(job);
        return;
      }
      schedule(scaled(FAST_MS));
    } catch (err) {
      if (stopped) return;
      failures += 1;
      if (err instanceof ApiError && err.isMissing) {
        // The job id is gone (server restarted mid-poll). Surface it once and
        // stop, rather than hammering a 404 forever.
        stopped = true;
        onUpdate?.({ id, state: 'failed', is_terminal: true, error: 'This job is no longer on the queue.' });
        onDone?.({ id, state: 'failed', is_terminal: true, error: 'This job is no longer on the queue.' });
        return;
      }
      schedule(Math.min(FAST_MS * 2 ** failures, MAX_BACKOFF_MS));
    }
  }

  tick();

  return {
    stop() {
      stopped = true;
      clearTimeout(timer);
    },
  };
}

/**
 * The queue poller. One instance, started at boot, self-throttling.
 */
export const queuePoller = {
  _timer: null,
  _running: false,
  _failures: 0,

  start() {
    if (this._running) return;
    this._running = true;
    this._tick();
    document.addEventListener('visibilitychange', this._onVisibility);
  },

  stop() {
    this._running = false;
    clearTimeout(this._timer);
    document.removeEventListener('visibilitychange', this._onVisibility);
  },

  /** Poll now — call after enqueuing so the new row appears immediately. */
  refresh() {
    clearTimeout(this._timer);
    this._tick();
  },

  _onVisibility: () => {
    if (!document.hidden) queuePoller.refresh();
  },

  async _tick() {
    if (!this._running) return;
    try {
      const data = await api.jobs();
      this._failures = 0;
      const jobs = Array.isArray(data) ? data : (data?.jobs || []);
      set({ jobs, queueError: null });
      const busy = jobs.some((j) => !j.is_terminal);
      this._schedule(scaled(busy ? QUEUE_MS : IDLE_MS));
    } catch (err) {
      this._failures += 1;
      if (err instanceof ApiError && err.isMissing) {
        // No queue endpoint yet — stop asking, show an honest empty queue.
        set({ jobs: [], queueError: null });
        this._running = false;
        return;
      }
      set({ queueError: err.message });
      this._schedule(Math.min(QUEUE_MS * 2 ** this._failures, MAX_BACKOFF_MS));
    }
  },

  _schedule(ms) {
    clearTimeout(this._timer);
    if (!this._running) return;
    this._timer = setTimeout(() => this._tick(), ms);
  },
};

/**
 * Step rows for the analysis screen's live table.
 *
 * Prefers `job.steps` when the runner supplies it (array of
 * `{key,label,state,detail}` where state is done|reused|running|queued|failed).
 * Otherwise derives the rows from `job.state` alone using the JOB_STATES
 * ordinal — everything before the current stage is done, the current stage is
 * running, everything after is queued. That derivation is structural fact, not
 * invented detail: the `detail` column stays empty rather than guessing.
 *
 * @param {object|null} job
 * @returns {Array<{key:string,label:string,state:string,detail:string}>}
 */
export function stepRows(job) {
  if (!job) return [];
  if (Array.isArray(job.steps) && job.steps.length) {
    return job.steps.map((s) => ({
      key: s.key || s.label,
      label: s.label || s.key,
      state: s.state || 'queued',
      detail: s.detail || '',
    }));
  }

  const plan = [
    { key: 'analysing', label: 'Decode + beatgrid' },
    { key: 'analysing2', label: 'Section map', stage: 'analysing' },
    { key: 'separating', label: 'Stem separation' },
    { key: 'arranging', label: 'Loop-candidate scan' },
  ];

  const current = job.state;
  const currentIndex = JOB_STATES.indexOf(current);

  return plan.map((row) => {
    const stage = row.stage || row.key;
    const stageIndex = JOB_STATES.indexOf(stage);
    let stepState = 'queued';
    if (current === 'failed') {
      stepState = stageIndex < currentIndex ? 'done' : 'queued';
    } else if (current === 'done' || stageIndex < currentIndex) {
      stepState = 'done';
    } else if (stageIndex === currentIndex) {
      stepState = 'running';
    }
    return {
      key: row.key,
      label: row.label,
      state: stepState,
      detail: stepState === 'running' ? (job.message || '') : '',
    };
  });
}
