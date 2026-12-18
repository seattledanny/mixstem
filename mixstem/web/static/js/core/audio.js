/**
 * One audio element for the whole app.
 *
 * WHY a singleton: auditioning seam #3 while seam #1 is still playing tells you
 * nothing — the product promise is "hear every seam before you commit", and two
 * seams at once is worse than none. Starting any preview stops the previous one
 * and revokes its object URL, so a long audition session doesn't leak blobs.
 */

const element = new Audio();
element.preload = 'auto';

let currentToken = null;
let currentRevoke = null;
let rangeEnd = null;              // seconds; auto-stop point for playRange, or null
const listeners = new Set();

function emit(event) {
  for (const fn of Array.from(listeners)) {
    try { fn(event); } catch (err) { console.error('[mixstem] audio listener failed', err); }
  }
}

// Position ticks drive the timeline playhead. timeupdate fires ~4×/s; the
// playhead itself is animated with rAF off `currentTime()`, so this is only the
// coarse signal plus the auto-stop check for a bounded range.
element.addEventListener('timeupdate', () => {
  if (!currentToken) return;
  if (rangeEnd !== null && element.currentTime >= rangeEnd) {
    const token = currentToken;
    stop();
    emit({ type: 'ended', token });
    return;
  }
  emit({ type: 'time', token: currentToken, t: element.currentTime });
});

element.addEventListener('play', () => currentToken && emit({ type: 'play', token: currentToken }));
element.addEventListener('pause', () => {
  // A natural end fires 'ended' separately; only surface a real user/programmatic pause.
  if (currentToken && !element.ended) emit({ type: 'pause', token: currentToken });
});

element.addEventListener('ended', () => {
  const token = currentToken;
  release();
  emit({ type: 'ended', token });
});

element.addEventListener('error', () => {
  const token = currentToken;
  release();
  emit({ type: 'error', token, message: 'That preview would not play.' });
});

function release() {
  currentToken = null;
  rangeEnd = null;
  if (currentRevoke) {
    try { currentRevoke(); } catch { /* already revoked */ }
    currentRevoke = null;
  }
}

/** Subscribe to {type:'play'|'stop'|'ended'|'error', token}. */
export function onAudio(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

/** The token of whatever is currently sounding, or null. */
export function playingToken() {
  return currentToken;
}

/**
 * Play a source.
 *
 * @param {string} token   caller-chosen id (e.g. "splice:3") used for UI state
 * @param {{src:string, revoke?:()=>void}} source
 */
export async function play(token, source) {
  stop();
  currentToken = token;
  currentRevoke = source.revoke || null;
  element.src = source.src;
  try {
    await element.play();
    emit({ type: 'play', token });
  } catch (err) {
    const failedToken = currentToken;
    release();
    emit({ type: 'error', token: failedToken, message: err.message });
    throw err;
  }
}

/**
 * Play a region of a seekable source: seek to `startSec`, play, auto-stop at
 * `endSec`. Used by the timeline's click-to-play — the source file is streamed
 * with HTTP range support, so seeking is instant.
 *
 * @param {string} token
 * @param {{src:string, startSec?:number, endSec?:number|null}} source
 */
export async function playRange(token, { src, startSec = 0, endSec = null }) {
  stop();
  currentToken = token;
  rangeEnd = endSec;
  element.src = src;
  // Seeking needs metadata; wait for it, then jump before the first frame plays.
  if (element.readyState < 1) {
    await new Promise((resolve) => {
      const onMeta = () => { element.removeEventListener('loadedmetadata', onMeta); resolve(); };
      element.addEventListener('loadedmetadata', onMeta);
    });
  }
  try { element.currentTime = startSec; } catch { /* clamps itself */ }
  try {
    await element.play();
    emit({ type: 'play', token });
  } catch (err) {
    const failedToken = currentToken;
    release();
    emit({ type: 'error', token: failedToken, message: err.message });
    throw err;
  }
}

/** Current playback position / duration in seconds (0 when idle). */
export function currentTime() { return element.currentTime || 0; }
export function duration() { return Number.isFinite(element.duration) ? element.duration : 0; }
export function isPaused() { return element.paused; }

/** Pause without tearing down the source, so resume keeps position. */
export function pause() { if (currentToken) element.pause(); }
/** Resume a paused source. */
export async function resume() { if (currentToken && element.paused) { await element.play(); } }

/** Stop and clean up. Safe to call when nothing is playing. */
export function stop() {
  if (!currentToken && !element.src) return;
  const token = currentToken;
  element.pause();
  try { element.currentTime = 0; } catch { /* not seekable yet */ }
  element.removeAttribute('src');
  element.load();
  release();
  if (token) emit({ type: 'stop', token });
}

/** Toggle: play if this token isn't sounding, stop if it is. */
export async function toggle(token, loadSource) {
  if (currentToken === token) {
    stop();
    return false;
  }
  const source = await loadSource();
  await play(token, source);
  return true;
}
