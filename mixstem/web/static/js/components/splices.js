/**
 * Splice list — "audition before you commit".
 *
 * The product promise on the ARRANGE screen is that a DJ can hear every seam
 * before committing, so every row's play button really renders that seam via
 * POST /api/preview/splice. `at_sec` is a time in the OUTPUT file, not the
 * source, which is why the row reads "bar 104 · 4:37.60" rather than a source
 * timestamp.
 *
 * Confidence maps 1:1 onto the semantic triple: sage TRANSIENT-ALIGNED, warm
 * VOCAL TAIL AT SEAM, rose (blocks the render). When the API hasn't produced
 * splice verdicts yet the list shows a pending state — it never colours a seam
 * green it has not measured.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import * as audio from '../core/audio.js';
import { api } from '../core/api.js';
import { toastError } from './toast.js';

const CONF_CLASS = { good: 'good', warn: 'warn', bad: 'bad' };

function confidenceText(splice) {
  const reason = splice.reason || '';
  const drift = splice.drift_ms;
  if (reason && drift !== null && drift !== undefined && !reason.toLowerCase().includes('drift')) {
    return `${reason} · ${fmt.num(drift, 1)} ms drift`;
  }
  if (reason) return reason;
  if (drift !== null && drift !== undefined) return `${fmt.num(drift, 1)} ms drift`;
  return splice.confidence ? splice.confidence.toUpperCase() : '';
}

function spliceRow(splice, { requestBody, playingToken, onPlayStateChange }) {
  const token = `splice:${splice.index}`;
  const isPlaying = playingToken === token;

  const play = async () => {
    if (isPlaying) {
      audio.stop();
      return;
    }
    onPlayStateChange?.(token, 'loading');
    try {
      const source = await api.previewSplice({ ...requestBody, splice_index: splice.index });
      await audio.play(token, source);
    } catch (err) {
      onPlayStateChange?.(null, 'idle');
      toastError(err.message || 'That seam would not preview.');
    }
  };

  return h('div.splice', { class: isPlaying ? 'is-playing' : null }, [
    h('button.playbtn', {
      type: 'button',
      class: isPlaying ? 'is-playing' : null,
      'aria-label': isPlaying ? `Stop ${splice.label}` : `Audition ${splice.label}`,
      on: { click: play },
    }, isPlaying ? '■' : '▶'),
    h('span.sp-name', null, splice.label || `${splice.from_block} → ${splice.to_block}`),
    h('span.topbar-spacer'),
    h('span.cell-time', null, `bar ${splice.at_bar} · ${fmt.clockMs(splice.at_sec)}`),
    h('span.sp-conf', { class: CONF_CLASS[splice.confidence] || 'pending' }, confidenceText(splice)),
  ]);
}

/**
 * @param {object} opts
 * @param {Array<object>|null} opts.splices    SplicePoint.to_dict()[] or null
 * @param {number} opts.seamCount              structural seam count from the plan
 * @param {object} opts.requestBody            {path, template_name, overrides}
 * @param {string|null} opts.playingToken
 * @param {(token:string|null, state:string)=>void} [opts.onPlayStateChange]
 * @param {()=>void} [opts.onAuditionAll]
 */
export function spliceList({ splices, seamCount, requestBody, playingToken, onPlayStateChange, onAuditionAll }) {
  const known = Array.isArray(splices) ? splices : null;
  const headline = known
    ? `Splice points · ${known.length} · audition before you commit`
    : `Splice points · ${seamCount} seams`;

  const head = h('div.row.between.baseline.stack-24', null, [
    h('span.eyebrow', null, headline),
    known?.length
      ? h('button.btn.btn-ghost.btn-sm', { type: 'button', on: { click: () => onAuditionAll?.() } }, 'Audition all seams ▸')
      : null,
  ]);

  if (!known) {
    // Honest pending state. The seam POSITIONS are structural fact (block
    // boundaries), but a confidence verdict is a measurement — so we say when
    // it arrives rather than showing a colour we haven't earned.
    return [head, h('div.splice', null, [
      h('span.sp-name', null, 'Seam quality not measured yet'),
      h('span.topbar-spacer'),
      h('span.sp-conf.pending', null, 'RUNS WITH THE RENDER'),
    ])];
  }

  if (!known.length) {
    return [head, h('div.splice', null, [
      h('span.sp-name', null, 'No seams — this arrangement is one continuous block'),
    ])];
  }

  return [head, ...known.map((splice) => spliceRow(splice, { requestBody, playingToken, onPlayStateChange }))];
}

/**
 * Play every seam in order, stopping at the first failure.
 *
 * Returns a cancel function. Sequential, not overlapping: hearing two seams at
 * once tells you nothing about either.
 */
export function auditionAll(splices, requestBody, { onToken = null, onDone = null } = {}) {
  let cancelled = false;
  let index = 0;

  const unsubscribe = audio.onAudio((event) => {
    if (cancelled) return;
    if (event.type === 'ended') next();
    if (event.type === 'error') finish();
  });

  async function next() {
    if (cancelled) return;
    if (index >= splices.length) { finish(); return; }
    const splice = splices[index];
    index += 1;
    const token = `splice:${splice.index}`;
    try {
      onToken?.(token);
      const source = await api.previewSplice({ ...requestBody, splice_index: splice.index });
      if (cancelled) { source.revoke?.(); return; }
      await audio.play(token, source);
    } catch (err) {
      toastError(err.message || 'Audition stopped — a seam would not preview.');
      finish();
    }
  }

  function finish() {
    if (cancelled) return;
    cancelled = true;
    unsubscribe();
    onToken?.(null);
    onDone?.();
  }

  next();

  return () => { cancelled = true; unsubscribe(); audio.stop(); onToken?.(null); };
}
