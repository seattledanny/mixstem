/**
 * The timeline playhead — a thin accent line that sweeps the block you're
 * auditioning.
 *
 * WHY a rAF loop and not the store: the full view re-renders on every store
 * write (dom.js `render` replaces children), which at 60fps would be absurd and
 * would thrash focus. Instead the playhead is driven straight off the audio
 * element's clock and written to one DOM node's `left`. The node is re-created
 * on each real repaint (play/stop), so every frame re-queries it by id.
 *
 * Position math: within a block the source audio and the edit run 1:1 (same
 * samples), so playback seconds map cleanly onto the block's slice of the edit
 * timeline — `editBar = block.start_bar + (t - blockSourceStart) / secPerBar`,
 * then a percentage of `total_bars`. That is exactly why click-to-play auditions
 * the source region: the playhead can be honest about where it is.
 */

import * as audio from './audio.js';
import { getState, set, previewReady } from './store.js';
import { blockSourceStartSec } from './actions.js';

let raf = null;

function secondsPerBar(beatgrid) {
  if (!beatgrid) return 0;
  if (beatgrid.seconds_per_bar) return beatgrid.seconds_per_bar;
  const bpm = beatgrid.bpm || 0;
  return bpm ? (60 / bpm) * (beatgrid.beats_per_bar || 4) : 0;
}

/** Index of the block whose output span contains ``bar``, else the last block. */
function blockIndexAtBar(timeline, bar) {
  const blocks = timeline.blocks || [];
  for (let i = 0; i < blocks.length; i += 1) {
    const b = blocks[i];
    const start = b.start_bar ?? 0;
    if (bar >= start && bar < start + (b.span_bars || 0)) return i;
  }
  return blocks.length ? blocks.length - 1 : null;
}

function frame() {
  const el = document.getElementById('mix-playhead');
  if (!el) { raf = requestAnimationFrame(frame); return; }

  const state = getState();
  const timeline = state.timeline;
  if (!timeline?.total_bars) { raf = requestAnimationFrame(frame); return; }

  let editBar;
  if (previewReady()) {
    // The preview IS the edit timeline — the audio clock maps straight onto it, so the
    // head sweeps the WHOLE arranger and crosses block seams as it plays.
    const spb = timeline.seconds_per_bar || 0;
    editBar = spb ? audio.currentTime() / spb : 0;
    // Advance the lit block only when the head actually crosses a seam, so the repaint
    // fires a handful of times across the edit, not every frame.
    const idx = blockIndexAtBar(timeline, editBar);
    if (idx != null && idx !== state.playingBlock) set({ playingBlock: idx, selectedBlock: idx });
  } else {
    // Source audition: playback runs 1:1 with the block's source region.
    const index = state.playingBlock;
    const block = index != null ? timeline.blocks[index] : null;
    const beatgrid = state.analysis?.beatgrid;
    if (!block || !beatgrid) { raf = requestAnimationFrame(frame); return; }
    const spb = secondsPerBar(beatgrid);
    const startSec = blockSourceStartSec(block, beatgrid);
    const barsIn = spb ? Math.min(block.span_bars, Math.max(0, (audio.currentTime() - startSec) / spb)) : 0;
    editBar = (block.start_bar ?? 0) + barsIn;
  }

  el.style.left = `${Math.max(0, Math.min(100, (editBar / timeline.total_bars) * 100))}%`;
  raf = requestAnimationFrame(frame);
}

function stopLoop() {
  if (raf) { cancelAnimationFrame(raf); raf = null; }
}

/** Wire the playhead to the audio clock. Call once at boot. */
export function initPlayhead() {
  audio.onAudio((event) => {
    if (!event) return;
    if (event.type === 'play') {
      if (!raf) raf = requestAnimationFrame(frame);
    } else if (event.type === 'ended' || event.type === 'stop' || event.type === 'error' || event.type === 'pause') {
      // On pause the line freezes where it is; on stop/end the next repaint drops it.
      stopLoop();
    }
    // 'time' is ignored here — the rAF loop already reads the clock directly.
  });
}
