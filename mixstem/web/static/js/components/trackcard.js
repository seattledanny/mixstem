/**
 * The track card that sits above every Edit-view state.
 *
 * BPM and key cells use the §13 domain colors — the same hex TagDeck and Serato
 * use, because DJs already read those as data. A track with no tag and no
 * analysis yet shows the dim `--bpm-unknown` treatment rather than a zero.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';

/**
 * @param {object} opts
 * @param {object|null} opts.track      TrackInfo.to_dict()
 * @param {object|null} [opts.beatgrid] Beatgrid.to_dict() — overrides tag BPM
 * @param {string} [opts.subtitle]      replaces the artist line when given
 * @param {boolean} [opts.playing]
 * @param {()=>void} [opts.onPlay]      omit to render the play button disabled
 * @param {Node} [opts.trailing]        extra right-side content
 */
export function trackCard({ track, beatgrid = null, subtitle = '', playing = false, onPlay = null, trailing = null }) {
  const bpm = beatgrid?.bpm ?? track?.bpm ?? null;
  const key = track?.key || null;

  return h('div.trackcard', null, [
    h('button.playbtn', {
      type: 'button',
      class: playing ? 'is-playing' : null,
      disabled: !onPlay,
      'aria-label': playing ? 'Stop preview' : 'Preview track',
      on: onPlay ? { click: onPlay } : null,
    }, playing ? '■' : '▶'),

    h('div.meta', null, [
      h('div.t-title', null, fmt.trackTitle(track)),
      h('div.t-artist', null, subtitle || fmt.trackArtist(track) || track?.filename || ''),
    ]),

    h('span.cell-bpm', {
      style: { color: fmt.bpmColorVar(bpm) },
      title: bpm ? `${fmt.num(bpm, 2)} BPM` : 'Tempo unknown',
    }, bpm ? fmt.num(bpm, 0) : '—'),

    h('span.cell-key', { style: { color: fmt.keyColorVar(key) } }, key || '—'),

    h('span.cell-time', null, fmt.clock(track?.duration_sec)),

    trailing,
  ]);
}

/** The one-line tempo readout for the topbar chip during TUNE. */
export function tempoChipText(beatgrid) {
  if (!beatgrid?.bpm) return 'Analysis complete';
  const spb = beatgrid.seconds_per_bar ?? fmt.secondsPerBar(beatgrid.bpm, beatgrid.beats_per_bar);
  return `${fmt.num(beatgrid.bpm, 2)} BPM · 1 bar = ${fmt.secs(spb, 2)}`;
}
