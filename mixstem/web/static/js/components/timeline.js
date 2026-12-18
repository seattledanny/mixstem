/**
 * The two-axis arrangement timeline — the centrepiece of the ARRANGE tier.
 *
 * Horizontally: the arrangement blocks, sized by BAR COUNT. Vertically: the
 * four stem lanes showing what is actually sounding in each block.
 *
 * The single most important read on this screen is generated-vs-source. Coral
 * wash + a 2px accent top rule = MixStem's own work; neutral --bg-elevated =
 * straight off the record. Everything else on the screen is subordinate to that
 * contrast, which is why `source` is the only thing that picks the block class
 * and why nothing else is allowed to tint a block.
 *
 * Widths are bar counts expressed as `flex: <span_bars>` — never pixels. The
 * timeline is fluid, scrolls horizontally below its minimum, and a 32-bar outro
 * is always visibly twice a 16-bar intro.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';

/**
 * Canonical stem order from contracts.py. Six stems: the legacy four, then the
 * two `htdemucs_6s` splits out of "other". guitar/piano are APPENDED, so any
 * 4-stem-era plan simply has those two lanes read `off` (their level is 0).
 */
export const STEM_NAMES = ['drums', 'bass', 'other', 'vocals', 'guitar', 'piano'];

/**
 * Is this block a hand-built Custom Section (dashed outline, mockup §4)?
 *
 * The contract does not add an explicit flag, so this reads the builder's
 * hallmarks off the block: an engine that later stamps `is_custom` wins outright,
 * otherwise a generated block carrying any pitch move — per-stem or whole-section,
 * which ONLY the builder authors — is treated as custom.
 */
export function isCustomBlock(block) {
  if (!block) return false;
  if (block.is_custom === true || block.custom === true) return true;
  if (block.source !== 'generated') return false;
  const sectionPitch = Number(block.section_pitch) || 0;
  if (sectionPitch !== 0) return true;
  const stemPitch = block.stem_pitch || {};
  return Object.values(stemPitch).some((v) => (Number(v) || 0) !== 0);
}

/**
 * Block name → TUNE override key, for inline bar-count editing.
 *
 * The Block contract carries no parameter key, so a generated block's length
 * has to be traced back to the template parameter that produced it. The backend
 * can short-circuit all of this by putting `override_key` on the block dict —
 * that is preferred and checked first. This table is the fallback, matched
 * against the block names the locked Wedding Extended template emits.
 *
 * Deliberately absent: the breakdown. Its parameter is `breakdown_reps` (a
 * repeat count, not a bar count), so editing its bars inline would be a lie
 * about what the number means. It stays editable in TUNE, as reps.
 */
const NAME_TO_PARAM = [
  [/drums?\s*intro/i, 'drums_intro_bars'],
  [/(bass\s*)?build/i, 'bass_build_bars'],
  [/atmos/i, 'atmosphere_bars'],
  [/instr/i, 'instrumental_tail_bars'],
  [/drums?\s*outro/i, 'drums_outro_bars'],
];

/**
 * Which TUNE parameter (if any) controls this block's length in bars.
 * @returns {string|null}
 */
export function blockOverrideKey(block) {
  if (!block) return null;
  if (typeof block.override_key === 'string' && block.override_key.endsWith('_bars')) {
    return block.override_key;
  }
  if (block.source !== 'generated') return null;
  const name = block.name || '';
  for (const [pattern, key] of NAME_TO_PARAM) {
    if (pattern.test(name)) return key;
  }
  return null;
}

/**
 * Client-side mirror of ArrangementPlan.to_timeline_json().
 *
 * WHY it exists: /api/plan should return `timeline` ready-made, but a plan
 * round-tripped out of `edits.plan_json` (or an older build of the API) carries
 * only `blocks`. Deriving is exact — every field here is a pure function of the
 * plan — so there is no risk of the two views disagreeing.
 */
export function deriveTimeline(plan) {
  if (!plan?.blocks) return null;
  const totalBars = plan.total_bars || plan.blocks.reduce((n, b) => n + b.length_bars, 0);
  const spb = totalBars > 0 ? (plan.estimated_seconds || 0) / totalBars : 0;

  const starts = [];
  let cursor = 0;
  for (const block of plan.blocks) {
    starts.push(cursor);
    cursor += block.length_bars;
  }

  const blocks = plan.blocks.map((block, i) => ({
    index: i,
    name: block.name,
    source: block.source,
    span_bars: block.length_bars,
    start_bar: starts[i],
    end_bar: starts[i] + block.length_bars,
    start_sec: starts[i] * spb,
    end_sec: (starts[i] + block.length_bars) * spb,
    fade: block.fade || 'none',
    src_start_bar: block.src_start_bar ?? null,
    loop_from: block.loop_from || null,
    stem_levels: block.stem_levels || {},
    stem_pitch: block.stem_pitch || {},
    section_pitch: Number(block.section_pitch) || 0,
    is_custom: isCustomBlock(block),
    override_key: block.override_key,
  }));

  const lanes = STEM_NAMES.map((stem) => ({
    stem,
    label: stem.charAt(0).toUpperCase() + stem.slice(1),
    cells: plan.blocks.map((block, i) => {
      const level = Number(block.stem_levels?.[stem] ?? 0);
      const pitch = (Number(block.stem_pitch?.[stem]) || 0) + (Number(block.section_pitch) || 0);
      return { block_index: i, span_bars: block.length_bars, level, pitch, state: laneState(level, block.fade) };
    }),
  }));

  return {
    template_name: plan.template_name,
    total_bars: totalBars,
    estimated_seconds: plan.estimated_seconds,
    seconds_per_bar: spb,
    intro_bars: plan.intro_bars ?? leadingGenerated(plan.blocks),
    outro_bars: plan.outro_bars ?? leadingGenerated([...plan.blocks].reverse()),
    ruler: plan.blocks.map((block, i) => ({ bar: starts[i], span_bars: block.length_bars })),
    blocks,
    lanes,
  };
}

function leadingGenerated(blocks) {
  let n = 0;
  for (const block of blocks) {
    if (block.source !== 'generated') break;
    n += block.length_bars;
  }
  return n;
}

/** Mirror of Block.lane_state — thresholds live in one place per language. */
export function laneState(level, fade) {
  if (!level || level <= 0) return 'off';
  if (fade === 'in' || fade === 'out') return 'fade';
  if (level >= 0.85) return 'on';
  return 'half';
}

const LANE_STATE_TITLE = {
  on: 'Full level',
  half: 'Attenuated',
  fade: 'Fading',
  off: 'Muted',
};

/* ─── Rendering ──────────────────────────────────────────────────────────── */

function rulerRow(timeline) {
  return h('div.tl-ruler', { 'aria-hidden': 'true' },
    timeline.ruler.map((tick) => h('span', { style: { flex: String(tick.span_bars) } }, String(tick.bar))));
}

/** Shortest telling pitch note for a custom block's bar line, or ''. */
function pitchNote(block) {
  const section = Number(block.section_pitch) || 0;
  if (section) return ` · key ${section > 0 ? '+' : ''}${Math.round(section)}st`;
  const sp = block.stem_pitch || {};
  const shifted = Object.entries(sp).find(([, v]) => (Number(v) || 0) !== 0);
  if (shifted) {
    const [stem, v] = shifted;
    return ` · ${stem.slice(0, 3)} ${v > 0 ? '+' : ''}${Math.round(v)}st`;
  }
  return '';
}

function blockNode(block, { selected, playing, editable, onPlay, onBarsChange }) {
  const overrideKey = editable ? blockOverrideKey(block) : null;
  const custom = block.is_custom ?? isCustomBlock(block);
  const barsLabel = block.fade && block.fade !== 'none'
    ? `${block.span_bars} bars · ${block.fade === 'out' ? 'fade' : 'fade in'}`
    : `${block.span_bars} bars${custom ? pitchNote(block) : ''}`;

  const barsSpan = h('span.b', {
    class: overrideKey ? 'editable' : null,
    title: overrideKey ? 'Click to change the bar count' : null,
  }, barsLabel);

  if (overrideKey) {
    barsSpan.addEventListener('click', (event) => {
      // stopPropagation: editing the bar count must not also start playback or
      // re-render the timeline out from under the input we are about to focus.
      event.stopPropagation();
      startInlineEdit(barsSpan, block.span_bars, barsLabel, (value) => {
        onBarsChange?.(overrideKey, value, block);
      });
    });
  }

  // Clicking a block auditions it — plays the source region it was lifted from,
  // from that spot (design note, 2026-07-27). Play also selects it, so the
  // inspector below reflects what's sounding.
  return h('div.blk', {
    role: 'button',
    tabindex: '0',
    class: `${block.source === 'generated' ? 'gen' : 'src'}${custom ? ' custom' : ''}${selected ? ' is-selected' : ''}${playing ? ' playing' : ''}`,
    style: { flex: String(block.span_bars) },
    'aria-pressed': selected ? 'true' : 'false',
    title: `${custom ? 'Custom section · ' : ''}Play from ${block.name} · bars ${block.start_bar}–${block.end_bar} · ${fmt.clockMs(block.start_sec)}`,
    on: {
      click: () => onPlay?.(block.index),
      keydown: (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          onPlay?.(block.index);
        }
      },
    },
  }, [
    h('span.n', null, block.name),
    barsSpan,
    h('span.playdot', { 'aria-hidden': 'true' }, playing ? '❚❚' : '▶'),
  ]);
}

/**
 * Inline edit · MASTER-SPEC §10: idle looks like text, active gets an accent
 * underline, Enter/blur commits, Esc cancels and restores.
 */
function startInlineEdit(host, currentValue, restoreLabel, onCommit) {
  if (host.querySelector('input')) return;
  const input = h('input', {
    type: 'number',
    min: '1',
    step: '1',
    value: String(currentValue),
    'aria-label': 'Bar count',
  });
  host.replaceChildren(input);
  input.focus();
  input.select();

  let done = false;
  const restore = () => { host.replaceChildren(document.createTextNode(restoreLabel)); };

  const commit = () => {
    if (done) return;
    done = true;
    const parsed = parseInt(input.value, 10);
    if (!Number.isFinite(parsed) || parsed < 1) { restore(); return; }
    if (parsed === currentValue) { restore(); return; }
    restore();
    onCommit(parsed);
  };

  input.addEventListener('keydown', (event) => {
    event.stopPropagation();
    if (event.key === 'Enter') { event.preventDefault(); commit(); }
    else if (event.key === 'Escape') { event.preventDefault(); done = true; restore(); }
  });
  input.addEventListener('blur', commit);
  input.addEventListener('click', (event) => event.stopPropagation());
}

function laneRows(timeline, playingIndex, onPlay) {
  const rows = [];
  for (const lane of timeline.lanes) {
    rows.push(h('div.lane-label', null, lane.label));
    rows.push(h('div.lane', { role: 'img', 'aria-label': `${lane.label} lane` },
      lane.cells.map((cell) => h('i', {
        class: `${cell.state}${cell.block_index === playingIndex ? ' is-playing' : ''}`,
        style: { flex: String(cell.span_bars) },
        title: `${lane.label} · ${LANE_STATE_TITLE[cell.state]} · click to play from here`,
        on: { click: () => onPlay?.(cell.block_index) },
      }))));
  }
  return rows;
}

function legend() {
  return h('div.tl-legend', null, [
    h('span', null, [h('i.legend-swatch.gen'), ' Generated by MixStem']),
    h('span', null, [h('i.legend-swatch.src'), ' Straight off the record']),
    h('span', null, [h('i.legend-swatch.custom'), ' Custom section']),
    h('span', null, [h('i.legend-swatch.on'), ' Stem active']),
    h('span', null, [h('i.legend-swatch.half'), ' Attenuated']),
    h('span', null, [h('i.legend-swatch.off'), ' Muted']),
  ]);
}

/**
 * @param {object} opts
 * @param {object} opts.timeline            to_timeline_json() payload
 * @param {number|null} [opts.selectedIndex]
 * @param {boolean} [opts.editable]         false while a re-plan is in flight
 * @param {(index:number)=>void} [opts.onSelect]
 * @param {(key:string, bars:number, block:object)=>void} [opts.onBarsChange]
 * @param {(atIndex:number)=>void} [opts.onAddSection]  opens the Custom Section
 *                                 Builder, inserting at `atIndex` (end by default)
 * @param {boolean} [opts.panelOpen]  true while the builder panel is showing
 */
export function timelineView({ timeline, selectedIndex = null, playingIndex = null, editable = true, onPlay = null, onBarsChange = null, onAddSection = null, panelOpen = false }) {
  if (!timeline?.blocks?.length) {
    return h('div.timeline', null,
      h('div.empty', null, [
        h('h3', null, 'No arrangement yet'),
        h('p', null, 'Pick a preset and MixStem will lay out the blocks it plans to build.'),
      ]));
  }

  // The playhead lives inside .tl-blocks (position:relative) and is animated by
  // playhead.js off the audio clock. It's only in the DOM while something plays,
  // seeded at the playing block's left edge.
  const playing = playingIndex != null ? timeline.blocks[playingIndex] : null;
  const playheadLeft = playing && timeline.total_bars
    ? `${(playing.start_bar / timeline.total_bars) * 100}%`
    : '0%';

  return h('div.timeline', null,
    h('div.tl-inner', null, [
      rulerRow(timeline),
      h('div.tl-blocks', null, [
        ...timeline.blocks.map((block) => blockNode(block, {
          selected: block.index === selectedIndex,
          playing: block.index === playingIndex,
          editable,
          onPlay,
          onBarsChange,
        })),
        onAddSection ? h('button.blk.blk-add', {
          type: 'button',
          class: panelOpen ? 'is-active' : null,
          'aria-expanded': panelOpen ? 'true' : 'false',
          title: 'Build a custom section from the stems',
          on: { click: () => onAddSection(timeline.blocks.length) },
        }, [h('span.n', null, '＋ Add Section')]) : null,
        playing ? h('div.playhead', { id: 'mix-playhead', style: { left: playheadLeft } }) : null,
      ]),
      h('div.tl-lanes', null, laneRows(timeline, playingIndex, onPlay)),
      legend(),
    ]));
}

/**
 * The panel under the timeline describing the selected block.
 *
 * `loop_from` is carried through from the plan so "loops the 4-bar cycle @ 1:12"
 * can be rendered without re-deriving it — that is exactly why the contract
 * keeps the LoopCandidate on the Block.
 */
export function blockInspector({ block, beatgrid, editable = true, onBarsChange = null }) {
  if (!block) return null;

  const generated = block.source === 'generated';
  const overrideKey = editable ? blockOverrideKey(block) : null;
  const spb = beatgrid?.seconds_per_bar ?? fmt.secondsPerBar(beatgrid?.bpm, beatgrid?.beats_per_bar);

  const facts = [];
  facts.push(['Position', `bars ${block.start_bar}–${block.end_bar} · ${fmt.clockMs(block.start_sec)}`]);
  facts.push(['Length', `${block.span_bars} bars${spb ? ` · ${fmt.secs(block.span_bars * spb)}` : ''}`]);
  if (block.src_start_bar !== null && block.src_start_bar !== undefined) {
    facts.push(['From the record', `bar ${block.src_start_bar} of the source`]);
  }
  if (block.loop_from) {
    const loop = block.loop_from;
    const at = spb ? ` @ ${fmt.clock(loop.start_bar * spb)}` : '';
    facts.push(['Loop source', `${loop.length_bars}-bar cycle from bar ${loop.start_bar}${at}`]);
    facts.push(['Loop cleanliness', `${fmt.num(loop.cleanliness * 100, 0)}%${loop.has_fill ? ' · contains a fill' : ''}`]);
  }
  if (block.fade && block.fade !== 'none') {
    facts.push(['Envelope', block.fade === 'out' ? 'Fades out across the block' : 'Fades in across the block']);
  }

  const levels = STEM_NAMES.map((stem) => {
    const level = Number(block.stem_levels?.[stem] ?? 0);
    const state = laneState(level, block.fade);
    return `${stem} ${state === 'off' ? '—' : `${fmt.num(level * 100, 0)}%`}`;
  }).join(' · ');
  facts.push(['Stems', levels]);

  // Pitch: only surface it when the block actually moves something (custom
  // sections), so ordinary source/generated blocks keep a clean spec table.
  const sectionPitch = Number(block.section_pitch) || 0;
  const pitched = STEM_NAMES
    .map((stem) => [stem, Number(block.stem_pitch?.[stem]) || 0])
    .filter(([, v]) => v !== 0)
    .map(([stem, v]) => `${stem} ${v > 0 ? '+' : ''}${fmt.num(v, 0)}st`);
  if (sectionPitch) pitched.unshift(`whole section ${sectionPitch > 0 ? '+' : ''}${fmt.num(sectionPitch, 0)}st`);
  if (pitched.length) facts.push(['Pitch', pitched.join(' · ')]);

  return h('div.blk-inspector', null, [
    h('div.ins-head', null, [
      h('span.ins-name', null, block.name),
      h('span', { class: `ins-tag ${generated ? 'gen' : 'src'}` }, generated ? 'Generated' : 'Off the record'),
      h('span.topbar-spacer'),
      overrideKey
        ? h('div.field', { style: { minWidth: 'var(--metric-qbar)' } }, [
            h('label', null, 'Bars'),
            h('div.input', null, [
              h('input', {
                type: 'number',
                min: '1',
                step: '1',
                value: String(block.span_bars),
                'aria-label': `${block.name} bar count`,
                on: {
                  change: (event) => {
                    const parsed = parseInt(event.target.value, 10);
                    if (!Number.isFinite(parsed) || parsed < 1) {
                      event.target.value = String(block.span_bars);
                      return;
                    }
                    onBarsChange?.(overrideKey, parsed, block);
                  },
                },
              }),
              h('span.unit', null, 'bars'),
            ]),
          ])
        : null,
    ]),
    h('table.spec', null,
      h('tbody', null, facts.map(([label, value]) => h('tr', null, [
        h('td', null, label),
        h('td', null, value),
      ])))),
  ]);
}
