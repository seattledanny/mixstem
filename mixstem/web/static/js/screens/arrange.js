/**
 * Tier 3 — ARRANGE. The timeline, the block inspector, and the splice list.
 *
 * Why the two-axis layout: a plain block timeline tells you the shape but not
 * the content. The stem lanes are what catch the failure that actually ruins an
 * edit — a vocal ad-lib bleeding into the drums-only intro because a section
 * boundary was a bar off. You see it before you render, not on the dancefloor.
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState, set, renderOptions, previewReady } from '../core/store.js';
import { setOverride, playFromBlock, togglePlayback, restartPlayback, openSectionBuilder, previewEdit } from '../core/actions.js';
import * as audio from '../core/audio.js';
import { timelineView, blockInspector } from '../components/timeline.js';
import { sectionBuilder } from '../components/section-builder.js';
import { spliceList, auditionAll } from '../components/splices.js';
import { errorBanner } from '../components/banners.js';

let cancelAudition = null;
let playingToken = null;

// Keep local seam-audition state and the store's playing block honest when
// playback ends or is stopped from anywhere.
audio.onAudio((event) => {
  if (event.type === 'ended' || event.type === 'stop' || event.type === 'error') {
    if (playingToken === event.token) playingToken = null;
    // A block audition that ran to its end (or was stopped) clears the highlight.
    if (getState().playingBlock !== null && String(event.token || '').startsWith('block:')) {
      set({ playingBlock: null });
    }
  }
});

export function arrangePanel() {
  const state = getState();

  if (state.planError) {
    return [errorBanner('The arrangement could not be drawn', state.planError)];
  }

  if (!state.timeline) {
    return [h('div.timeline', null, [
      h('div.skeleton'), h('div.skeleton'), h('div.skeleton'),
    ])];
  }

  const timeline = state.timeline;
  const selected = state.selectedBlock;
  const block = selected === null ? null : timeline.blocks[selected] || null;
  const requestBody = {
    path: state.trackPath,
    template_name: state.templateName,
    overrides: state.overrides,
    ...renderOptions(),
  };

  const seamCount = Math.max(0, (timeline.blocks?.length || 0) - 1);
  const panelOpen = state.sectionPanelOpen;

  return [
    // The timeline stays visible while the builder slides in beside it (mockup
    // §5, option B). On a narrow window the two stack — the panel wraps under.
    h('div.arrange-stage' + (panelOpen ? '.with-panel' : ''), null, [
      h('div.arrange-main', null, [
        timelineView({
          timeline,
          selectedIndex: selected,
          playingIndex: state.playingBlock,
          editable: !state.planPending,
          onPlay: playFromBlock,
          onBarsChange: (key, bars) => setOverride(key, bars),
          onAddSection: (at) => openSectionBuilder(at),
          panelOpen,
        }),

        transportBar(state),

        block ? blockInspector({
          block,
          beatgrid: state.analysis?.beatgrid,
          editable: !state.planPending,
          onBarsChange: (key, bars) => setOverride(key, bars),
        }) : null,
      ]),

      panelOpen ? sectionBuilder() : null,
    ]),

    ...spliceList({
      splices: state.splices,
      seamCount,
      requestBody,
      playingToken,
      onPlayStateChange: (token) => { playingToken = token; set({}); },
      onAuditionAll: () => startAuditionAll(state.splices, requestBody),
    }),
  ];
}

/**
 * Transport under the timeline. Play/pause the current audition, restart it,
 * and a truthful "now playing" readout. Auditions the SOURCE region a block was
 * lifted from — honest for hearing the record from a spot; hearing the rendered
 * edit (generated intros, splices) is the render/preview path.
 */
function transportBar(state) {
  const playing = state.playingBlock !== null;
  const paused = playing && audio.isPaused();
  const block = playing ? state.timeline?.blocks?.[state.playingBlock] : null;
  const onPreview = previewReady();      // playback is the rendered edit, not the source

  const source = onPreview ? 'the rendered edit' : 'the record';
  const now = block
    ? h('span.tmono', null, [
        paused ? 'Paused · ' : 'Playing · ',
        h('b', { style: { color: 'var(--text)' } }, block.name),
        ` · ${source}`,
      ])
    : h('span.tmono', { style: { color: 'var(--text-faint)' } },
        onPreview
          ? 'Preview ready — click any block to hear the rendered edit from there'
          : 'Click any block to play the record from there');

  return h('div.transport', null, [
    previewButton(state),
    h('button.tbtn.primary', {
      type: 'button',
      title: playing && !paused ? 'Pause' : 'Play',
      on: { click: togglePlayback },
    }, playing && !paused ? '❚❚' : '▶'),
    h('button.tbtn', {
      type: 'button',
      title: 'Restart from this block',
      disabled: !playing,
      on: { click: restartPlayback },
    }, '↺'),
    now,
    h('div.topbar-spacer'),
    previewHint(state),
  ]);
}

/** The Preview-edit control that lives in the transport, above the arranger. */
function previewButton(state) {
  const label = state.previewPending
    ? [h('span.spinner'), ' Rendering…']
    : (previewReady() ? '↻ Re-preview' : '▶ Preview edit');
  return h('button.btn.btn-primary.btn-sm.tprev', {
    type: 'button',
    disabled: state.previewPending || !state.plan,
    title: 'Render this edit — re-drum and all — to a preview you can click through by section, and watch the playhead sweep the arranger.',
    on: { click: previewEdit },
  }, label);
}

/** Right-aligned preview status in the transport. */
function previewHint(state) {
  if (state.previewPending) {
    return h('span.tmono', { style: { color: 'var(--text-faint)' } }, 'rendering the whole edit…');
  }
  if (previewReady()) {
    return h('span.tmono', { style: { color: 'var(--accent)' } }, '● preview live on the arranger');
  }
  if (state.previewUrl && state.previewStale) {
    return h('span.tmono', { style: { color: 'var(--text-faint)' } }, 'edit changed — preview again');
  }
  return h('span.tmono', { style: { color: 'var(--text-faint)' } }, 'source audition · Preview for the real edit');
}

function startAuditionAll(splices, requestBody) {
  if (cancelAudition) {
    cancelAudition();
    cancelAudition = null;
    playingToken = null;
    set({});
    return;
  }
  cancelAudition = auditionAll(splices, requestBody, {
    onToken: (token) => { playingToken = token; set({}); },
    onDone: () => { cancelAudition = null; playingToken = null; set({}); },
  });
}

/** The right-hand summary in the ARRANGE action bar. */
export function arrangeSummary() {
  const { timeline } = getState();
  if (!timeline) return null;
  return h('span.cell-time', null,
    `${timeline.total_bars} bars · ${fmt.clock(timeline.estimated_seconds)} · ${timeline.intro_bars} in / ${timeline.outro_bars} out`);
}
