/**
 * The Edit view — screens 1, 2, 3, 4, 5 and 7 of the mockup, in one surface.
 *
 * The three control tiers are progressive disclosure of ONE object, not three
 * screens: QUICK picks the shape, TUNE edits its numbers, ARRANGE shows what
 * those numbers built. You never leave the screen to go deeper, which is why
 * the segmented control lives in the header of this view and the track card,
 * banners and action bar are shared across all three.
 */

import { h, infoTip } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState, activeWarnings, isBlocked } from '../core/store.js';
import {
  startRender, previewIntro, unloadTrack,
  dismissWarning, applyWarningAction,
} from '../core/actions.js';
import * as audio from '../core/audio.js';
import { api } from '../core/api.js';
import { trackCard } from '../components/trackcard.js';
import { bannerList, errorBanner } from '../components/banners.js';
import { modal } from '../components/modal.js';
import { toast, toastError } from '../components/toast.js';
import { dropScreen } from './drop.js';
import { analysisScreen, loadingScreen } from './analysis.js';
import { craftBar } from './craft.js';
import { arrangePanel, arrangeSummary } from './arrange.js';
import { redrumPanel } from '../components/redrum.js';

const OUTPUT_NAME_TIP =
  'Bracket-suffix naming matches the DJ edit-shop convention (Crooklyn Clan, DJcity) so these sort next to your existing edits.';

export function editView() {
  const state = getState();

  if (state.bootError) {
    return errorBanner('MixStem\'s engine is not answering', state.bootError, {
      onRetry: () => window.location.reload(),
    });
  }

  switch (state.phase) {
    case 'empty':     return dropScreen();
    case 'loading':   return loadingScreen();
    case 'analysing': return analysisScreen();
    case 'error':     return errorState(state);
    case 'ready':     return readyState(state);
    default:          return dropScreen();
  }
}

function errorState(state) {
  return [
    errorBanner('That track could not be prepared', state.editError || 'Unknown failure.', {
      onRetry: () => unloadTrack(),
    }),
    h('div.empty', null, [
      h('h3', null, 'Nothing loaded'),
      h('p', null, 'Drop another track to try again.'),
      h('button.btn.btn-primary', { type: 'button', on: { click: unloadTrack } }, 'Start over'),
    ]),
  ];
}

function readyState(state) {
  const warnings = activeWarnings();
  const sectionCount = state.analysis?.sections?.sections?.length || 0;
  const subtitle = [state.track?.artist, sectionCount ? `${sectionCount} sections detected` : null]
    .filter(Boolean).join(' · ');

  return [
    bannerList(warnings, {
      onAction: (actionId) => {
        const warning = warnings.find((w) => (ACTION_OWNER[actionId] || []).includes(w.code)) || warnings[0];
        applyWarningAction(actionId, warning);
      },
      onDismiss: dismissWarning,
    }),

    trackCard({
      track: state.track,
      beatgrid: state.analysis?.beatgrid,
      subtitle,
      playing: audio.playingToken() === 'preview:intro',
      onPlay: previewIntro,
      trailing: h('button.btn.btn-ghost.btn-sm', { type: 'button', on: { click: unloadTrack } }, 'Change'),
    }),

    // The Craft Bar (presets + collapsible tune) sits at the top; the workbench
    // — timeline, transport, splices — is the rest of the screen. One surface,
    // no tier switch (design note, 2026-07-27).
    craftBar(),
    h('div', { style: { marginTop: 'var(--space-16)' } }, arrangePanel()),
    h('div', { style: { marginTop: 'var(--space-16)' } }, redrumPanel()),
    actionBar(state),
  ];
}

/** Which warning code each banner action belongs to, so the right one is passed back. */
const ACTION_OWNER = {
  per_section_grids: ['tempo_drift'],
  skip: ['tempo_drift'],
  reanalyse: ['low_confidence'],
};

function actionBar(state) {
  const blocked = isBlocked();
  const busy = state.planPending;
  const renderLabel = blocked ? 'Blocked — choose a fallback' : 'Render edit';

  const buttons = [
    h('button.btn.btn-primary', {
      type: 'button',
      disabled: blocked || busy || !state.plan,
      title: blocked ? 'Resolve the banner above, or skip this track.' : null,
      on: { click: startRender },
    }, renderLabel),
    h('button.btn.btn-secondary', {
      type: 'button',
      disabled: !state.plan,
      on: { click: () => openSavePreset(state) },
    }, 'Save as preset…'),
  ];

  return h('div.actionbar', null, [
    ...buttons,
    h('div.topbar-spacer'),
    busy ? h('span.mono-meta', null, [h('span.spinner'), ' rebuilding…']) : null,
    summaryFor(state),
  ]);
}

function summaryFor(state) {
  const format = state.settings?.output_format || 'aiff';
  const label = fmt.suffixLabelFor(state.plan?.template_name || state.templateName);
  return h('div.row', { style: { alignItems: 'center', gap: 'var(--space-16)' } }, [
    arrangeSummary(),
    h('span.cell-time', null, [
      'Output → ',
      h('b', null, fmt.outputName(state.track, label, format)),
      ' ',
      infoTip(OUTPUT_NAME_TIP),
    ]),
  ]);
}

/** Save the current overrides as a reusable arrangement (arrangements table). */
function openSavePreset(state) {
  const input = h('input', {
    type: 'text',
    value: `${state.templateName} (mine)`,
    'aria-label': 'Preset name',
  });

  const handle = modal({
    title: 'Save as preset',
    body: h('div.field', null, [
      h('label', null, 'Preset name'),
      h('div.input', null, [input]),
      h('div.helper', null, `Based on ${state.templateName}. Saves the bar counts you changed, not the track.`),
    ]),
    actions: [
      h('button.btn.btn-ghost', { type: 'button', on: { click: () => handle.close() } }, 'Cancel'),
      h('button.btn.btn-primary', { type: 'button', on: { click: save } }, 'Save preset'),
    ],
  });

  async function save() {
    const name = input.value.trim();
    if (!name) { input.focus(); return; }
    try {
      await api.savePreset({ name, based_on: state.templateName, params: state.overrides });
      toast(`Saved “${name}”`);
      handle.close();
    } catch (err) {
      toastError(err.message || 'That preset could not be saved.');
    }
  }
}
