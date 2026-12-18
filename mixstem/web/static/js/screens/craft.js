/**
 * The Craft Bar — the top of the Arrange workbench.
 *
 * One strip holds the whole "what shape?" decision: every preset as a tiny chip,
 * plus a Tune drawer that collapses so the timeline owns the screen. It replaces
 * the old QUICK grid + TUNE tier + separate preset strip — presets and their
 * numbers are the same object, so they live in one place and the tier switch is
 * gone. (Design note, 2026-07-27: "compress up and down to give the most space.")
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState, isModified } from '../core/store.js';
import { setTemplate, toggleCraftTune, resetOverrides } from '../core/actions.js';
import { templateList, shapeText } from './quick.js';
import { tunePanel } from './tune.js';

function craftChip(template, state) {
  const selected = template.name === state.templateName;
  const dur = selected ? (state.plan?.estimated_seconds ?? null) : null;
  const shape = shapeText(template);
  return h('button.pchip', {
    type: 'button',
    role: 'tab',
    'aria-selected': selected ? 'true' : 'false',
    title: template.description || template.name,
    on: { click: () => setTemplate(template.name) },
  }, [
    template.is_default ? h('span.pchip-badge', null, 'Default') : null,
    h('span.pn', null, template.name),
    h('span.ps', null, dur ? `${shape} · ${fmt.clock(dur)}` : shape),
  ]);
}

export function craftBar() {
  const state = getState();
  const templates = templateList();
  const open = state.craftTuneOpen;
  const modified = isModified();

  return h('div.craftbar' + (open ? '.open' : ''), null, [
    h('div.craft-row', null, [
      h('div.craft-presets', { role: 'tablist', 'aria-label': 'Preset' },
        templates.map((t) => craftChip(t, state))),
      h('div.craft-divider'),
      h('button.craft-handle' + (open ? '.on' : ''), {
        type: 'button',
        'aria-expanded': open ? 'true' : 'false',
        on: { click: toggleCraftTune },
      }, [
        'Tune',
        modified ? h('span.craft-mod-dot', { title: 'Adjusted from the preset' }) : null,
        h('span.caret', null, '▾'),
      ]),
    ]),
    open ? h('div.craft-drawer', null, [
      h('div.drawer-inner', null, tunePanel()),
      modified ? h('div.drawer-foot', null, [
        h('span.mono-meta', null, `Adjusted from ${state.templateName}`),
        h('button.btn.btn-ghost.btn-sm', { type: 'button', on: { click: resetOverrides } },
          `Reset to ${state.templateName}`),
      ]) : null,
    ]) : null,
  ]);
}
