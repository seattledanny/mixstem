/**
 * "Pick from library" — reads TagDeck's library.db (mode=ro) through the API.
 *
 * Degrades in three steps, all of which are real conditions on this machine:
 *   · drive not mounted  → an empty state naming the drive, no search box
 *   · endpoint missing   → an empty state saying library browsing isn't wired
 *   · query returns 0    → empty state with a "Clear search" CTA (§11 table)
 *
 * The paths in library.db point at the DJ's external drive. When that drive is
 * unplugged the rows are still readable but the files are not, so a row is only
 * selectable when the drive reports mounted.
 */

import { h, render, debounce } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { api, ApiError } from '../core/api.js';
import { modal } from './modal.js';

const PAGE_SIZE = 60;

export function openLibraryPicker({ drive, onPick }) {
  const results = h('div.modal-list');
  const status = h('div.eyebrow', { style: { marginTop: 'var(--space-12)' } }, '');

  const search = h('input.lib-search', {
    type: 'search',
    placeholder: 'Search artist or title…',
    'aria-label': 'Search the library',
    disabled: !drive?.mounted,
  });

  const handle = modal({
    title: 'Pick from library',
    body: [search, status, results],
    actions: [h('button.btn.btn-ghost', { type: 'button', on: { click: () => handle.close() } }, 'Close')],
  });

  if (!drive?.mounted) {
    render(results, driveEmptyState(drive));
    return handle;
  }

  const run = async (query) => {
    render(results, [h('div.skeleton'), h('div.skeleton'), h('div.skeleton')]);
    status.textContent = 'Searching…';
    try {
      const data = await api.libraryTracks({ q: query, limit: PAGE_SIZE });
      const tracks = data?.tracks || [];
      status.textContent = data?.total !== undefined
        ? `${fmt.count(tracks.length)} shown of ${fmt.count(data.total)}`
        : `${fmt.count(tracks.length)} results`;

      if (!tracks.length) {
        render(results, h('div.empty', null, [
          h('h3', null, 'Nothing matches that'),
          h('p', null, 'Try a shorter search, or drop the file in directly.'),
          query
            ? h('button.btn.btn-ghost', {
                type: 'button',
                on: { click: () => { search.value = ''; run(''); } },
              }, 'Clear search')
            : null,
        ]));
        return;
      }

      render(results, tracks.map((track) => h('div.lib-row', {
        role: 'button',
        tabindex: '0',
        on: {
          click: () => { handle.close(); onPick(track.path); },
          keydown: (e) => { if (e.key === 'Enter') { handle.close(); onPick(track.path); } },
        },
      }, [
        h('span.lr-main', null, [
          track.title || fmt.basename(track.path),
          track.artist ? h('small', null, ` — ${track.artist}`) : null,
        ]),
        h('span.cell-bpm', { style: { color: fmt.bpmColorVar(track.bpm) } }, track.bpm ? fmt.num(track.bpm, 0) : '—'),
        h('span.cell-key', { style: { color: fmt.keyColorVar(track.key) } }, track.key || '—'),
        h('span.cell-time', null, fmt.clock(track.duration_sec)),
      ])));
    } catch (err) {
      status.textContent = '';
      const missing = err instanceof ApiError && err.isMissing;
      render(results, h('div.empty.is-error', null, [
        h('h3', null, missing ? 'Library browsing isn\'t available' : 'Couldn\'t read the library'),
        h('p', null, missing
          ? 'MixStem can still build an edit from any file you drop in.'
          : err.message),
        !missing ? h('button.btn.btn-secondary', { type: 'button', on: { click: () => run(search.value) } }, 'Try again') : null,
      ]));
    }
  };

  const debounced = debounce((value) => run(value), 220);
  search.addEventListener('input', () => debounced(search.value.trim()));
  search.focus();
  run('');

  return handle;
}

function driveEmptyState(drive) {
  return h('div.empty', null, [
    h('h3', null, 'No drive mounted'),
    h('p', null, drive?.name
      ? `MixStem last saw “${drive.name}”. Plug it back in to browse ${fmt.count(drive.track_count)} tracks.`
      : 'Plug in the drive that holds your library, or drop a file in directly.'),
  ]);
}
