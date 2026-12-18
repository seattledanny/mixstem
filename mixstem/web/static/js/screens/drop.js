/**
 * Screen 1 — the empty state.
 *
 * MASTER-SPEC §11: title → subtitle → ONE call to action. The "or pick from
 * library ›" line below is a ghost affordance, not a second CTA competing with
 * the primary; it disappears into a disabled hint when no drive is mounted,
 * which on this machine is the common case (the library paths point at an
 * external drive).
 */

import { h } from '../core/dom.js';
import * as fmt from '../core/format.js';
import { getState } from '../core/store.js';
import { chooseTrack } from '../core/files.js';
import { loadTrackPath } from '../core/actions.js';
import { openLibraryPicker } from '../components/library.js';
import { toastError } from '../components/toast.js';
import { errorBanner } from '../components/banners.js';

export function dropScreen() {
  const state = getState();
  const drive = state.drive || {};

  const zone = h('div.dropzone', null, [
    h('h3', null, 'Nothing loaded yet'),
    h('p', null, 'Drop an audio file here to build an extended mix from its own stems. MP3, WAV, AIFF or FLAC.'),
    h('button.btn.btn-primary', { type: 'button', on: { click: choose } }, 'Choose a track'),
    h('div.hint', null, drive.mounted
      ? h('button.btn.btn-ghost.btn-sm', { type: 'button', on: { click: pickFromLibrary } },
          `or pick from library · ${fmt.count(drive.track_count)} tracks ›`)
      : h('span.mono-meta', null, driveHint(drive))),
  ]);

  // Local highlight so the zone itself reacts, on top of the window-wide overlay.
  zone.addEventListener('dragenter', () => zone.classList.add('is-hot'));
  zone.addEventListener('dragleave', () => zone.classList.remove('is-hot'));
  zone.addEventListener('drop', () => zone.classList.remove('is-hot'));

  return [
    state.editError ? errorBanner('That track did not load', state.editError) : null,
    zone,
  ];
}

function driveHint(drive) {
  if (drive.reason) return drive.reason;
  if (drive.name) return `“${drive.name}” isn't mounted — drop a file instead`;
  return 'No library drive mounted — drop a file instead';
}

async function choose() {
  try {
    const path = await chooseTrack(document.getElementById('file-fallback'));
    if (path) loadTrackPath(path);
  } catch (err) {
    toastError(err.message || 'That file could not be opened.');
  }
}

function pickFromLibrary() {
  openLibraryPicker({
    drive: getState().drive,
    onPick: (path) => loadTrackPath(path),
  });
}
