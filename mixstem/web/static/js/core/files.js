/**
 * Getting a real filesystem path out of the user.
 *
 * This is the one genuinely awkward part of a pywebview app. WKWebView's File
 * objects have no `.path`, so a dragged file is bytes-in-the-browser, not a
 * path — but MixStem's whole pipeline is keyed on the source path (ARCHITECTURE
 * §3: path is the canonical key, never a rowid). Three routes, best first:
 *
 *   1. `window.pywebview.api.pick_file()` — native dialog in the host process.
 *      Returns the real path. Zero copying. Preferred whenever available.
 *   2. `POST /api/pick-file` — the same dialog driven from Flask, for the dev
 *      server where `window.pywebview` doesn't exist.
 *   3. `POST /api/upload` — the file's bytes are copied into MixStem's cache
 *      and the copy's path comes back. This is the drag-and-drop path, and the
 *      fallback when no dialog is reachable.
 *
 * Some pywebview builds DO decorate dropped files with a path (they expose the
 * drop through the native layer). We check for it and skip the copy if so.
 */

import { api, ApiError, upload } from './api.js';

export const AUDIO_EXTENSIONS = ['.mp3', '.wav', '.aiff', '.aif', '.flac', '.m4a', '.ogg', '.aac', '.wma'];

/** True when a filename looks like something ffmpeg will decode. */
export function isAudioName(name) {
  if (!name) return false;
  const lower = String(name).toLowerCase();
  return AUDIO_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

/** Does this drag carry files at all? Used to suppress the overlay on text drags. */
export function dragHasFiles(event) {
  const types = event.dataTransfer?.types;
  if (!types) return false;
  return Array.from(types).includes('Files');
}

/**
 * Turn a dropped/picked File into a server-side path.
 *
 * @param {File} file
 * @param {(fraction:number)=>void} [onProgress]
 * @returns {Promise<string>} absolute path on the host filesystem
 */
export async function resolveFilePath(file, onProgress = null) {
  if (!file) throw new Error('No file was dropped.');
  if (!isAudioName(file.name)) {
    throw new Error(`${file.name} isn't an audio file MixStem can read. Try MP3, WAV, AIFF or FLAC.`);
  }
  // Some hosts (Electron, certain pywebview builds) hand over the real path.
  if (typeof file.path === 'string' && file.path) return file.path;

  const result = await upload(file, onProgress);
  if (!result?.path) throw new ApiError('Upload succeeded but no path came back.', { status: 200 });
  return result.path;
}

/** Extract the first audio file from a drop event, or null. */
export function firstAudioFile(event) {
  const files = Array.from(event.dataTransfer?.files || []);
  if (!files.length) return null;
  return files.find((f) => isAudioName(f.name)) || files[0];
}

/**
 * Open a file chooser and return a path, or null if the user cancelled.
 *
 * @param {HTMLInputElement} fallbackInput  the hidden <input type=file>
 */
export async function chooseTrack(fallbackInput) {
  // Route 1 — native dialog through the pywebview bridge.
  const bridge = window.pywebview?.api;
  if (bridge && typeof bridge.pick_file === 'function') {
    try {
      const picked = await bridge.pick_file();
      if (!picked) return null;
      return Array.isArray(picked) ? (picked[0] ?? null) : picked;
    } catch (err) {
      console.warn('[mixstem] pywebview pick_file failed, falling back', err);
    }
  }

  // Route 2 — the same dialog, driven from Flask.
  try {
    const result = await api.pickFile();
    if (result && Object.prototype.hasOwnProperty.call(result, 'path')) {
      return result.path || null;
    }
  } catch (err) {
    if (!(err instanceof ApiError) || !err.isMissing) {
      console.warn('[mixstem] native file picker failed, falling back to upload', err);
    }
  }

  // Route 3 — browser picker + upload.
  return chooseViaInput(fallbackInput);
}

function chooseViaInput(input) {
  if (!input) return Promise.resolve(null);
  return new Promise((resolve, reject) => {
    let settled = false;
    const finish = (value) => {
      if (settled) return;
      settled = true;
      input.removeEventListener('change', onChange);
      window.removeEventListener('focus', onFocus);
      resolve(value);
    };
    const onChange = async () => {
      const file = input.files?.[0];
      input.value = '';                  // allow re-picking the same file
      if (!file) return finish(null);
      try {
        finish(await resolveFilePath(file));
      } catch (err) {
        settled = true;
        input.removeEventListener('change', onChange);
        window.removeEventListener('focus', onFocus);
        reject(err);
      }
    };
    // A cancelled native picker fires no event at all; window focus returning
    // with no selection is the only signal we get.
    const onFocus = () => setTimeout(() => { if (!input.files?.length) finish(null); }, 400);

    input.addEventListener('change', onChange);
    window.addEventListener('focus', onFocus, { once: true });
    input.click();
  });
}

/**
 * Wire whole-window drag-and-drop.
 *
 * WHY window-level and not just the dropzone: once a track is loaded the
 * dropzone is gone, but dropping a second track must still work — that is how
 * you build a batch. The overlay is the affordance in that case.
 *
 * @param {HTMLElement} overlay
 * @param {(file:File)=>void} onFile
 */
export function installDropTarget(overlay, onFile) {
  let depth = 0;

  const showOverlay = (visible) => {
    if (visible) overlay.removeAttribute('hidden');
    else overlay.setAttribute('hidden', '');
  };

  window.addEventListener('dragenter', (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    depth += 1;
    showOverlay(true);
  });

  window.addEventListener('dragover', (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = 'copy';
  });

  window.addEventListener('dragleave', (e) => {
    if (!dragHasFiles(e)) return;
    depth = Math.max(0, depth - 1);
    if (depth === 0) showOverlay(false);
  });

  window.addEventListener('drop', (e) => {
    if (!dragHasFiles(e)) return;
    e.preventDefault();
    depth = 0;
    showOverlay(false);
    const file = firstAudioFile(e);
    if (file) onFile(file);
  });
}
