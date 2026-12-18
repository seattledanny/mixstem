/**
 * Formatting + musical arithmetic shared by every screen.
 *
 * Every function here is null-tolerant: contracts.py scrubs NaN/±inf to null at
 * the serialisation boundary (`_f`), so the frontend receives real nulls for
 * "measurement failed" and must render an em-dash rather than "NaN".
 */

const DASH = '—';

/** Seconds → "7:24". Null-safe. */
export function clock(seconds) {
  if (seconds === null || seconds === undefined || !isFinite(seconds)) return DASH;
  const total = Math.max(0, Math.round(seconds));
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${String(s).padStart(2, '0')}`;
}

/** Seconds → "1:25.34" — splice positions need centisecond resolution. */
export function clockMs(seconds) {
  if (seconds === null || seconds === undefined || !isFinite(seconds)) return DASH;
  const safe = Math.max(0, seconds);
  const m = Math.floor(safe / 60);
  const s = safe - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, '0')}`;
}

/** Seconds → "42.7s" — the TUNE helper's unit. */
export function secs(seconds, digits = 1) {
  if (seconds === null || seconds === undefined || !isFinite(seconds)) return DASH;
  return `${seconds.toFixed(digits)}s`;
}

/** "+3:26" style signed duration delta. */
export function signedClock(seconds) {
  if (seconds === null || seconds === undefined || !isFinite(seconds)) return DASH;
  return `${seconds < 0 ? '−' : '+'}${clock(Math.abs(seconds))}`;
}

/** Number → fixed-precision string, or an em-dash for null. */
export function num(value, digits = 0) {
  if (value === null || value === undefined || !isFinite(value)) return DASH;
  return Number(value).toFixed(digits);
}

/** Bytes → "1.2 GB". */
export function bytes(n) {
  if (!n || !isFinite(n)) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB', 'TB'];
  let i = 0;
  let v = n;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i += 1; }
  return `${v.toFixed(v >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
}

/** Integer count with a thousands separator. */
export function count(n) {
  if (n === null || n === undefined || !isFinite(n)) return DASH;
  return Math.round(n).toLocaleString('en-US');
}

/** Seconds remaining → "~24s" / "~9 min". Never invents a number from null. */
export function eta(seconds) {
  if (seconds === null || seconds === undefined || !isFinite(seconds) || seconds < 0) return '';
  if (seconds < 90) return `~${Math.round(seconds)}s`;
  return `~${Math.round(seconds / 60)} min`;
}

export function plural(n, one, many) {
  return `${count(n)} ${n === 1 ? one : (many || `${one}s`)}`;
}

/**
 * Seconds per bar at `bpm` in 4/4.
 *
 * Mirrors Beatgrid.seconds_per_bar (contracts.py) including its zero-guard.
 * Beatgrid.beats_per_bar is a read-only property fixed at 4 — v0.1 is a 4/4
 * tool — so the beat count comes off the payload when present and defaults to 4.
 */
export function secondsPerBar(bpm, beatsPerBar = 4) {
  if (!bpm || bpm <= 0) return 0;
  return (60 / bpm) * (beatsPerBar || 4);
}

/** Bars → seconds at this track's tempo. The number that matters when mixing. */
export function barsToSeconds(bars, beatgrid) {
  if (!beatgrid) return null;
  const spb = beatgrid.seconds_per_bar ?? secondsPerBar(beatgrid.bpm, beatgrid.beats_per_bar);
  if (!spb) return null;
  return bars * spb;
}

/**
 * BPM tier color token · MASTER-SPEC §13. Same hex everywhere in the suite —
 * Serato users already read these as data, so the thresholds are not tunable.
 */
export function bpmColorVar(bpm) {
  if (!bpm || !isFinite(bpm)) return 'var(--bpm-unknown)';
  if (bpm < 90) return 'var(--bpm-slow)';
  if (bpm < 110) return 'var(--bpm-downtempo)';
  if (bpm < 125) return 'var(--bpm-pop)';
  if (bpm < 135) return 'var(--bpm-house)';
  if (bpm < 150) return 'var(--bpm-techno)';
  return 'var(--bpm-dnb)';
}

/** Camelot key ("8A") → wheel color token · §13. Unknown keys stay faint. */
export function keyColorVar(key) {
  if (!key) return 'var(--text-faint)';
  const match = String(key).trim().match(/^(\d{1,2})\s*([ABab])$/);
  if (!match) return 'var(--text-faint)';
  const n = parseInt(match[1], 10);
  if (!(n >= 1 && n <= 12)) return 'var(--text-faint)';
  return `var(--cam-${n}${match[2].toLowerCase()})`;
}

/** Display name for a TrackInfo payload, mirroring TrackInfo.display_name. */
export function trackTitle(track) {
  if (!track) return 'Unknown track';
  return track.title || track.filename || 'Unknown track';
}

export function trackArtist(track) {
  if (!track) return '';
  return track.artist || '';
}

/** Basename of a path, for job rows that only carry `track_path`. */
export function basename(path) {
  if (!path) return '';
  const parts = String(path).split(/[\\/]/);
  return parts[parts.length - 1] || String(path);
}

/** Strip the extension — used to preview the "<track> [Extended Mix]" name. */
export function stem(path) {
  const base = basename(path);
  const dot = base.lastIndexOf('.');
  return dot > 0 ? base.slice(0, dot) : base;
}

/**
 * The filename bracket label for a template. DJ edit-shop convention labels the
 * *kind* of edit, not the tool — a Quick Hit filed as "[Extended Mix]" is wrong
 * in a crate. Mirrors `suffix_label_for` in web/jobs.py; keep the two in sync.
 */
const SUFFIX_BY_TEMPLATE = {
  'Wedding Extended': 'Extended Mix',
  'Club Extended': 'Extended Mix',
  'Open Format': 'Extended Mix',
  'Intro Only': 'Intro Edit',
  'Quick Hit': 'Quick Hit',
  'Short Edit': 'Short Edit',
  'Intro-Outro': 'Intro-Outro',
};

export function suffixLabelFor(templateName) {
  if (!templateName) return 'Extended Mix';
  return SUFFIX_BY_TEMPLATE[templateName] || templateName;
}

/**
 * The locked output-naming convention: bracket suffix, DJ edit-shop style, so
 * edits sort next to the user's existing ones. Pass either a plain label or a
 * template name (resolved via suffixLabelFor by the caller).
 */
export function outputName(track, editLabel = 'Extended Mix', ext = 'aiff') {
  const base = stem(track?.path || track?.filename || '');
  if (!base) return `[${editLabel}].${ext}`;
  return `${base} [${editLabel}].${ext}`;
}

export { DASH };
