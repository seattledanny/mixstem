/**
 * In-browser drum machine for the Re-drum grid: a synthesised kit
 * (kick / snare / clap / hat / 808) plus a lookahead step scheduler that loops a
 * 16-step pattern in tight time and calls back on each step so the UI can sweep a
 * playhead across the grid.
 *
 * WHY synth, not samples: nothing to ship, it starts instantly, and it only has to
 * be *good enough to audition a groove* — the authoritative hits still come from the
 * engine's kit on Render edit. WHY a lookahead scheduler on the Web Audio clock and
 * not setInterval: setInterval jitters by tens of milliseconds under main-thread
 * load; scheduling every hit at an exact `AudioContext.currentTime` keeps the beat
 * rock-solid, and a small note queue drained on rAF keeps the visual sweep locked to
 * what you actually hear (the "Tale of Two Clocks" pattern).
 *
 * Deliberately standalone: it holds no DOM and no app state. Callers pass getters
 * for the live pattern/tempo and an `onStep(index)` sink for the highlight.
 */

let ctx = null;
let noiseBuffer = null;

/** Lazily create (and resume) the shared AudioContext — must be user-gesture-driven. */
function audioCtx() {
  if (!ctx) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    ctx = new Ctor();
  }
  if (ctx.state === 'suspended') ctx.resume();
  return ctx;
}

/** dB → linear amplitude. */
const gainFor = (db) => Math.pow(10, (db || 0) / 20);

/** One second of white noise, cached per context (snare/clap/hat all tap it). */
function noise(c) {
  if (noiseBuffer && noiseBuffer.sampleRate === c.sampleRate) return noiseBuffer;
  const buf = c.createBuffer(1, c.sampleRate, c.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < data.length; i += 1) data[i] = Math.random() * 2 - 1;
  noiseBuffer = buf;
  return buf;
}

/* ─── Voices ──────────────────────────────────────────────────────────────
 * Each takes (context, startTime, destinationNode, velocity 0–1). Envelopes use
 * exponentialRamp to 0.001 (never 0 — exp ramps can't reach zero) and every
 * source is stopped shortly after so nothing accumulates.
 * ────────────────────────────────────────────────────────────────────────── */

function kick(c, t, dest, vel) {
  const osc = c.createOscillator();
  const g = c.createGain();
  osc.type = 'sine';
  osc.frequency.setValueAtTime(150, t);
  osc.frequency.exponentialRampToValueAtTime(50, t + 0.11);
  g.gain.setValueAtTime(Math.max(0.0001, vel), t);
  g.gain.exponentialRampToValueAtTime(0.001, t + 0.14);
  osc.connect(g).connect(dest);
  osc.start(t);
  osc.stop(t + 0.16);
}

function eight08(c, t, dest, vel) {
  // Deeper and much longer than the kick, with a touch of pitch drop for the "boom".
  const osc = c.createOscillator();
  const g = c.createGain();
  osc.type = 'sine';
  osc.frequency.setValueAtTime(80, t);
  osc.frequency.exponentialRampToValueAtTime(42, t + 0.09);
  g.gain.setValueAtTime(Math.max(0.0001, vel * 0.95), t);
  g.gain.exponentialRampToValueAtTime(0.001, t + 0.6);
  osc.connect(g).connect(dest);
  osc.start(t);
  osc.stop(t + 0.65);
}

function snare(c, t, dest, vel) {
  // Noise crack through a bandpass, plus a short triangle "body" for the shell.
  const src = c.createBufferSource();
  src.buffer = noise(c);
  const bp = c.createBiquadFilter();
  bp.type = 'bandpass';
  bp.frequency.value = 1800;
  bp.Q.value = 0.8;
  const ng = c.createGain();
  ng.gain.setValueAtTime(Math.max(0.0001, vel * 0.7), t);
  ng.gain.exponentialRampToValueAtTime(0.001, t + 0.2);
  src.connect(bp).connect(ng).connect(dest);
  src.start(t);
  src.stop(t + 0.2);

  const osc = c.createOscillator();
  osc.type = 'triangle';
  osc.frequency.value = 180;
  const og = c.createGain();
  og.gain.setValueAtTime(Math.max(0.0001, vel * 0.45), t);
  og.gain.exponentialRampToValueAtTime(0.001, t + 0.12);
  osc.connect(og).connect(dest);
  osc.start(t);
  osc.stop(t + 0.13);
}

function clap(c, t, dest, vel) {
  // The classic clap: three fast noise bursts through a bandpass, then a longer tail.
  const bp = c.createBiquadFilter();
  bp.type = 'bandpass';
  bp.frequency.value = 1200;
  bp.Q.value = 1.1;
  bp.connect(dest);
  const bursts = [
    { at: 0, dur: 0.02, amp: 0.6 },
    { at: 0.012, dur: 0.02, amp: 0.7 },
    { at: 0.024, dur: 0.02, amp: 0.6 },
    { at: 0.036, dur: 0.13, amp: 0.9 },
  ];
  for (const b of bursts) {
    const src = c.createBufferSource();
    src.buffer = noise(c);
    const g = c.createGain();
    g.gain.setValueAtTime(Math.max(0.0001, vel * b.amp * 0.6), t + b.at);
    g.gain.exponentialRampToValueAtTime(0.001, t + b.at + b.dur);
    src.connect(g).connect(bp);
    src.start(t + b.at);
    src.stop(t + b.at + b.dur + 0.02);
  }
}

function hat(c, t, dest, vel) {
  const src = c.createBufferSource();
  src.buffer = noise(c);
  const hp = c.createBiquadFilter();
  hp.type = 'highpass';
  hp.frequency.value = 7000;
  const g = c.createGain();
  g.gain.setValueAtTime(Math.max(0.0001, vel * 0.5), t);
  g.gain.exponentialRampToValueAtTime(0.001, t + 0.05);
  src.connect(hp).connect(g).connect(dest);
  src.start(t);
  src.stop(t + 0.06);
}

const VOICES = { kick, snare, clap, hat, eight08 };

/**
 * Fire one voice immediately into the speakers — for click-to-audition a pad.
 * @param {string} row  one of kick|snare|clap|hat|eight08
 */
export function playVoice(row, { level_db = 0, velocity = 1 } = {}) {
  const fn = VOICES[row];
  if (!fn) return;
  const c = audioCtx();
  const out = c.createGain();
  out.gain.value = gainFor(level_db) * 0.9;
  out.connect(c.destination);
  fn(c, c.currentTime + 0.005, out, velocity);
  // Let the tail finish, then drop the node.
  setTimeout(() => { try { out.disconnect(); } catch { /* gone */ } }, 900);
}

/**
 * A looping step-sequencer transport.
 *
 * @param {object} opts
 * @param {() => object} opts.getPattern   → {row: number[] velocities}
 * @param {() => string[]} opts.getRows    row order to voice
 * @param {() => number} opts.getBpm       tempo (falls back to 120)
 * @param {() => number} [opts.getStepsPerBar]  grid length (default 16 = 16th notes)
 * @param {() => number} [opts.getLevelDb] master trim in dB
 * @param {(step:number) => void} [opts.onStep]  UI sink; -1 means "clear".
 * @returns {{start:()=>void, stop:()=>void, isPlaying:()=>boolean, setLevel:(db:number)=>void}}
 */
export function createTransport(opts) {
  const {
    getPattern, getRows, getBpm,
    getStepsPerBar = () => 16,
    getLevelDb = () => 0,
    onStep = null,
  } = opts;

  const LOOKAHEAD_SEC = 0.1;   // schedule this far ahead of the clock
  const TICK_MS = 25;          // how often the scheduler wakes
  let playing = false;
  let nextStep = 0;
  let nextTime = 0;
  let timer = null;
  let raf = null;
  let master = null;
  const uiQueue = [];          // {step, time} drained on rAF, in audio-clock sync

  // 16 steps to a 4/4 bar are 16th notes: stepDur = (60/bpm) * 4 / stepsPerBar.
  function stepDur() {
    const bpm = getBpm() || 120;
    const spb = getStepsPerBar() || 16;
    return (60 / bpm) * 4 / spb;
  }

  function scheduleStep(step, time) {
    const c = audioCtx();
    const pattern = getPattern() || {};
    for (const row of getRows()) {
      const steps = pattern[row];
      const vel = steps && steps[step];
      if (vel > 0) {
        const fn = VOICES[row];
        if (fn) fn(c, time, master, Math.min(1, vel / 127));
      }
    }
    uiQueue.push({ step, time });
  }

  function scheduler() {
    const c = audioCtx();
    const spb = getStepsPerBar() || 16;
    while (nextTime < c.currentTime + LOOKAHEAD_SEC) {
      scheduleStep(nextStep, nextTime);
      nextTime += stepDur();
      nextStep = (nextStep + 1) % spb;
    }
  }

  function drawLoop() {
    if (!playing) return;
    const c = audioCtx();
    while (uiQueue.length && uiQueue[0].time <= c.currentTime) {
      const { step } = uiQueue.shift();
      if (onStep) onStep(step);
    }
    raf = requestAnimationFrame(drawLoop);
  }

  function start() {
    if (playing) return;
    const c = audioCtx();
    master = c.createGain();
    master.gain.value = gainFor(getLevelDb()) * 0.85;
    master.connect(c.destination);
    playing = true;
    nextStep = 0;
    nextTime = c.currentTime + 0.08;   // a beat of headroom so the first hits aren't clipped
    scheduler();
    timer = setInterval(scheduler, TICK_MS);
    raf = requestAnimationFrame(drawLoop);
  }

  function stop() {
    if (!playing) return;
    playing = false;
    if (timer) { clearInterval(timer); timer = null; }
    if (raf) { cancelAnimationFrame(raf); raf = null; }
    uiQueue.length = 0;
    if (master) { try { master.disconnect(); } catch { /* gone */ } master = null; }
    if (onStep) onStep(-1);
  }

  function setLevel(db) {
    if (master) master.gain.value = gainFor(db) * 0.85;
  }

  return { start, stop, isPlaying: () => playing, setLevel };
}
