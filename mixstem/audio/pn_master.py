#!/usr/bin/env python3
"""
ReadySet — PN-Match prototype mastering chain.

End-to-end DSP chain that replicates Platinum Notes' default preset, fitted
from the official .pntemplate XML + 102 measured pairs.

CHAIN (in order):
    1. Loudness analysis (skip if < -36 LUFS)
    2. Intersample peak repair (4x oversample, if input ≥ -14 LUFS)
    3. 4-band UPWARD multiband expansion (95/550/5500 Hz crossovers)
    4. Gentle Warmth saturation (soft-clip + post-LPF shelf)
    5. Loudness normalize to -11.5 LUFS
    6. True-peak limit at -0.6 dBTP

USAGE:
    # Process a single file
    python prototype_pn_chain.py input.mp3 -o output.mp3

    # Batch — process all tracks in before/ into readyset_output/
    python prototype_pn_chain.py --batch ~/Documents/PN\\ Analysis/

    # Compare to PN output (runs analyze_pn.py with readyset_output as "after")
    python prototype_pn_chain.py --batch ~/Documents/PN\\ Analysis/ --compare
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf
import pyloudnorm as pyln
from scipy import signal


def _ffmpeg() -> str:
    """Cross-platform ffmpeg binary — MixStem's resolver first (bundled / PATH on
    Windows + Mac), then a bare 'ffmpeg' fallback so this module stays importable
    even if the resolver is unavailable."""
    try:
        from .io import ffmpeg_path
        return ffmpeg_path()
    except Exception:
        return "ffmpeg"
from tqdm import tqdm


# ─────────────────────────────────────────────────────────────────────────────
# Fitted Platinum Notes parameters (locked 2026-05-27)
# ─────────────────────────────────────────────────────────────────────────────

PN_PARAMS = {
    "analysis_floor_lufs": -36.0,
    "peak_repair_trigger_lufs": -14.0,
    "peak_repair_threshold_pct": 0.997,
    "peak_repair_headroom_db": 1.5,
    "expander_crossovers_hz": [95.0, 550.0, 5500.0],
    "expander_bands": [
        # (threshold_db, ratio, attack_ms, release_ms, headroom_db)
        # Tuned 2026-05-27: ratios reduced from template values because our DIY envelope
        # follower engages more aggressively than PN's. Template defaults: 1.1/1.1/1.2/1.2
        (-22.0, 1.05, 70.0, 120.0, 4.5),
        (-21.0, 1.05, 50.0, 120.0, 4.5),
        (-24.0, 1.15, 30.0, 160.0, 4.5),
        (-24.0, 1.15, 20.0, 160.0, 4.5),
    ],
    "saturation_drive_db": 3.0,
    "saturation_wet_mix": 0.025,
    "saturation_post_shelf_db": -1.2,  # was -0.3; PN cuts highs more aggressively
    "saturation_shelf_freq_hz": 6000.0,  # was 8000; lower freq catches more of the rolloff
    "target_lufs": -11.7,   # iter 11: -0.2 to flatten uniform offset
    "true_peak_db": -0.9,   # iter 11: tighter peak control
}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Intersample peak repair
# ─────────────────────────────────────────────────────────────────────────────

def intersample_peak_repair(audio: np.ndarray, sr: int,
                             threshold_pct: float = 0.997,
                             headroom_db: float = 1.5) -> np.ndarray:
    """4x oversample, detect peaks above threshold, soft-knee reduce.
    audio shape: (samples, channels)"""
    target_peak = threshold_pct * (10 ** (-headroom_db / 20))

    # Oversample
    upsampled = signal.resample_poly(audio, 4, 1, axis=0)
    max_peak = float(np.max(np.abs(upsampled)))

    if max_peak <= target_peak:
        return audio  # nothing to fix

    # Soft-knee gain reduction
    reduction_db = 20 * np.log10(target_peak / max_peak)
    gain = 10 ** (reduction_db / 20)
    return audio * gain


# ─────────────────────────────────────────────────────────────────────────────
# Stage 3 — 4-band upward multiband expander
# ─────────────────────────────────────────────────────────────────────────────

def linkwitz_riley_crossover(audio: np.ndarray, sr: int,
                              freq_hz: float, order: int = 4):
    """LR4 = cascaded 2x Butterworth 2nd-order. Returns (low, high)."""
    # LR4 is two Butterworth 2nd-order filters cascaded
    sos_lp = signal.butter(2, freq_hz, btype="low",  fs=sr, output="sos")
    sos_hp = signal.butter(2, freq_hz, btype="high", fs=sr, output="sos")
    # Apply twice (LR4 = Butterworth² so phase aligns)
    low  = signal.sosfilt(sos_lp, signal.sosfilt(sos_lp, audio, axis=0), axis=0)
    high = signal.sosfilt(sos_hp, signal.sosfilt(sos_hp, audio, axis=0), axis=0)
    return low, high


def split_4_bands(audio: np.ndarray, sr: int, crossovers_hz: list):
    """Split into 4 bands using cascaded LR4 crossovers."""
    low_mid, hi_side = linkwitz_riley_crossover(audio, sr, crossovers_hz[1])
    low, low_mid = linkwitz_riley_crossover(low_mid, sr, crossovers_hz[0])
    high_mid, high = linkwitz_riley_crossover(hi_side, sr, crossovers_hz[2])
    return [low, low_mid, high_mid, high]


def envelope_follower(audio_mono: np.ndarray, sr: int,
                      attack_ms: float, release_ms: float) -> np.ndarray:
    """RMS-based envelope with separate attack/release time constants."""
    rms = np.sqrt(np.abs(audio_mono) ** 2 + 1e-12)
    attack_coef  = np.exp(-1.0 / (sr * attack_ms  / 1000.0))
    release_coef = np.exp(-1.0 / (sr * release_ms / 1000.0))

    env = np.zeros_like(rms)
    state = rms[0]
    for i in range(len(rms)):
        coef = attack_coef if rms[i] > state else release_coef
        state = coef * state + (1 - coef) * rms[i]
        env[i] = state
    return env


def upward_expand_band(band: np.ndarray, sr: int,
                       threshold_db: float, ratio: float,
                       attack_ms: float, release_ms: float,
                       headroom_db: float) -> np.ndarray:
    """Apply upward expansion to one band.
    When envelope < threshold, INCREASE gain to pull signal up.
    Soft-knee between threshold and (threshold + headroom).
    band shape: (samples, channels)"""
    # Use mono envelope for stereo-linked gain
    mono = band.mean(axis=1) if band.ndim > 1 else band
    env = envelope_follower(np.abs(mono), sr, attack_ms, release_ms)

    env_db = 20 * np.log10(env + 1e-12)
    knee_top_db = threshold_db + headroom_db

    # Compute gain in dB per sample
    gain_db = np.zeros_like(env_db)

    # Below threshold: full expansion
    below = env_db < threshold_db
    gain_db[below] = (threshold_db - env_db[below]) * (ratio - 1.0)

    # In knee region [threshold, threshold + headroom]: smooth ramp
    in_knee = (env_db >= threshold_db) & (env_db < knee_top_db)
    knee_pos = (knee_top_db - env_db[in_knee]) / headroom_db  # 0→1 from top to threshold
    full_expand = (threshold_db - env_db[in_knee]) * (ratio - 1.0)
    # Smooth interpolation (knee_pos² for cosine-like soft transition)
    gain_db[in_knee] = full_expand * (knee_pos ** 2)

    # Above knee top: no expansion
    # gain_db stays 0

    gain_linear = 10 ** (gain_db / 20)
    if band.ndim > 1:
        gain_linear = gain_linear[:, np.newaxis]
    return band * gain_linear


def multiband_upward_expand(audio: np.ndarray, sr: int,
                             crossovers_hz: list, bands_params: list) -> np.ndarray:
    """Full 4-band upward expansion pipeline."""
    bands = split_4_bands(audio, sr, crossovers_hz)
    processed = [
        upward_expand_band(b, sr, *params)
        for b, params in zip(bands, bands_params)
    ]
    return sum(processed)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 4 — Gentle Warmth saturation
# ─────────────────────────────────────────────────────────────────────────────

def soft_saturate(audio: np.ndarray, drive_db: float = 3.0,
                   wet_mix: float = 0.06) -> np.ndarray:
    """Parallel saturation — mostly dry signal with subtle harmonic content.
    Preserves crest factor (peaks barely touched) while adding warmth.

    PN measured: 0.00 dB crest delta + ±0.25 dB EQ shape from saturation.
    Only achievable with PARALLEL processing — full saturation always squashes."""
    drive_linear = 10 ** (drive_db / 20)
    biased = audio * drive_linear + 0.01  # slight DC offset → even harmonics
    saturated = np.tanh(biased)
    # Remove DC offset that the bias introduced
    saturated -= np.mean(saturated, axis=0, keepdims=True)
    # Compensate for drive gain
    saturated /= drive_linear
    # Parallel mix — dry dominant, wet adds harmonics
    return audio * (1 - wet_mix) + saturated * wet_mix


def high_shelf_filter(audio: np.ndarray, sr: int,
                       freq_hz: float, gain_db: float) -> np.ndarray:
    """Simple high-shelf filter."""
    # Biquad high-shelf (RBJ cookbook)
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq_hz / sr
    cos_w0 = np.cos(w0)
    sin_w0 = np.sin(w0)
    S = 1.0  # shelf slope
    alpha = sin_w0 / 2 * np.sqrt((A + 1/A) * (1/S - 1) + 2)
    beta = 2 * np.sqrt(A) * alpha

    b0 =    A * ((A+1) + (A-1)*cos_w0 + beta)
    b1 = -2*A * ((A-1) + (A+1)*cos_w0)
    b2 =    A * ((A+1) + (A-1)*cos_w0 - beta)
    a0 =        (A+1) - (A-1)*cos_w0 + beta
    a1 =    2 * ((A-1) - (A+1)*cos_w0)
    a2 =        (A+1) - (A-1)*cos_w0 - beta

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1/a0, a2/a0])
    return signal.lfilter(b, a, audio, axis=0)


def low_shelf_filter(audio, sr, freq_hz, gain_db):
    """RBJ cookbook low-shelf biquad."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq_hz / sr
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / 2 * np.sqrt((A + 1/A) + 2)
    beta = 2 * np.sqrt(A) * alpha
    b0 =    A * ((A+1) - (A-1)*cos_w0 + beta)
    b1 =  2*A * ((A-1) - (A+1)*cos_w0)
    b2 =    A * ((A+1) - (A-1)*cos_w0 - beta)
    a0 =        (A+1) + (A-1)*cos_w0 + beta
    a1 =   -2 * ((A-1) + (A+1)*cos_w0)
    a2 =        (A+1) + (A-1)*cos_w0 - beta
    return signal.lfilter(np.array([b0, b1, b2]) / a0, np.array([1.0, a1/a0, a2/a0]), audio, axis=0)


def peaking_filter(audio, sr, freq_hz, gain_db, q=1.5):
    """RBJ cookbook peaking biquad — parametric EQ band."""
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq_hz / sr
    cos_w0, sin_w0 = np.cos(w0), np.sin(w0)
    alpha = sin_w0 / (2 * q)
    b0 = 1 + alpha * A
    b1 = -2 * cos_w0
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * cos_w0
    a2 = 1 - alpha / A
    return signal.lfilter(np.array([b0, b1, b2]) / a0, np.array([1.0, a1/a0, a2/a0]), audio, axis=0)


def apply_warmth(audio: np.ndarray, sr: int) -> np.ndarray:
    audio = soft_saturate(
        audio,
        PN_PARAMS["saturation_drive_db"],
        PN_PARAMS["saturation_wet_mix"],
    )
    # Corrective EQ — tightens our match to PN's measured curve (iter 10)
    audio = low_shelf_filter(audio, sr, 120.0, -0.7)        # bass boom 32-120 Hz
    audio = peaking_filter(audio, sr, 200.0, -0.4, q=1.5)   # narrow 200 Hz spike
    audio = peaking_filter(audio, sr, 280.0, -0.4, q=1.2)   # 280 Hz mud (kept narrower)
    audio = high_shelf_filter(audio, sr, 1500.0, -0.4)      # upper-mid tilt (was 2500)
    audio = peaking_filter(audio, sr, 5000.0, -0.2, q=1.5)  # 4-6 kHz bump (eased)
    audio = high_shelf_filter(
        audio, sr,
        PN_PARAMS["saturation_shelf_freq_hz"],
        PN_PARAMS["saturation_post_shelf_db"],
    )
    return audio


# ─────────────────────────────────────────────────────────────────────────────
# Stage 5+6 — Loudness normalize + true-peak limit (via ffmpeg)
# ─────────────────────────────────────────────────────────────────────────────

def loudnorm_and_limit_via_ffmpeg(in_path: Path, out_path: Path,
                                    target_lufs: float, true_peak_db: float):
    """ffmpeg loudnorm two-pass for accurate target hit + alimiter.

    Pass 1: measure integrated loudness, true peak, LRA, threshold.
    Pass 2: apply with measured values + linear=true (skips dynamic processing,
            preserves crest factor)."""
    import json as _json
    import re

    # Pass 1: measure
    cmd1 = [
        _ffmpeg(), "-y", "-loglevel", "info",
        "-i", str(in_path),
        "-af", f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=11:print_format=json",
        "-f", "null", "-",
    ]
    r1 = subprocess.run(cmd1, capture_output=True, text=True)
    # ffmpeg writes JSON to stderr at the end. Extract the last JSON block.
    json_match = re.search(r'(\{[^{}]*"input_i"[^{}]*\})', r1.stderr, re.DOTALL)
    if not json_match:
        raise RuntimeError(f"Could not parse loudnorm pass 1 output:\n{r1.stderr[-500:]}")
    measured = _json.loads(json_match.group(1))

    # Pass 2: apply with measured values, linear=true preserves dynamics
    af = (
        f"loudnorm=I={target_lufs}:TP={true_peak_db}:LRA=11:"
        f"measured_I={measured['input_i']}:"
        f"measured_TP={measured['input_tp']}:"
        f"measured_LRA={measured['input_lra']}:"
        f"measured_thresh={measured['input_thresh']}:"
        f"offset={measured['target_offset']}:"
        f"linear=true:print_format=summary,"
        f"alimiter=limit={10 ** (true_peak_db / 20):.4f}:level=disabled"
    )
    cmd2 = [
        _ffmpeg(), "-y", "-loglevel", "error",
        "-i", str(in_path),
        "-af", af,
        "-ar", "44100",
        "-b:a", "320k",
        str(out_path),
    ]
    subprocess.run(cmd2, check=True)


# ─────────────────────────────────────────────────────────────────────────────
# Full chain
# ─────────────────────────────────────────────────────────────────────────────

def process_track(in_path: Path, out_path: Path,
                  intermediate_dir: Path = None) -> dict:
    """Run full PN-Match chain on a single file. Returns summary stats."""
    audio, sr = librosa.load(str(in_path), sr=None, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=0)
    audio = audio.T  # shape (samples, channels)

    meter = pyln.Meter(sr)
    in_lufs = float(meter.integrated_loudness(audio))

    if in_lufs < PN_PARAMS["analysis_floor_lufs"]:
        return {"skipped": True, "reason": "below_floor", "in_lufs": in_lufs}

    # Stage 2: intersample peak repair (conditional)
    if in_lufs >= PN_PARAMS["peak_repair_trigger_lufs"]:
        audio = intersample_peak_repair(
            audio, sr,
            threshold_pct=PN_PARAMS["peak_repair_threshold_pct"],
            headroom_db=PN_PARAMS["peak_repair_headroom_db"],
        )

    # Stage 3: 4-band upward expansion
    audio = multiband_upward_expand(
        audio, sr,
        PN_PARAMS["expander_crossovers_hz"],
        PN_PARAMS["expander_bands"],
    )

    # Stage 4: warmth saturation
    audio = apply_warmth(audio, sr)

    # Clamp to prevent ffmpeg input clipping
    audio = np.clip(audio, -0.999, 0.999)

    # Write intermediate WAV for ffmpeg loudnorm pass
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        sf.write(str(tmp_path), audio, sr, subtype="PCM_24")
        # Stage 5+6: loudness norm + true-peak limit
        loudnorm_and_limit_via_ffmpeg(
            tmp_path, out_path,
            PN_PARAMS["target_lufs"],
            PN_PARAMS["true_peak_db"],
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    # Verify output
    out_audio, out_sr = librosa.load(str(out_path), sr=None, mono=False)
    if out_audio.ndim > 1:
        out_audio = out_audio.T
    else:
        out_audio = np.stack([out_audio, out_audio], axis=1)
    out_lufs = float(pyln.Meter(out_sr).integrated_loudness(out_audio))

    return {
        "skipped": False,
        "in_lufs": in_lufs,
        "out_lufs": out_lufs,
        "lufs_delta": out_lufs - in_lufs,
        "peak_repair_applied": in_lufs >= PN_PARAMS["peak_repair_trigger_lufs"],
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="Single audio file OR analysis folder (with --batch)")
    ap.add_argument("-o", "--output", type=Path, help="Output file (single-file mode)")
    ap.add_argument("--batch", action="store_true",
                    help="Process all files in {input}/before/ → {input}/readyset_output/")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only first N files (for quick testing)")
    args = ap.parse_args()

    if args.batch:
        before = args.input / "before"
        out_dir = args.input / "readyset_output"
        out_dir.mkdir(exist_ok=True)

        files = sorted(p for p in before.iterdir() if p.suffix.lower() == ".mp3")
        if args.limit:
            files = files[:args.limit]
        print(f"Processing {len(files)} files → {out_dir}\n")

        results = []
        for f in tqdm(files, unit="track"):
            try:
                out = out_dir / f.name
                stats = process_track(f, out)
                results.append((f.name, stats))
            except Exception as e:
                print(f"  ✗ {f.name}: {e}", file=sys.stderr)
                results.append((f.name, {"error": str(e)}))

        print("\n─── Summary ───")
        ok = [r for _, r in results if not r.get("error") and not r.get("skipped")]
        if ok:
            lufs_in = np.mean([r["in_lufs"] for r in ok])
            lufs_out = np.mean([r["out_lufs"] for r in ok])
            print(f"Processed {len(ok)}/{len(results)} successfully")
            print(f"Avg input LUFS:  {lufs_in:+.2f}")
            print(f"Avg output LUFS: {lufs_out:+.2f}  (target: {PN_PARAMS['target_lufs']})")
            print(f"\nNext: run analyzer comparing PN vs ReadySet outputs:")
            print(f"  ln -snf {out_dir} {args.input}/after_readyset")
            print(f"  python analyze_pn.py {args.input}  # uses before/ + after_readyset/")
        return

    # Single-file mode
    if not args.output:
        sys.exit("--output required in single-file mode")
    stats = process_track(args.input, args.output)
    print(f"In LUFS:  {stats.get('in_lufs', 'N/A'):+.2f}")
    print(f"Out LUFS: {stats.get('out_lufs', 'N/A'):+.2f}")
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
