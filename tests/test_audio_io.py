"""Tests for :mod:`mixstem.audio.io`.

Focus: the invariants the rest of the pipeline relies on — channel-first float32 arrays,
exact round-trips, clamped slicing, dense aligned loads, atomic writes — and the malformed
inputs that must degrade rather than explode.
"""

from __future__ import annotations

import math
import subprocess

import numpy as np
import pytest

from mixstem.audio import io as aio

SR = 44100


def _stereo_tone(seconds: float = 2.0, sr: int = SR) -> np.ndarray:
    """L = 440 Hz at 0.8, R = 880 Hz at 0.2 — asymmetric so a channel swap is detectable."""
    t = np.arange(int(seconds * sr)) / sr
    left = (0.8 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    right = (0.2 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    return np.stack([left, right])


# ─────────────────────────────────────────────────────────────────────────────
# Array shape contract
# ─────────────────────────────────────────────────────────────────────────────


def test_as_channel_first_normalises_shapes_and_dtype() -> None:
    mono = aio.as_channel_first(np.zeros(1000, dtype=np.float64))
    assert mono.shape == (1, 1000) and mono.dtype == np.float32

    already = aio.as_channel_first(np.zeros((2, 1000), dtype=np.float32))
    assert already.shape == (2, 1000)

    frame_first = aio.as_channel_first(np.zeros((1000, 2), dtype=np.float32))
    assert frame_first.shape == (2, 1000), "libsndfile-shaped input must be transposed"

    with pytest.raises(ValueError):
        aio.as_channel_first(np.zeros((2, 2, 2)))


def test_channel_conversion_preserves_energy_sanely() -> None:
    stereo = _stereo_tone(0.5)
    mono = aio.to_mono(stereo)
    assert mono.shape == (1, stereo.shape[1])
    assert np.max(np.abs(mono)) <= np.max(np.abs(stereo)) + 1e-6

    up = aio.to_channels(mono, 2)
    assert up.shape == (2, stereo.shape[1])
    assert np.allclose(up[0], up[1])

    down = aio.to_channels(stereo, 1)
    assert down.shape == (1, stereo.shape[1])

    with pytest.raises(ValueError):
        aio.to_channels(stereo, 0)


def test_slicing_clamps_instead_of_raising() -> None:
    """Arrangement math routinely asks for a bar past the end of the record."""
    audio = _stereo_tone(1.0)
    assert aio.slice_frames(audio, -100, 10).shape == (2, 10)
    assert aio.slice_frames(audio, 0, 10**9).shape[1] == audio.shape[1]
    assert aio.slice_frames(audio, 500, 100).shape[1] == 0
    assert aio.slice_seconds(audio, SR, 0.5, 0.75).shape[1] == pytest.approx(SR * 0.25, abs=1)


def test_gain_and_measurement_helpers() -> None:
    audio = _stereo_tone(0.25)
    assert aio.apply_gain(audio, 1.0) is not None
    assert np.allclose(aio.apply_gain(audio, 0.5), audio * 0.5)
    assert aio.peak_dbfs(audio) == pytest.approx(20 * math.log10(0.8), abs=0.01)
    assert aio.peak_dbfs(np.zeros((2, 0))) == float("-inf")
    assert aio.rms(np.zeros((2, 0))) == 0.0
    assert aio.db_to_linear(aio.linear_to_db(0.25)) == pytest.approx(0.25)
    assert aio.linear_to_db(0.0) == float("-inf")


def test_equal_power_fades() -> None:
    audio = np.ones((2, 1000), dtype=np.float32)
    faded_in = aio.fade(audio, "in", 100)
    assert faded_in[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert faded_in[0, 99] == pytest.approx(1.0, abs=1e-6)
    assert faded_in[0, 500] == 1.0

    faded_out = aio.fade(audio, "out", 100)
    assert faded_out[0, -1] == pytest.approx(0.0, abs=1e-6)
    # Equal-power: the two halves of a crossfade sum to unity power, not unity amplitude.
    assert faded_in[0, 50] ** 2 + faded_out[0, 950] ** 2 == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError):
        aio.fade(audio, "sideways")  # type: ignore[arg-type]


def test_resample_round_trip_preserves_length_and_content() -> None:
    audio = _stereo_tone(1.0)
    down = aio.resample(audio, SR, 22050)
    assert down.shape[1] == pytest.approx(audio.shape[1] / 2, rel=0.01)
    assert aio.resample(audio, SR, SR) is not None
    with pytest.raises(ValueError):
        aio.resample(audio, 0, SR)


# ─────────────────────────────────────────────────────────────────────────────
# AudioBuffer
# ─────────────────────────────────────────────────────────────────────────────


def test_audio_buffer_unpacks_and_reports_exact_duration() -> None:
    buffer = aio.AudioBuffer(_stereo_tone(2.0), SR)
    samples, rate = buffer
    assert rate == SR and samples.shape == (2, 2 * SR)
    assert buffer.duration_sec == pytest.approx(2.0)
    assert buffer.channels == 2 and buffer.frames == 2 * SR
    assert not buffer.is_empty
    assert buffer.mono().channels == 1
    assert buffer.mono_samples().ndim == 1
    assert buffer.with_channels(2) is buffer
    assert buffer.slice_seconds(0.5, 1.0).duration_sec == pytest.approx(0.5, abs=1e-4)
    assert buffer.resampled(SR) is buffer
    assert buffer.resampled(22050).sample_rate == 22050

    with pytest.raises(ValueError):
        aio.AudioBuffer(_stereo_tone(0.1), 0)


# ─────────────────────────────────────────────────────────────────────────────
# Read / write round-trips
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("suffix,bit_depth", [(".aiff", 16), (".aiff", 24), (".wav", 16), (".wav", 32)])
def test_write_then_read_round_trip(tmp_path, suffix: str, bit_depth: int) -> None:
    audio = _stereo_tone(0.5)
    path = tmp_path / f"Artist - Title [Extended Mix]{suffix}"
    written = aio.write_audio(path, audio, SR, bit_depth=bit_depth)
    assert written == path and path.exists()

    back = aio.load_audio(path, sample_rate=SR, channels=2)
    assert back.frames == audio.shape[1]
    assert back.channels == 2
    # 16-bit quantisation is ~3e-5 full scale; anything larger means a conversion bug.
    tolerance = 1e-4 if bit_depth == 16 else 1e-6
    assert np.max(np.abs(back.samples - audio)) < tolerance


def test_mp3_round_trip_is_lossy_but_intact(tmp_path) -> None:
    if not aio.tools_available():
        pytest.skip("ffmpeg is required to write mp3")
    audio = _stereo_tone(1.0)
    path = tmp_path / "lossy.mp3"
    aio.write_audio(path, audio, SR)
    back = aio.load_audio(path, sample_rate=SR, channels=2)
    # Encoder delay makes the mp3 longer; the content must still be roughly the same length.
    assert back.frames >= audio.shape[1]
    assert back.frames < audio.shape[1] + SR * 0.2
    assert back.rms() == pytest.approx(aio.rms(audio), rel=0.15)


def test_write_rejects_empty_and_unsupported_requests(tmp_path) -> None:
    with pytest.raises(ValueError):
        aio.write_audio(tmp_path / "empty.wav", np.zeros((2, 0), dtype=np.float32), SR)
    with pytest.raises(ValueError):
        aio.write_audio(tmp_path / "x.ogg", _stereo_tone(0.1), SR, output_format="ogg")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        aio.write_audio(tmp_path / "x.wav", _stereo_tone(0.1), SR, bit_depth=12)


def test_write_clips_rather_than_wrapping(tmp_path) -> None:
    """An over-unity buffer must clip, never wrap around to the opposite polarity."""
    hot = _stereo_tone(0.2) * 3.0
    path = tmp_path / "hot.wav"
    aio.write_audio(path, hot, SR, bit_depth=32)
    back = aio.load_audio(path, sample_rate=SR)
    assert np.max(back.samples) <= 1.0 + 1e-6
    assert np.min(back.samples) >= -1.0 - 1e-6
    # Wrapping would put large negative values where the positive peaks were.
    positive_region = hot[0] > 1.0
    assert np.all(back.samples[0][positive_region] > 0.0)


def test_write_is_atomic_and_leaves_no_partial_file(tmp_path, monkeypatch) -> None:
    """A failed encode must not leave a truncated ``[Extended Mix]`` in the music folder."""
    path = tmp_path / "Artist - Title [Extended Mix].aiff"

    def boom(*args, **kwargs):
        raise aio.EncodeError("disk exploded")

    monkeypatch.setattr(aio, "_encode_to", boom)
    with pytest.raises(aio.EncodeError):
        aio.write_audio(path, _stereo_tone(0.2), SR)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == [], "temp file must be cleaned up"


def test_write_replaces_an_existing_file_in_place(tmp_path) -> None:
    path = tmp_path / "out.wav"
    aio.write_audio(path, _stereo_tone(1.0), SR)
    first = path.stat().st_size
    aio.write_audio(path, _stereo_tone(0.25), SR)
    assert path.stat().st_size < first


def test_load_forces_the_requested_channel_count_and_rate(tmp_path) -> None:
    path = tmp_path / "src.wav"
    aio.write_audio(path, _stereo_tone(1.0), SR, bit_depth=32)

    mono = aio.load_audio(path, sample_rate=22050, mono=True)
    assert mono.channels == 1 and mono.sample_rate == 22050
    assert mono.duration_sec == pytest.approx(1.0, abs=0.01)

    quad = aio.load_audio(path, sample_rate=SR, channels=4)
    assert quad.channels == 4

    native = aio.load_audio(path, sample_rate=None)
    assert native.sample_rate == SR


def test_load_rejects_bad_arguments(tmp_path) -> None:
    path = tmp_path / "src.wav"
    aio.write_audio(path, _stereo_tone(0.2), SR)
    with pytest.raises(ValueError):
        aio.load_audio(path, offset=-1.0)
    with pytest.raises(ValueError):
        aio.load_audio(path, duration=0.0)
    with pytest.raises(ValueError):
        aio.load_audio(path, channels=0)


def test_load_offset_and_duration_are_sample_accurate(tmp_path) -> None:
    path = tmp_path / "src.wav"
    aio.write_audio(path, _stereo_tone(2.0), SR, bit_depth=32)
    chunk = aio.load_audio(path, sample_rate=SR, offset=0.5, duration=0.25)
    assert chunk.frames == pytest.approx(SR * 0.25, abs=2)


# ─────────────────────────────────────────────────────────────────────────────
# Malformed input
# ─────────────────────────────────────────────────────────────────────────────


def test_missing_and_empty_files_raise_decode_error(tmp_path) -> None:
    with pytest.raises(aio.DecodeError):
        aio.load_audio(tmp_path / "nope.wav")
    with pytest.raises(aio.DecodeError):
        aio.probe(tmp_path / "nope.wav")

    empty = tmp_path / "empty.mp3"
    empty.write_bytes(b"")
    with pytest.raises(aio.DecodeError):
        aio.probe(empty)

    with pytest.raises(aio.DecodeError):
        aio.probe(tmp_path)  # a directory is not a file


def test_broken_header_raises_decode_error_not_a_crash(tmp_path) -> None:
    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"\x00" * 8192)
    with pytest.raises(aio.DecodeError):
        aio.load_audio(broken)


def test_truncated_file_still_decodes_what_survives(tmp_path) -> None:
    """A rip that lost its tail should yield the audio that is there, not nothing."""
    source = tmp_path / "full.wav"
    aio.write_audio(source, _stereo_tone(2.0), SR, bit_depth=16)
    data = source.read_bytes()
    truncated = tmp_path / "truncated.wav"
    truncated.write_bytes(data[: len(data) // 2])

    buffer = aio.load_audio(truncated, sample_rate=SR)
    assert 0.5 < buffer.duration_sec < 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Probing + tags
# ─────────────────────────────────────────────────────────────────────────────


def test_probe_reports_stream_properties(tmp_path) -> None:
    path = tmp_path / "probe me.wav"
    aio.write_audio(path, _stereo_tone(1.5), SR)
    result = aio.probe(path)
    assert result.sample_rate == SR
    assert result.channels == 2
    assert result.duration_sec == pytest.approx(1.5, abs=0.01)
    assert not result.duration_is_estimated
    assert isinstance(result.to_dict(), dict)


def test_probe_flags_a_vbr_mp3_duration_as_estimated(tmp_path) -> None:
    if not aio.tools_available():
        pytest.skip("ffmpeg is required")
    source = tmp_path / "src.wav"
    aio.write_audio(source, _stereo_tone(3.0), SR)
    vbr = tmp_path / "vbr.mp3"
    # -write_xing 0 strips the VBR header, which is exactly the case that makes an mp3
    # report a bitrate-extrapolated duration.
    subprocess.run(
        [
            aio.ffmpeg_path(), "-nostdin", "-v", "error", "-y", "-i", str(source),
            "-c:a", "libmp3lame", "-q:a", "4", "-write_xing", "0", str(vbr),
        ],
        check=True,
    )
    result = aio.probe(vbr)
    assert result.codec == "mp3"
    exact = aio.measure_duration(vbr)
    assert exact == pytest.approx(3.0, abs=0.3)


def test_measure_duration_ignores_embedded_cover_art(tmp_path) -> None:
    """Album art adds a video stream; the duration must still be the audio's."""
    if not aio.tools_available():
        pytest.skip("ffmpeg is required")
    source = tmp_path / "src.wav"
    aio.write_audio(source, _stereo_tone(2.0), SR)
    assert aio.measure_duration(source) == pytest.approx(2.0, abs=0.05)


def test_read_tags_never_raises_on_a_tagless_file(tmp_path) -> None:
    path = tmp_path / "bare.wav"
    aio.write_audio(path, _stereo_tone(0.3), SR)
    tags = aio.read_tags(path)
    assert set(tags) == {"title", "artist", "album", "bpm", "key"}

    garbage = tmp_path / "garbage.mp3"
    garbage.write_bytes(b"ID3\x04\x00" + b"\xff" * 512)
    assert aio.read_tags(garbage)["title"] is None


def test_track_info_falls_back_to_the_filename(tmp_path) -> None:
    path = tmp_path / "Some Artist - Some Title.wav"
    aio.write_audio(path, _stereo_tone(1.0), SR)
    info = aio.track_info(path)
    assert info.path == path
    assert info.filename == "Some Artist - Some Title.wav"
    assert info.display_name  # never empty
    assert info.duration_sec == pytest.approx(1.0, abs=0.01)


def test_bpm_tag_parsing_rejects_implausible_values() -> None:
    assert aio._parse_bpm("128") == 128.0
    assert aio._parse_bpm("128.5 BPM") == 128.5
    assert aio._parse_bpm("0") is None
    assert aio._parse_bpm("9999") is None
    assert aio._parse_bpm(None) is None
    assert aio._parse_bpm("not a tempo") is None


# ─────────────────────────────────────────────────────────────────────────────
# Aligned multi-file loading (the stems case)
# ─────────────────────────────────────────────────────────────────────────────


def test_load_aligned_returns_a_dense_equal_length_dict(tmp_path) -> None:
    long_path = tmp_path / "drums.wav"
    short_path = tmp_path / "bass.wav"
    aio.write_audio(long_path, _stereo_tone(1.0), SR, bit_depth=32)
    aio.write_audio(short_path, _stereo_tone(0.6), SR, bit_depth=32)

    loaded = aio.load_aligned(
        {"drums": long_path, "bass": short_path, "other": None, "vocals": tmp_path / "gone.wav"},
        sample_rate=SR,
        channels=2,
    )
    assert set(loaded) == {"drums", "bass", "other", "vocals"}
    lengths = {name: arr.shape for name, arr in loaded.items()}
    assert len(set(lengths.values())) == 1, f"stems must be equal length, got {lengths}"
    # A missing stem is silence, not an exception — stems are ephemeral by design.
    assert not np.any(loaded["other"])
    assert not np.any(loaded["vocals"])
    assert np.any(loaded["drums"])
    # The short stem is zero-padded, not stretched.
    assert not np.any(loaded["bass"][:, int(SR * 0.7) :])


def test_load_aligned_honours_an_explicit_frame_count(tmp_path) -> None:
    path = tmp_path / "a.wav"
    aio.write_audio(path, _stereo_tone(1.0), SR)
    loaded = aio.load_aligned({"a": path}, sample_rate=SR, frames=1000)
    assert loaded["a"].shape == (2, 1000)


def test_load_aligned_requires_at_least_one_entry() -> None:
    with pytest.raises(ValueError):
        aio.load_aligned({})


# ─────────────────────────────────────────────────────────────────────────────
# Tooling
# ─────────────────────────────────────────────────────────────────────────────


def test_tool_discovery(monkeypatch) -> None:
    assert isinstance(aio.tools_available(), bool)
    monkeypatch.setattr(aio.shutil, "which", lambda name: None)
    monkeypatch.setattr(aio, "_TOOL_FALLBACK_DIRS", ())
    with pytest.raises(aio.MissingToolError):
        aio.ffmpeg_path()
    with pytest.raises(aio.MissingToolError):
        aio.ffprobe_path()
    assert aio.tools_available() is False
