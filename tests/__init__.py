"""Test suite for MixStem.

Contract tests live in `test_contracts.py` and are the canary for the shared interface:
if a `to_dict()` key name changes, they fail before the frontend does. Audio tests use
synthetic audio (tests/synth.py). The smoke scripts in scripts/ need a real track: set MIXSTEM_TEST_TRACK.
"""
