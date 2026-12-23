"""Smoke tests for the RMS-based noise level computation."""

import numpy as np

from stfu.audio.processor import NoiseProcessor


class FakeFrame:
    """Minimal stand-in for an av.AudioFrame exposing to_ndarray()."""

    def __init__(self, samples: np.ndarray) -> None:
        self._samples = samples

    def to_ndarray(self) -> np.ndarray:
        return self._samples


def _level_for(samples: np.ndarray) -> float:
    proc = NoiseProcessor()
    proc.recv(FakeFrame(samples))
    return proc.level


def test_silence_is_quiet():
    level = _level_for(np.zeros(1024, dtype=np.float32))
    assert level < 0.01


def test_loud_is_louder_than_quiet():
    quiet = _level_for(np.full(1024, 0.05, dtype=np.float32))
    loud = _level_for(np.full(1024, 0.9, dtype=np.float32))
    assert loud > quiet


def test_level_is_capped():
    level = _level_for(np.ones(1024, dtype=np.float32))
    assert level <= 1.5


def test_int16_input_is_normalized():
    # Values well above 1.0 should be treated as int16 and scaled down.
    level = _level_for(np.full(1024, 16000.0, dtype=np.float32))
    assert 0.0 < level <= 1.5
