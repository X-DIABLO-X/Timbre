import numpy as np
import pytest

from backend.ml_engine.generate_dune_cwi_v2 import detect_card_acoustic_onset


@pytest.mark.parametrize("speech_ms", [0, 600, 800])
def test_long_first_word_ignores_a_short_transient(speech_ms: int) -> None:
    sr = 16_000
    ms = sr // 1000
    audio = np.zeros(1000 * ms, dtype=np.float32)

    for start, duration, amplitude in [(40, 30, 0.3), (speech_ms, 100, 0.1)]:
        index = start * ms
        samples = np.arange(duration * ms)
        audio[index:index + len(samples)] += amplitude * np.sin(2 * np.pi * 250 * samples / sr)

    assert detect_card_acoustic_onset(audio, sr, 0, 860) == speech_ms
