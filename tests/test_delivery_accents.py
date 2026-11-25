import numpy as np
import soundfile as sf

from backend.ml_engine.delivery_accents import apply_delivery


def test_sustained_chant_with_quiet_repeat_and_transient(tmp_path):
    rate = 16000
    syllable = np.sin(2*np.pi*600*np.arange(rate//2)/rate)
    names = ["Atreides", "one", "two", "three", "four", "five",
             "Atreides!", "Atreides!", "Atreides!", "Atreides!", "Bang!"]
    words = []
    track = []
    for i, name in enumerate(names):
        signal = syllable * (.25 if 6 <= i <= 8 else .03)
        if name == "Bang!":
            signal[:160] *= 10
        track.append(signal)
        words.append(dict(text=name, start_ms=i*500, end_ms=(i+1)*500,
                          duration_ms=500, typography={"wght": 450}))
    wav = tmp_path / "voices.wav"
    sf.write(wav, np.concatenate(track), rate)
    assert apply_delivery(wav, [{"words": words}]) == 3
    assert [w["text"] for w in words if w.get("delivery_scale", 1)>1] == ["Atreides!"]*3
    assert all(w["typography"]["wght"] >= 760 for w in words[6:9])
