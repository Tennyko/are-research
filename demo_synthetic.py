"""Render a toy morph with generated tones and an aligned synthetic heartbeat."""

import numpy as np
import soundfile as sf

from fusion import fuse_offline
from morph_schedule import build_alpha_from_hr, synth_hr


def main():
    sr, duration = 22050, 24
    hr_start, hr_rest = 110, 65
    hr_times, hr = synth_hr(
        hr_start=hr_start, hr_rest=hr_rest, dur=duration, dt=0.1, noise=0
    )
    _, schedule = build_alpha_from_hr(hr_times, hr, hr_start, hr_rest)

    time = np.arange(duration * sr) / sr
    beat_phase = np.cumsum(np.interp(time, hr_times, hr)) / (60 * sr)
    beat_index = np.floor(beat_phase)
    s1_times = time[np.flatnonzero(np.diff(beat_index, prepend=-1))]
    since_beat = time - s1_times[beat_index.astype(int)]

    music = sum(0.06 * np.sin(2 * np.pi * hz * time) for hz in (220, 330, 550))
    music *= 0.25 + 0.75 * np.exp(-7 * since_beat)

    s2 = np.maximum(0, since_beat - 0.24)
    heartbeat = 0.24 * np.exp(-38 * since_beat) * np.sin(2 * np.pi * 58 * since_beat)
    heartbeat += 0.13 * np.exp(-50 * s2) * np.sin(2 * np.pi * 75 * s2)

    alpha = np.interp(time, schedule["t"], schedule["alpha"])
    mix = fuse_offline(
        music, sr, heartbeat, s1_times, alpha,
        params={"perc_fade": 0.85, "eq_strength": 0.80, "music_recede": 0.70},
        verbose=False,
    )
    assert mix.shape == music.shape and np.isfinite(mix).all()
    assert alpha[-1] > alpha[0] and not np.allclose(mix, music)

    sf.write("demo-input.wav", music, sr)
    sf.write("demo-morph.wav", mix, sr)
    print("Wrote demo-input.wav and demo-morph.wav (24 seconds, synthetic signals).")


if __name__ == "__main__":
    main()
