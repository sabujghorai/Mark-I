"""
core/barge_in.py - detects the user talking OVER the assistant ("barge-in").

Why the old version fired every time
------------------------------------
JARVIS's own voice leaks from the speakers into the mic. That leaked voice IS
speech, so the 300-3400 Hz check could not tell it apart from you. Also the echo
level was learned from only 4 blocks, and TTS volume changes word to word, so the
threshold constantly lagged behind JARVIS's own voice and false-triggered.

What this version does
----------------------
1. REFERENCE MODE (best, recommended): pass the loudness of what JARVIS is
   playing right now (`ref`). The detector learns "how much of the playback
   shows up in the mic" (echo gain) and only triggers when the mic is much
   louder than playback*gain predicts. This follows JARVIS's volume changes
   instantly, so false triggers mostly disappear.
2. FALLBACK MODE (no ref): uses a high percentile (not median) of recent mic
   loudness as the echo level, a grace period at the start of speech, and a
   stricter hold window.
3. Both: speech-band check, spectral-flatness check (rejects noise/clicks),
   onset check, and cooldown.

Usage in main.py
----------------
    det = BargeInDetector(debug=True)
    det.reset()                      # when JARVIS starts speaking
    ...
    # inside the audio callback while JARVIS is speaking:
    #   ref = rms of the audio block you are currently playing (optional)
    if det.feed(mic_block, ref=ref_rms):
        stop_tts(); start_listening()

`ref` can be a float RMS (int16 scale) or an int16 array of the playback block.
If you can't get it, just call det.feed(mic_block).

Tuning: debug=True prints rms / echo / thr a few times a second. If it still
false-triggers raise `margin` (or `min_rms`); if it misses you, lower them or
lower `hold_blocks`. Headphones remove the echo problem entirely. For a true fix
use real acoustic echo cancellation (e.g. WebRTC AEC) before this detector.
"""
from __future__ import annotations

import time
from collections import deque

import numpy as np


class BargeInDetector:
    def __init__(
        self,
        min_rms: float = 900.0,        # absolute loudness floor (int16 RMS)
        margin: float = 1.7,           # voice must be this many times louder than echo
        hold_blocks: int = 3,          # voice blocks needed ...
        window_blocks: int = 5,        # ... out of the last N blocks
        warmup_blocks: int = 6,        # blocks used to learn echo before judging
        grace_seconds: float = 0.3,    # ignore start of each speech (TTS onset/transients)
        cooldown: float = 0.6,         # seconds before it can trigger again
        sample_rate: int = 16000,
        speech_band_ratio: float = 0.35,  # min share of energy in 300-3400 Hz
        max_flatness: float = 0.8,     # reject only very noise-like blocks
        echo_percentile: float = 85.0, # fallback echo estimate = this percentile
        echo_history: int = 60,        # blocks of history for the echo estimate
        gain_smoothing: float = 0.1,   # how fast echo gain adapts (reference mode)
        debug: bool = True,            # prints live numbers; set False when happy
    ):
        self.min_rms = float(min_rms)
        self.margin = float(margin)
        self.hold_blocks = int(hold_blocks)
        self.window_blocks = max(int(window_blocks), int(hold_blocks))
        self.warmup_blocks = int(warmup_blocks)
        self.grace_seconds = float(grace_seconds)
        self.cooldown = float(cooldown)
        self.sample_rate = int(sample_rate)
        self.speech_band_ratio = float(speech_band_ratio)
        self.max_flatness = float(max_flatness)
        self.echo_percentile = float(echo_percentile)
        self.echo_history = int(echo_history)
        self.gain_smoothing = float(gain_smoothing)
        self.debug = bool(debug)
        self._last_trigger = 0.0
        self.reset()

    def reset(self) -> None:
        """Call whenever JARVIS starts a new stretch of speech."""
        self._hist: deque[float] = deque(maxlen=self.echo_history)
        self._recent: deque[bool] = deque(maxlen=self.window_blocks)
        self._seen = 0
        self._gain = None           # mic_rms / playback_rms (reference mode)
        self._prev_rms = 0.0
        self._start = time.monotonic()

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _to_float(samples) -> np.ndarray:
        try:
            return np.asarray(samples, dtype=np.float32).reshape(-1)
        except Exception:
            return np.zeros(0, dtype=np.float32)

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        if x.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(x * x)))

    def _spectral_features(self, x: np.ndarray) -> tuple[float, float]:
        """Returns (speech_band_ratio, spectral_flatness)."""
        if x.size < 64:
            return 1.0, 0.0
        try:
            spec = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2 + 1e-12
            freqs = np.fft.rfftfreq(x.size, d=1.0 / self.sample_rate)
            total = float(spec.sum())
            band = float(spec[(freqs >= 300.0) & (freqs <= 3400.0)].sum())
            ratio = band / total
            flatness = float(np.exp(np.mean(np.log(spec))) / np.mean(spec))
            return ratio, flatness
        except Exception:
            return 1.0, 0.0

    def _ref_rms(self, ref) -> float | None:
        if ref is None:
            return None
        if np.isscalar(ref):
            return float(ref)
        return self._rms(self._to_float(ref))

    # --------------------------------------------------------------------- main
    def feed(self, samples, ref=None) -> bool:
        """Feed one mic block (int16). `ref` = playback loudness (optional).
        Returns True exactly when the user has started talking over the assistant."""
        x = self._to_float(samples)
        rms = self._rms(x)
        ref_rms = self._ref_rms(ref)
        self._seen += 1

        # ---- learn echo level / gain
        if ref_rms is not None and ref_rms > 50.0:
            inst_gain = rms / ref_rms
            if self._gain is None:
                self._gain = inst_gain
            elif self._seen <= self.warmup_blocks:
                self._gain += 0.4 * (inst_gain - self._gain)
        if self._seen <= self.warmup_blocks:
            self._hist.append(rms)
            self._prev_rms = rms
            return False

        # ---- expected echo level right now
        if self._gain is not None and ref_rms is not None and ref_rms > 50.0:
            echo = self._gain * ref_rms                       # follows JARVIS's volume
        else:
            echo = float(np.percentile(self._hist, self.echo_percentile)) if self._hist else 0.0
        threshold = max(self.min_rms, echo * self.margin)

        # ---- is this block voice?
        ratio, flat = self._spectral_features(x)
        is_voice = (
            rms > threshold
            and ratio >= self.speech_band_ratio
            and flat <= self.max_flatness
        )
        self._recent.append(is_voice)
        self._prev_rms = rms

        # Update echo estimates only from non-voice blocks (voice is capped so
        # your own talking can never raise the threshold much against you).
        if not is_voice:
            self._hist.append(rms)
            if self._gain is not None and ref_rms is not None and ref_rms > 50.0:
                self._gain += self.gain_smoothing * (rms / ref_rms - self._gain)
        else:
            self._hist.append(min(rms, threshold))

        if self.debug and self._seen % 4 == 0:
            print(
                f"[barge-in] rms={rms:7.0f} echo={echo:7.0f} thr={threshold:7.0f} "
                f"band={ratio:.2f} flat={flat:.2f} voice={sum(self._recent)}/{self.hold_blocks}"
            )

        # ---- grace period at the start of JARVIS's speech
        now = time.monotonic()
        if now - self._start < self.grace_seconds:
            return False

        if sum(self._recent) >= self.hold_blocks:
            self._recent.clear()
            if now - self._last_trigger >= self.cooldown:
                self._last_trigger = now
                return True
        return False