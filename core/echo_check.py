"""
core/echo_check.py - tells JARVIS's own echo apart from YOUR voice.

BargeInDetector says "something loud is on the mic while JARVIS speaks".
That can be your voice, but on laptop speakers it can also be JARVIS's own
voice coming back into the microphone. This module checks the second case.

How: it keeps the audio that was sent to the speakers. For a block of mic
audio it finds where that speaker audio shows up in the mic signal (the
echo delay), subtracts the best matching copy, and looks at what is LEFT.
Echo leaves almost nothing; your voice leaves a lot.

It fails open: if there is not enough information, or anything goes wrong,
the barge-in is accepted, exactly as before. With headphones there is no
echo, so everything is accepted. It can only remove false triggers.
"""
from __future__ import annotations

import threading

import numpy as np


class EchoReference:

    def __init__(self, mic_rate: int = 16000, play_rate: int = 24000,
                 max_lag_s: float = 0.8, keep_s: float = 3.0):
        self._mic_rate = mic_rate
        self._play_rate = play_rate
        self._max_lag = int(max_lag_s * mic_rate)
        self._keep = int(keep_s * mic_rate)
        self._buf = np.zeros(0, dtype=np.float32)   # last `keep_s` of playback at mic rate
        self._total = 0                              # absolute samples appended so far
        self._lock = threading.Lock()

    # ── playback side (asyncio thread) ──────────────────────────────────────
    def reset(self) -> None:
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)
            self._total = 0

    def push_playback(self, pcm: np.ndarray) -> None:
        """Add int16 audio that is about to be played (at play_rate)."""
        if pcm is None or len(pcm) < 4:
            return
        x = pcm.astype(np.float32)
        if self._play_rate != self._mic_rate:
            x = np.convolve(x, [0.25, 0.5, 0.25], mode="same")      # light anti-alias
            n_out = int(len(x) * self._mic_rate / self._play_rate)
            pos = np.arange(n_out) * (self._play_rate / self._mic_rate)
            x = np.interp(pos, np.arange(len(x)), x).astype(np.float32)
        with self._lock:
            self._buf = np.concatenate((self._buf, x))[-self._keep:]
            self._total += len(x)

    def position(self) -> int:
        with self._lock:
            return self._total

    # ── microphone side (audio callback thread) ─────────────────────────────
    def _window(self, pos: int, length: int):
        """Playback samples covering [pos - max_lag - length, pos), or None."""
        with self._lock:
            need = self._max_lag + length
            first = self._total - len(self._buf)          # absolute index of buf[0]
            a = pos - need - first
            b = pos - first
            if a < 0 or b > len(self._buf):
                return None
            return self._buf[a:b].copy()

    def analyse(self, mic: np.ndarray, pos: int):
        """-> (rho, echo_rms, residual_rms) or None when there is no reference."""
        m = mic.astype(np.float32)
        L = len(m)
        w = self._window(pos, L)
        if w is None:
            return None
        m = m - m.mean()
        em = float(np.dot(m, m))
        if em < 1e-3:
            return None
        n = 1
        while n < len(w) + L:
            n <<= 1
        corr = np.fft.irfft(np.fft.rfft(w, n) * np.conj(np.fft.rfft(m, n)), n)[: self._max_lag + 1]
        sq = np.concatenate(([0.0], np.cumsum(w.astype(np.float64) ** 2)))
        e = sq[L: L + self._max_lag + 1] - sq[: self._max_lag + 1]
        ok = e > 1e3 * L / 1000.0                       # speaker was actually playing
        if not ok.any():
            return (0.0, 0.0, float(np.sqrt(em / L)))
        rho = np.where(ok, corr / np.sqrt(np.maximum(e, 1e-9) * em), 0.0)
        k = int(np.argmax(np.abs(rho)))
        seg = w[k: k + L]
        seg = seg - seg.mean()
        g = float(np.dot(seg, m) / max(float(np.dot(seg, seg)), 1e-9))
        res = m - g * seg
        return (float(abs(rho[k])),
                float(abs(g) * np.sqrt(np.mean(seg * seg))),
                float(np.sqrt(np.mean(res * res))))

    def is_voice(self, blocks, floor_rms: float, need: int = 2,
                 echo_ratio: float = 0.55) -> bool:
        """
        blocks: [(int16 mic samples, playback position when captured), ...]
        True  -> real voice on top of (or instead of) the echo: accept.
        False -> looks like JARVIS's own echo: ignore.
        Any doubt returns True.
        """
        try:
            voiced = judged = 0
            for samples, pos in blocks:
                r = self.analyse(samples, pos)
                if r is None:
                    return True                          # no reference -> accept
                _rho, echo, res = r
                judged += 1
                if res > max(floor_rms, echo_ratio * echo):
                    voiced += 1
            return judged == 0 or voiced >= min(need, judged)
        except Exception:
            return True