
"""
live_stt.py - Live speech captions for Mark-I.

Features:
- Automatically detects the spoken language.
- Translates Hindi, Bengali, Hinglish and other supported languages into English.
- Updates captions periodically while speaking.
- Finalizes captions after a short silence.
- Retries temporary Gemini API errors.
- Uses a background worker so microphone collection is not blocked.
- Prevents old partial captions from overwriting finalized captions.

Note:
This uses periodic audio requests, not true WebSocket streaming.
"""

from __future__ import annotations

import collections
import io
import queue
import threading
import time
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CAPTION_MODEL = "gemini-flash-latest"

PARTIAL_EVERY = 0.7
PARTIAL_WINDOW = 4.0

END_SILENCE = 0.6
MAX_UTTERANCE = 15.0
MIN_AUDIO = 0.5

MAX_RETRIES_PARTIAL = 1
MAX_RETRIES_FINAL = 3

RETRY_BASE_DELAY = 0.6


TRANSCRIPTION_PROMPT = (
    "Listen carefully to the audio. "
    "Automatically identify the language being spoken. "
    "The speaker may use Hindi, Bengali, English, Hinglish, "
    "or another language. "
    "Translate the spoken speech into natural, accurate English. "
    "If the speaker is already speaking English, transcribe it "
    "directly in English. "
    "Preserve the original meaning and intent. "
    "Do not summarize, explain, or add extra information. "
    "Do not invent words that cannot be heard clearly. "
    "Return ONLY the English transcription. "
    "If there is no clear speech, return nothing."
)


class LiveSTT:

    def __init__(
        self,
        base_dir,
        on_text,
        logger=print,
        sample_rate: int = 16000,
        api_key=None,
    ):
        """
        on_text(text: str, final: bool) is called from a worker thread.

        final=False: update the existing partial caption.
        final=True: finalize the caption.
        """

        self._dir = base_dir
        self._on_text = on_text
        self._log = logger
        self._sr = sample_rate

        self._q: queue.Queue = queue.Queue(maxsize=600)

        self._api_key = api_key
        self._client = None

        self._pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="live-stt-req",
        )

        self._partial_busy = False
        self._last_final_id = 0

        self._state_lock = threading.Lock()

        self._said_error = False
        self._said_hearing = False
        self._said_empty = False

        self._stopping = False
        self.ready = False

        threading.Thread(
            target=self._boot,
            daemon=True,
            name="live-stt",
        ).start()

    # -----------------------------------------------------
    # MICROPHONE INPUT
    # -----------------------------------------------------

    def feed(self, data: bytes) -> None:
        """
        Called from the microphone callback.
        Must remain fast and non-blocking.
        """

        if not self.ready or self._stopping:
            return

        try:
            self._q.put_nowait(data)

        except queue.Full:
            # Drop the oldest audio to avoid processing stale audio.
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass

            try:
                self._q.put_nowait(data)
            except queue.Full:
                pass

    # -----------------------------------------------------
    # STARTUP
    # -----------------------------------------------------

    def _boot(self) -> None:

        try:
            from google import genai

            key = (
                self._api_key()
                if callable(self._api_key)
                else self._api_key
            )

            if not key:
                raise ValueError("Gemini API key is missing.")

            self._client = genai.Client(api_key=key)

            self.ready = True

            self._log(
                "Live captions ready: automatic language detection -> English."
            )

        except Exception as e:

            self._log(
                f"Live captions unavailable ({e}). "
                "Using Gemini's transcript instead."
            )

            return

        try:
            self._run()

        except Exception as e:

            self.ready = False

            self._log(
                f"Live captions stopped ({e}). "
                "Using Gemini's transcript instead."
            )

    # -----------------------------------------------------
    # AUDIO CONVERSION
    # -----------------------------------------------------

    def _make_audio_file(self, audio: np.ndarray) -> bytes:

        pcm = (
            np.clip(audio, -1.0, 1.0) * 32767
        ).astype(np.int16).tobytes()

        buf = io.BytesIO()

        with wave.open(buf, "wb") as w:

            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self._sr)

            w.writeframes(pcm)

        return buf.getvalue()

    # -----------------------------------------------------
    # GEMINI TRANSCRIPTION
    # -----------------------------------------------------

    def _translate(self, audio: np.ndarray, final: bool) -> str:

        if len(audio) < self._sr * MIN_AUDIO:
            return ""

        audio_bytes = self._make_audio_file(audio)

        from google.genai import types

        retries = (
            MAX_RETRIES_FINAL
            if final
            else MAX_RETRIES_PARTIAL
        )

        for attempt in range(retries + 1):

            try:

                response = self._client.models.generate_content(
                    model=CAPTION_MODEL,
                    contents=[
                        types.Part.from_bytes(
                            data=audio_bytes,
                            mime_type="audio/wav",
                        ),
                        TRANSCRIPTION_PROMPT,
                    ],
                )

                return (response.text or "").strip()

            except Exception as e:

                error_text = str(e).upper()

                retryable = any(
                    marker in error_text
                    for marker in (
                        "503",
                        "UNAVAILABLE",
                        "429",
                        "RESOURCE_EXHAUSTED",
                        "500",
                        "INTERNAL",
                        "TIMEOUT",
                        "TIMED OUT",
                        "CONNECTION",
                    )
                )

                if retryable and attempt < retries:

                    delay = RETRY_BASE_DELAY * (2 ** attempt)

                    if not self._said_error:

                        self._said_error = True

                        self._log(
                            "Gemini caption service is temporarily busy. "
                            "Retrying automatically."
                        )

                    time.sleep(delay)
                    continue

                if not self._said_error:

                    self._said_error = True

                    self._log(
                        f"Caption request failed: {str(e)[:160]}"
                    )

                return ""

        return ""

    # -----------------------------------------------------
    # BACKGROUND CAPTION JOB
    # -----------------------------------------------------

    def _job(
        self,
        audio: np.ndarray,
        utt_id: int,
        final: bool,
    ) -> None:

        try:

            text = self._translate(audio, final)

            if final:

                with self._state_lock:

                    self._last_final_id = max(
                        self._last_final_id,
                        utt_id,
                    )

                self._on_text(text, True)

            elif text:

                with self._state_lock:

                    is_stale = utt_id <= self._last_final_id

                if not is_stale:
                    self._on_text(text, False)

            elif not self._said_empty:

                self._said_empty = True

                self._log(
                    "Live captions: waiting for clear speech."
                )

        except Exception as e:

            self._log(
                f"Caption job error: {str(e)[:120]}"
            )

        finally:

            if not final:

                with self._state_lock:
                    self._partial_busy = False

    # -----------------------------------------------------
    # SUBMIT REQUEST
    # -----------------------------------------------------

    def _submit(
        self,
        audio: np.ndarray,
        utt_id: int,
        final: bool,
    ) -> None:

        try:

            self._pool.submit(
                self._job,
                audio,
                utt_id,
                final,
            )

        except RuntimeError:

            if not final:

                with self._state_lock:
                    self._partial_busy = False

    # -----------------------------------------------------
    # AUDIO PROCESSING LOOP
    # -----------------------------------------------------

    def _run(self) -> None:

        sr = self._sr

        preroll = collections.deque(maxlen=6)

        utter: list[np.ndarray] = []

        speaking = False

        noise = 0.004

        quiet = 0.0
        since = 0.0
        total = 0.0

        utt_id = 0

        def finish():

            nonlocal utter
            nonlocal speaking
            nonlocal quiet
            nonlocal since
            nonlocal total

            if utter:

                audio = np.concatenate(utter)

                self._submit(
                    audio,
                    utt_id,
                    True,
                )

            utter = []

            speaking = False
            quiet = 0.0
            since = 0.0
            total = 0.0

        while not self._stopping:

            try:

                data = self._q.get(timeout=0.4)

            except queue.Empty:

                if speaking:
                    finish()

                continue

            if not data:
                continue

            x = (
                np.frombuffer(data, dtype=np.int16)
                .astype(np.float32)
                / 32768.0
            )

            if len(x) == 0:
                continue

            dur = len(x) / sr

            rms = float(
                np.sqrt(np.mean(x * x))
            )

            loud = rms > max(
                0.012,
                noise * 2.5,
            )

            # Track background noise when nobody is speaking.
            if not loud and not speaking:

                noise = (
                    0.95 * noise
                    + 0.05 * rms
                )

            # Detect the beginning of speech.
            if not speaking:

                preroll.append(x)

                if loud:

                    if not self._said_hearing:

                        self._said_hearing = True

                        self._log(
                            "Live captions: hearing your voice."
                        )

                    speaking = True

                    utt_id += 1

                    utter = list(preroll)

                    preroll.clear()

                    total = sum(
                        len(a) for a in utter
                    ) / sr

                    quiet = 0.0
                    since = 0.0

                continue

            # Continue recording the current sentence.
            utter.append(x)

            total += dur
            since += dur

            quiet = (
                0.0
                if loud
                else quiet + dur
            )

            # Finalize after silence or maximum utterance length.
            if (
                quiet >= END_SILENCE
                or total >= MAX_UTTERANCE
            ):

                finish()

                continue

            # Submit a partial caption without blocking audio collection.
            if since >= PARTIAL_EVERY:

                with self._state_lock:

                    can_submit = not self._partial_busy

                    if can_submit:
                        self._partial_busy = True

                if can_submit:

                    since = 0.0

                    audio = np.concatenate(utter)

                    audio = audio[
                        -int(PARTIAL_WINDOW * sr):
                    ]

                    self._submit(
                        audio,
                        utt_id,
                        False,
                    )

    # -----------------------------------------------------
    # SHUTDOWN
    # -----------------------------------------------------

    def close(self) -> None:

        self._stopping = True
        self.ready = False

        try:
            self._pool.shutdown(
                wait=False,
                cancel_futures=True,
            )
        except Exception:
            pass
