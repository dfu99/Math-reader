"""TTS engine abstraction – wraps multiple TTS backends for offline use.

Supported backends:
1. pyttsx3 – uses system TTS (espeak/nsss/sapi5), works everywhere, no downloads
2. piper – high-quality neural TTS, runs fully offline, small models (~50MB)

The key insight: we don't need a fancy TTS model. The preprocessing pipeline
already converts everything to clean English. Any decent TTS engine will sound
good when it's not trying to read "\\sum_{i=1}^{n}".
"""

from __future__ import annotations

import io
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class TTSConfig:
    """TTS engine configuration."""

    backend: str = "pyttsx3"  # pyttsx3 | piper
    rate: int = 175  # words per minute (pyttsx3)
    voice: str | None = None  # voice ID
    piper_model: str = "en_US-lessac-medium"  # piper model name
    output_format: str = "wav"  # wav | mp3


class TTSBackend(ABC):
    """Abstract TTS backend."""

    @abstractmethod
    def speak(self, text: str) -> None:
        """Speak text aloud (blocking)."""

    @abstractmethod
    def save(self, text: str, output_path: str | Path) -> Path:
        """Save spoken text to an audio file."""

    @abstractmethod
    def available(self) -> bool:
        """Check if this backend is available on the current system."""


class Pyttsx3Backend(TTSBackend):
    """System TTS via pyttsx3. Works on all platforms."""

    def __init__(self, config: TTSConfig):
        self.config = config
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", self.config.rate)
            if self.config.voice:
                self._engine.setProperty("voice", self.config.voice)
        return self._engine

    def speak(self, text: str) -> None:
        engine = self._get_engine()
        engine.say(text)
        engine.runAndWait()

    def save(self, text: str, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        engine = self._get_engine()
        engine.save_to_file(text, str(output_path))
        engine.runAndWait()
        return output_path

    def available(self) -> bool:
        try:
            import pyttsx3
            pyttsx3.init()
            return True
        except Exception:
            return False


class PiperBackend(TTSBackend):
    """High-quality neural TTS via Piper. Runs fully offline."""

    def __init__(self, config: TTSConfig):
        self.config = config
        self._voice = None

    def _get_voice(self):
        if self._voice is None:
            from piper import PiperVoice
            # Download model if needed
            model_path = self._ensure_model()
            self._voice = PiperVoice.load(str(model_path))
        return self._voice

    def _ensure_model(self) -> Path:
        """Ensure the piper model is downloaded."""
        cache_dir = Path.home() / ".cache" / "math-reader" / "piper-models"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / f"{self.config.piper_model}.onnx"
        if model_path.exists():
            return model_path

        # Download from piper releases
        import urllib.request
        base_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
        lang = self.config.piper_model.split("-")[0]  # e.g., en_US
        model_url = f"{base_url}/{lang}/{self.config.piper_model}/{self.config.piper_model}.onnx"
        config_url = f"{model_url}.json"

        print(f"Downloading Piper model: {self.config.piper_model}...")
        urllib.request.urlretrieve(model_url, str(model_path))
        urllib.request.urlretrieve(config_url, str(model_path) + ".json")
        print("Download complete.")
        return model_path

    def speak(self, text: str) -> None:
        """Speak using piper -> pyaudio playback."""
        audio_bytes = self._synthesize(text)
        self._play_audio(audio_bytes)

    def save(self, text: str, output_path: str | Path) -> Path:
        output_path = Path(output_path)
        voice = self._get_voice()
        with wave.open(str(output_path), "wb") as wav_file:
            voice.synthesize(text, wav_file)
        return output_path

    def _synthesize(self, text: str) -> bytes:
        voice = self._get_voice()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            voice.synthesize(text, wav_file)
        return buf.getvalue()

    @staticmethod
    def _play_audio(audio_bytes: bytes) -> None:
        """Play WAV audio bytes."""
        import pyaudio
        buf = io.BytesIO(audio_bytes)
        with wave.open(buf, "rb") as wf:
            p = pyaudio.PyAudio()
            stream = p.open(
                format=p.get_format_from_width(wf.getsampwidth()),
                channels=wf.getnchannels(),
                rate=wf.getframerate(),
                output=True,
            )
            chunk = 1024
            data = wf.readframes(chunk)
            while data:
                stream.write(data)
                data = wf.readframes(chunk)
            stream.stop_stream()
            stream.close()
            p.terminate()

    def available(self) -> bool:
        try:
            import piper  # noqa: F401
            return True
        except ImportError:
            return False


def create_engine(config: TTSConfig | None = None) -> TTSBackend:
    """Create the best available TTS engine."""
    config = config or TTSConfig()

    if config.backend == "piper":
        backend = PiperBackend(config)
        if backend.available():
            return backend
        print("Piper not available, falling back to pyttsx3")

    backend = Pyttsx3Backend(config)
    if backend.available():
        return backend

    raise RuntimeError(
        "No TTS backend available. Install pyttsx3 (`pip install pyttsx3`) "
        "or piper-tts (`pip install piper-tts`)."
    )
