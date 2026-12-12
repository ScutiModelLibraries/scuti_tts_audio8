"""Audio8-TTS-Realistic-Air GPU text-to-speech with voice cloning, loaded in this process.

``import scuti_tts_audio8`` stays fast: heavy packages are imported inside
functions. Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`,
:func:`download` (in :mod:`scuti_tts_audio8.download`) and :class:`Audio8`.

The model and its processor are remote code from the Hub (``trust_remote_code``),
so the revision is pinned to one commit and loading never touches the network:
call :func:`download` once to fetch the weights into a folder, then
:meth:`Audio8.load` from that folder.

Text over 150 characters is split before the model sees it (upstream: longer
input lowers quality). One generation runs at a time per instance.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
import re
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)

MODEL_ID = "Edge0/Audio8-TTS-Realistic-Air"
REVISION = "23c305cc013fde378edb459f538317043c993a74"
BUILDS = ("bfloat16", "float32")
DEFAULT_BUILD = "bfloat16"  # the build is the torch dtype; both use the same files
MAX_CHARS = 150  # upstream: "keep each input within 150 characters"
MAX_NEW_TOKENS = 1024  # the old service's default per piece; retried once with RETRY_TOKENS
RETRY_TOKENS = 2000  # upstream retries an item that did not reach its end token with this limit
TEMPERATURE = 0.8  # the old service's default
BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|(?<=[。！？；：])\s*")  # not inside "3.14" or "10:30"
FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "model.safetensors",
    "codec.pth",
    "modeling_arktts.py",
    "modeling_arktts_codec.py",
    "configuration_arktts.py",
    "processing_arktts.py",
)

VOICES = ("none",)  # the pinned revision ships no voice clips; "none" = no reference clip


def split_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Sentences packed into pieces of at most `limit` characters. A sentence longer
    than that is cut at spaces, or at `limit` when it has none (Chinese, Japanese)."""
    pieces: list[str] = []
    current = ""
    for sentence in filter(None, (part.strip() for part in BOUNDARY.split(text.strip()))):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit + 1)
            cut = cut if cut > 0 else limit
            sentence, rest = sentence[:cut].strip(), sentence[cut:].strip()
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence)
            sentence = rest
        if len(current) + len(sentence) + 1 <= limit:
            current = f"{current} {sentence}".strip()
        else:
            if current:
                pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return [piece for piece in pieces if any(char.isalnum() for char in piece)]  # "..." has nothing to say


class Audio8:
    """A loaded model that turns text into 16-bit mono PCM at the codec sample rate.

    Calls on one instance run one at a time (an :class:`asyncio.Lock` guards
    inference). Use :meth:`unload` to drop the model and free GPU memory.
    """

    def __init__(self, processor: Any, model: Any, device: str, build: str) -> None:
        self._processor = processor
        self._model = model
        self._device = device
        self._build = build
        self._lock = asyncio.Lock()
        self._closed = False
        self.rate = int(model.config.codec_sample_rate)

    @property
    def voices(self) -> tuple[str, ...]:
        """The voices this instance serves: only ``"none"`` (no reference clip)."""
        return VOICES

    @classmethod
    async def load(
        cls,
        folder: str | os.PathLike[str],
        build: str = DEFAULT_BUILD,
    ) -> "Audio8":
        """Load the downloaded weights in `folder` (GPU only, ``local_files_only=True``).

        Raises :class:`ValueError` when `build` is not one of :data:`BUILDS` and
        :class:`FileNotFoundError` when any weight file is missing from `folder`.
        """
        if build not in BUILDS:
            raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
        folder = Path(folder)
        missing = [name for name in FILES if not (folder / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"model weights missing under {folder}: {', '.join(missing)} not found"
            )

        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Audio8 needs an NVIDIA GPU")

        # trust_remote_code is required: the model ships no pip package. The revision
        # is the pinned commit and the files come from the read-only folder, so nothing
        # here reaches the network.
        from transformers import AutoModel, AutoProcessor

        def build_model() -> tuple[Any, Any]:
            processor = AutoProcessor.from_pretrained(
                str(folder), revision=REVISION, local_files_only=True, trust_remote_code=True
            )
            model = AutoModel.from_pretrained(
                str(folder),
                revision=REVISION,
                local_files_only=True,
                trust_remote_code=True,
                dtype=getattr(torch, build),
            ).eval().to("cuda")
            return processor, model

        try:
            processor, model = await asyncio.to_thread(build_model)
        except Exception as exc:
            raise RuntimeError("Audio8 failed to load") from exc

        self = cls(processor, model, "cuda", build)
        try:
            # The first call costs seconds of GPU setup; pay it at load, not on a request.
            import torch as _torch

            generator = _torch.Generator(device=self._device).manual_seed(0)
            await asyncio.to_thread(
                self._speak_piece, "Warm up.", None, TEMPERATURE, 64, generator
            )
        except Exception as exc:
            self._closed = True
            raise RuntimeError("Audio8 failed to load") from exc
        return self

    @property
    def closed(self) -> bool:
        return self._closed

    async def unload(self) -> None:
        """Drop the model and free GPU memory. Calls after this raise :class:`RuntimeError`."""
        if self._closed:
            return
        async with self._lock:  # wait for a running generation
            self._closed = True
            self._processor = None
            self._model = None
        import torch

        torch.cuda.empty_cache()

    async def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        speed: float = 1.0,
        reference: bytes | None = None,
        reference_text: str | None = None,
    ) -> bytes:
        """Speak `text` as 16-bit mono WAV bytes at the codec sample rate.

        `voice` must be ``None`` or ``"none"``. `speed` must be exactly ``1.0``.
        `reference` (a WAV clip) and `reference_text` (exactly what it says) come
        together: a one-call reference voice for voice cloning; the clip is a WAV of
        at most 10 MB and the transcript is 1 to 2000 characters.
        """
        if self._closed:
            raise RuntimeError("Audio8 is unloaded")
        if not isinstance(text, str) or not text.strip() or len(text) > 5000:
            raise ValueError("text must be a non-blank string with 1 to 5000 characters")
        if voice is not None and voice != "none":
            raise ValueError('voice must be None or "none"')
        if isinstance(speed, bool) or speed != 1.0:
            raise ValueError("Audio8 supports only speed 1.0")
        if (reference is None) != (reference_text is None):
            raise ValueError("reference and reference_text go together")
        if reference is not None:
            if reference[:4] != b"RIFF" or reference[8:12] != b"WAVE":
                raise ValueError("The reference clip must be a WAV file")
            if not 0 < len(reference) <= 10_000_000:
                raise ValueError("The reference clip must be 1 byte to 10 MB")
            if not isinstance(reference_text, str) or not reference_text.strip() or len(reference_text) > 2000:
                raise ValueError("The transcript must be a non-blank string with 1 to 2000 characters")

        pieces = split_text(text)
        if not pieces:
            raise ValueError("No speech could be made from that text.")

        reference_pair = None
        temp: str | None = None
        try:
            if reference is not None:
                import tempfile

                handle, name = tempfile.mkstemp(prefix="audio8-ref-", suffix=".wav")
                with os.fdopen(handle, "wb") as file:
                    file.write(reference)
                temp = name
                reference_pair = (name, reference_text.strip())

            import torch

            # One random stream for all pieces of a call, as the old service did.
            generator = torch.Generator(device=self._device).manual_seed(random.getrandbits(62))
            parts: list[bytes] = []
            async with self._lock:
                if self._closed:
                    raise RuntimeError("Audio8 is unloaded")
                try:
                    for piece in pieces:
                        parts.append(
                            await asyncio.to_thread(
                                self._speak_piece, piece, reference_pair, TEMPERATURE, MAX_NEW_TOKENS, generator
                            )
                        )
                except Exception as exc:
                    raise RuntimeError("Audio8 could not synthesize speech from that input") from exc
            pcm = b"".join(parts)
            if not pcm:
                raise ValueError("No speech could be made from that text.")
            return self._wav_bytes(pcm)
        finally:
            if temp is not None:
                try:
                    os.unlink(temp)
                except OSError:
                    pass

    def _wav_bytes(self, pcm: bytes) -> bytes:
        import io
        import wave

        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav:
            wav.setparams((1, 2, self.rate, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        return buffer.getvalue()

    def _speak_piece(
        self,
        text: str,
        reference: tuple[str, str] | None,
        temperature: float,
        max_new_tokens: int,
        generator: Any,
    ) -> bytes:
        """One piece of text as 16-bit little-endian mono PCM at the codec rate."""
        import torch

        fields: dict[str, Any] = {"text": [text], "return_tensors": "pt"}
        if reference is not None:
            fields.update(reference_audio=[reference[0]], reference_text=[reference[1]])
        with torch.no_grad():
            inputs = {name: value.to(self._device) for name, value in self._processor(**fields).items()}
            for limit in dict.fromkeys((max_new_tokens, max(max_new_tokens, RETRY_TOKENS))):
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=limit,
                    temperature=temperature,
                    top_p=0.95,
                    top_k=50,
                    do_sample=True,
                    generator=generator,
                    return_dict_in_generate=True,
                )
                if bool(out.finished[0]):
                    break
            waves, lengths = self._model.decode_audio(out.codes)
            wave = waves[0, : int(lengths[0])].float().clamp(-1.0, 1.0)
            return (wave * 32767).to(torch.int16).cpu().numpy().astype("<i2").tobytes()
