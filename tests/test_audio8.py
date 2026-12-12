import asyncio
import io
import sys
import types
import wave
from pathlib import Path

import pytest

from scuti_tts_audio8 import Audio8, download
from scuti_tts_audio8.engine import FILES


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    class Generator:
        def __init__(self, device=None):
            self.seed = None

        def manual_seed(self, seed):
            self.seed = seed
            return self

    class Loaded:
        config = types.SimpleNamespace(codec_sample_rate=44100)

        @classmethod
        def from_pretrained(cls, *a, **kw):
            assert kw["local_files_only"] and kw["trust_remote_code"] and kw["revision"]
            return cls()

        def eval(self):
            return self

        def to(self, device):
            return self

    def snapshot_download(repo, *, local_dir, allow_patterns, **kw):
        for name in allow_patterns:
            (Path(local_dir) / name).write_bytes(b"x")

    torch = types.SimpleNamespace(
        Generator=Generator, bfloat16="bf16", float32="f32",
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: None))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoModel=Loaded, AutoProcessor=Loaded))
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))


def test_load_speak_clone_and_unload(monkeypatch, tmp_path):
    calls = []

    def speak(self, text, reference, temperature, max_new_tokens, generator):
        if text == "boom.":
            raise KeyError("engine")
        calls.append((text, reference, generator.seed, reference and Path(reference[0]).read_bytes()))
        return b"\x01\x00" * 4

    monkeypatch.setattr(Audio8, "_speak_piece", speak)
    clip = b"RIFF....WAVEdata"

    async def go():
        with pytest.raises(FileNotFoundError):
            await Audio8.load(tmp_path)
        folder = await download(tmp_path)
        assert all((folder / name).is_file() for name in FILES)
        model = await Audio8.load(folder)
        calls.clear()
        out = await model.synthesize("A sentence here. " * 20)
        assert len(calls) > 1
        with wave.open(io.BytesIO(out)) as wav:
            assert wav.getframerate() == 44100 and wav.getnframes() == 4 * len(calls)
        calls.clear()
        await model.synthesize("Hi.", reference=clip, reference_text="spoken")
        _, reference, first_seed, content = calls[0]
        assert content == clip and reference[1] == "spoken" and not Path(reference[0]).exists()
        calls.clear()
        await model.synthesize("Hi.")
        assert calls[0][2] != first_seed  # a fresh voice and delivery per call, as the old service did
        for kwargs in ({"text": " "}, {"text": "a", "speed": 2}, {"text": "a", "voice": "x"},
                       {"text": "a", "reference": clip}, {"text": "a", "reference": b"no", "reference_text": "t"}):
            with pytest.raises(ValueError):
                await model.synthesize(kwargs.pop("text"), **kwargs)
        with pytest.raises(RuntimeError):
            await model.synthesize("boom.")
        await model.unload()
        await model.unload()
        with pytest.raises(RuntimeError):
            await model.synthesize("Hi.")

    asyncio.run(go())
