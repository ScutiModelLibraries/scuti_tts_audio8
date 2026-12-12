# scuti_tts_audio8

Audio8-TTS-Realistic-Air GPU text-to-speech with zero-shot voice cloning as a
library: load the `Edge0/Audio8-TTS-Realistic-Air` weights from a folder and
speak text on an NVIDIA GPU. No web server, no tokens, no settings — other
projects install it and call it. Weights are never fetched at inference time;
call `download()` once to fetch them from Hugging Face.

## Install

```bash
uv add "scuti-tts-audio8 @ git+https://github.com/ScutiModelLibraries/scuti_tts_audio8.git"
```

The CUDA build of torch comes from the PyTorch index; add this index too so
`uv` picks `torch==2.7.1` with CUDA 12.6:

```bash
uv index add pytorch-cu126 https://download.pytorch.org/whl/cu126
```

Or, in `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
torchaudio = { index = "pytorch-cu126" }
```

Blocks like these only affect this project's own install; a project that installs
this library gets a CPU-only torch unless it adds the same index.

## Example

```python
import asyncio

from scuti_tts_audio8 import DEFAULT_BUILD, download, Audio8

async def main() -> None:
    await download("audio8", DEFAULT_BUILD)
    tts = await Audio8.load("audio8", DEFAULT_BUILD)
    try:
        wav = await tts.synthesize("Hello, world.")
        open("hello.wav", "wb").write(wav)
    finally:
        await tts.unload()

asyncio.run(main())
```

## Interface

`BUILDS = ("bfloat16", "float32")` and `DEFAULT_BUILD = "bfloat16"`. The build is
the torch dtype; both builds load the same files.

```python
await download(folder, build=DEFAULT_BUILD)
```
Fetches the pinned `Edge0/Audio8-TTS-Realistic-Air` weights at revision
`23c305cc013fde378edb459f538317043c993a74` (config.json, generation_config.json,
tokenizer.json, tokenizer_config.json, special_tokens_map.json,
preprocessor_config.json, processor_config.json, model.safetensors, codec.pth,
modeling_arktts.py, modeling_arktts_codec.py, configuration_arktts.py,
processing_arktts.py) into `folder`. Files already present are skipped; each is
downloaded through `huggingface_hub.snapshot_download` inside
`asyncio.to_thread`. `build` must be one of `BUILDS` (else `ValueError`).
Returns `Path(folder)`.

```python
tts = await Audio8.load(folder, build=DEFAULT_BUILD)
wav = await tts.synthesize(text, *, voice=None, speed=1.0,
                            reference=None, reference_text=None)
await tts.unload()
```

`load()` runs on the GPU with `local_files_only=True` and `trust_remote_code` only
with the pinned revision; it raises `FileNotFoundError` when any weight file is
missing from `folder`, and `RuntimeError` when no NVIDIA GPU is visible or the
engine fails to load. `synthesize()` returns 16-bit mono WAV bytes at the codec
sample rate:

- `text`: 1 to 5000 characters, not blank (`ValueError` otherwise)
- `voice`: `None` or `"none"` (`ValueError` otherwise)
- `speed`: exactly `1.0` (`ValueError` otherwise)
- `reference` and `reference_text`: come together; the reference is a WAV clip of
  at most 10 MB and the transcript 1 to 2000 characters (`ValueError` otherwise)

Text over 150 characters is split into pieces before the model sees it. Calls on
one instance run one at a time. `unload()` drops the model and frees GPU memory
(`torch.cuda.empty_cache()`); calls after it raise `RuntimeError`.
