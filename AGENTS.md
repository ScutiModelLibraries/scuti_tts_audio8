# scuti_tts_audio8

Audio8-TTS-Realistic-Air GPU text-to-speech with zero-shot voice cloning, as a library.
It loads the pinned `Edge0/Audio8-TTS-Realistic-Air` weights from a folder and speaks
text on an NVIDIA GPU. No web server, admin page, tokens, settings files or Docker.
Other projects install it and call it.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout;
  only the dependencies this task names: `torch==2.7.1`, `transformers>=4.57.0,<5`,
  `huggingface-hub`, `numpy>=1.26`, `soundfile>=0.12`, `torchaudio==2.7.1`
- `src/scuti_tts_audio8/__init__.py` — exports the public names (`__all__`); code lives in
  `engine.py` and `download.py` beside it
- `README.md` — what it does, how to install with `uv add`, one runnable asyncio example
- `AGENTS.md` and `CLAUDE.md` (exactly `@AGENTS.md`); `CHANGELOG.md` with the `0.1.0` entry
- `LICENSE` and `.gitignore` stay as they are

## Rules

- Public calls that load, infer or download are `async`; blocking work runs with
  `asyncio.to_thread`
- An instance holding a model guards inference with one `asyncio.Lock`, so calls on it run
  one at a time
- Import heavy model packages (`torch`, `transformers`, `huggingface_hub`) inside functions,
  so importing the package stays fast
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights,
  `RuntimeError` engine failure; messages hold no secrets and chain the cause
- No shared base package and no imports from LocalRouter
- `trust_remote_code` is used only with the pinned revision and `local_files_only=True`
- The build is the torch dtype: `bfloat16` (default) or `float32`; both load the same files

## download()

`download(folder, build=DEFAULT_BUILD)` fetches the 13 pinned `Edge0/Audio8-TTS-Realistic-Air`
files at revision `23c305cc013fde378edb459f538317043c993a74` into `folder` with
`huggingface_hub.snapshot_download` inside `asyncio.to_thread`. `build` must be one of
`BUILDS` (else `ValueError`). Returns `Path(folder)`.

## Do not

Do not write or run tests, commit, create a branch or worktree, or touch files outside
this library folder.
