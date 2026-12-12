"""Download the Audio8-TTS-Realistic-Air weights into a folder."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from .engine import BUILDS, DEFAULT_BUILD, FILES, MODEL_ID, REVISION


async def download(
    folder: str | os.PathLike[str],
    build: str = DEFAULT_BUILD,
) -> Path:
    """Download the pinned Audio8-TTS-Realistic-Air weights into `folder` and return it.

    The 13 pinned files come from
    https://huggingface.co/Edge0/Audio8-TTS-Realistic-Air at revision
    ``23c305cc013fde378edb459f538317043c993a74``. Files already present are
    skipped. `build` must be one of :data:`scuti_tts_audio8.BUILDS`
    (else :class:`ValueError`). A failed download raises :class:`RuntimeError`.
    """
    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import snapshot_download

    def fetch() -> None:
        try:
            snapshot_download(
                MODEL_ID,
                revision=REVISION,
                local_dir=str(folder),
                local_files_only=False,
                allow_patterns=list(FILES),
            )
        except Exception as exc:  # network or Hub errors
            raise RuntimeError(f"download of {MODEL_ID} failed") from exc

    await asyncio.to_thread(fetch)
    return folder
