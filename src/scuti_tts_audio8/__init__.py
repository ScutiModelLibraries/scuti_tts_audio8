"""scuti_tts_audio8: Audio8-TTS-Realistic-Air GPU text-to-speech with voice cloning as a library.

``import scuti_tts_audio8`` stays fast: heavy packages are imported inside
functions. Public names: :data:`BUILDS`, :data:`DEFAULT_BUILD`,
:func:`download` and :class:`Audio8`.

The model and its processor are remote code from the Hub (``trust_remote_code``),
so the revision is pinned and loading never touches the network: call
:func:`download` once to fetch the weights into a folder, then
:meth:`Audio8.load` from that folder and :meth:`Audio8.synthesize` to speak text.

``download`` returns :data:`Path`; ``synthesize`` returns 16-bit mono WAV bytes.
"""

from .download import download
from .engine import Audio8, BUILDS, DEFAULT_BUILD

__all__ = [
    "Audio8",
    "BUILDS",
    "DEFAULT_BUILD",
    "download",
]
