# Changelog

## 0.1.0

The `TTS_Audio8_Model` service became a library. It now loads the
`Edge0/Audio8-TTS-Realistic-Air` GPU weights from a folder and speaks text with
zero-shot voice cloning, with no web server, tokens, settings or Docker. The old
service is preserved at git tag `service-final`.

Public interface: `BUILDS` (`"bfloat16"`, `"float32"`), `DEFAULT_BUILD`
(`"bfloat16"`), `download(folder, build)` and the `Audio8` class (`load`,
`voices`, `synthesize`, `unload`).
