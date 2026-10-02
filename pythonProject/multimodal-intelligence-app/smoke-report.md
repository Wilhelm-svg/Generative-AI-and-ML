
# Multimodal smoke run — 2026-10-02T15:54:28Z

Target: `http://multimodal-intelligence-app:8000`

| Assertions passed | **65** |
|---|---|
| Assertions failed | **0** |
| Clip | `https://www.youtube.com/watch?v=jNQXAC9IVRw` |
| `/process` end to end | **12s** |
| Spend for this run | **$0.000938** |
| **Transcription WER** | **0.1316** (gate ≤ 0.35) |
| WER breakdown | 3S 2D 0I over 38 reference words |

**On the WER figure.** One 19-second clip of clear single-speaker English.
It establishes that the audio path is not broken — silent audio, a truncated
download, the wrong language detected, or an empty transcript returned as
success would all fail it. It does **not** generalise to noisy audio, accents,
overlapping speakers or long-form content, and nothing in this repository
claims it does.

It matters because every other quality figure this service publishes is
measured *against the transcript*, so none of them can see a transcription
error. A mishearing yields an answer that is faithful to a wrong transcript,
and groundedness scores it 100%.
