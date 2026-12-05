# audio-check

**Let an AI agent "listen" before you ship a video.**
Small CLI tools we use at [BIBERSTUDIO](https://biberstudio.co.kr) so a coding agent (Claude, Grok, …) can check narration, BGM and SFX without human ears — and leave the final pick to a human.

| tool | what it does |
|---|---|
| `listen.py` | Signal check: DNSMOS speech quality (SIG/BAK/OVR, 1–5), speaker pitch (F0), loudness / peak / noise floor / SNR, clipping, silent gaps, and a waveform + mel-spectrogram PNG the agent can look at. |
| `musicmap.py` | Machine-measured beat grid, downbeats (bars) and per-bar loudness, optional stem loudness (drums/bass/vocals/other) — exact timestamps for cutting video to music. |
| `describe.py` | Sends the audio to a listening model (Gemini) and gets a written review: instruments, sections, hit points, how it ends, quality problems; or a voice QA (transcript, mumbles, noise) or an SFX description. Section times are anchored to `musicmap.py` so the model doesn't invent timestamps. |

## Why
AI video pipelines produce a lot of audio (TTS narration, generated BGM, SFX). An agent can read logs but can't hear. These tools turn sound into numbers, pictures and text the agent can reason about, e.g.:
- "voice-only segment OVR 2.4 → re-generate this line"
- "F0 jumped from 120 Hz to 210 Hz → the speaker changed"
- "BGM ends abruptly at 29.8 s / 0.8 s of silence at the start"
- "the drop lands on bar 9 at 17.42 s → put the hero cut there"

## Install
```bash
pip install -r requirements.txt          # listen.py + describe.py
pip install beat-this demucs             # musicmap.py (torch CPU is fine)
```
`ffmpeg` must be on PATH.

`listen.py` needs the DNSMOS model `sig_bak_ovr.onnx` from Microsoft's
[DNS-Challenge repo](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS/DNSMOS) — download it into `models/`.

`describe.py` needs a Gemini API key: set `GEMINI_API_KEY` (or put it in a `.gemini_key` file next to the script — it is git-ignored). Optional `GEMINI_MODEL`; `MUSICMAP_PYTHON` if beat-this lives in another venv.

## Usage
```bash
python listen.py final.mp4 --out qa/                    # whole file
python listen.py narration.wav --seg 0-9.5 12-20 --tag vo # voice-only segments
python musicmap.py bgm.mp3 --stems --json bgm_map.json
python describe.py bgm.mp3 --mode music --brief "calm intro, lift at 15s, clean ending"
python describe.py vo.wav --mode voice
```

## Notes
- Mixed tracks (voice + BGM) score low on BAK by design — judge voice quality on voice-only segments.
- Listening-model reviews vary between runs; trust what two runs agree on, and verify times with `listen.py` / `musicmap.py`.
- Prompts and output are in Korean (our team's language); edit `PROMPTS` in `describe.py` for other languages.

## License
MIT. DNSMOS model, beat-this and demucs are under their own licenses.
