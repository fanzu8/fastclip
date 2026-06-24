# fastclip

Fast video clipping toolkit. Two core tools:

- **`fastclip-subtitle`** — Speech recognition + AI translation, outputs bilingual subtitles
- **`fastclip-mask`** — Blur fixed regions (logo/broadcaster watermark), burn subtitles, bleep sensitive words

Designed for quickly producing highlight clips from videos.

---

## Tool Overview

| Tool | Purpose | Dependencies |
|------|---------|-------------|
| `fastclip-subtitle` | Video/Audio → Bilingual Subtitles (ASS/SRT/VTT) | faster-whisper, zhconv |
| `fastclip-mask` | Blur logo/watermark regions, burn subtitles | ffmpeg |

---

## Quick Start

```bash
pip install -r requirements.txt
```

macOS also needs `brew install ffmpeg`.

### Bilingual Subtitles

```bash
# Full pipeline: transcribe + translate
python3 fastclip_subtitle.py --input input.mp4

# Translate existing subtitles, local Ollama
python3 fastclip_subtitle.py --step translate --input subtitle.srt \
  --ai-prompt "keep technical terms in English"

# Use DeepSeek, correct source text simultaneously
python3 fastclip_subtitle.py --step translate --input subtitle.srt \
  --ai-provider deepseek --ai-model deepseek-v4-flash \
  --ai-api-key sk-xxx --target-lang en \
  --ai-prompt "correct technical terms" --ai-dual

# Adjust VAD threshold to trim silence at start/end
python3 fastclip_subtitle.py --input input.mp4 --vad-threshold 0.6
```

### Blur Logo + Burn Subtitles

```bash
# Blur logo region + burn bilingual subtitles
python3 fastclip_mask.py --input-video input.mp4 --input-subtitle input-bilingual.ass

# Specify output resolution
python3 fastclip_mask.py --input-video input.mp4 --input-subtitle input-bilingual.ass --size 1280x720
```

### Bleep Sensitive Words

```bash
# Mute any subtitle segment containing "fuck" or "shit" (dry-run to preview)
python3 fastclip_mask.py --input-video input.mp4 --input-subtitle input.ass \
  --bleep-words 'fuck|shit' --dry-run

# Replace muted audio with 1kHz tone
python3 fastclip_mask.py --input-video input.mp4 --input-subtitle input.ass \
  --bleep-words 'fuck|shit'

# Chinese example: bleep segments mentioning 佛教 or 佛
python3 fastclip_mask.py --input-video input.mp4 --input-subtitle input.ass \
  --bleep-words '佛教|佛'
```

---

## Install (as package)

```bash
pip install .
# After install, fastclip-subtitle command is globally available
```

---

## Project Structure

```
fastclip/
├── fastclip_subtitle.py    # Bilingual subtitles (main tool)
├── fastclip_mask.py        # Logo blur + subtitle burn (main tool)
├── pyproject.toml           # Package metadata
├── requirements.txt         # Python dependencies
├── setup.sh                # System dependency installer
└── LICENSE                  # General Pleasure League (GPL)
```

---

## License

General Pleasure League (GPL)
