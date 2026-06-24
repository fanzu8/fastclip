---
name: fastclip
description: >-
  Tasks related to fastclip_subtitle.py or fastclip_mask.py — building,
  modifying, or understanding the video toolkit. Covers ASR / AI translation /
  subtitle generation (fastclip-subtitle) and logo blur / watermark masking /
  subtitle burn-in (fastclip-mask).
---

# Video Subtitle Tool (`fastclip_subtitle.py`)

## Architecture

Single-file CLI script `fastclip_subtitle.py`, two-stage pipeline:

1. **transcribe** — ffmpeg audio extraction (or direct audio input), faster-whisper speech recognition, Traditional→Simplified Chinese conversion (zhconv)
2. **translate** — Chunked batch AI translation, outputs bilingual subtitles

Steps controlled independently via `--step` (all/transcribe/translate).

## Key Conventions

- **CLI-only**: No config files, all parameters via argparse
- **Output path**: Auto-versioned (`xxx-transcript-v1.srt`, `-v2.srt`, …) by regex-matching existing files in output directory
- **Format auto-detect**: `--input` picks reader by `.ass`/`.srt`/`.vtt` extension
- **Translation direction**: `--target-lang` controls target language
- **Direct audio**: `.mp3/.wav/.flac/.m4a/.ogg/.wma` transcoded directly, skip ffmpeg extraction
- **Force exit**: `sys.exit(0)` due to lingering threads preventing normal exit
- **Self-contained**: No external module dependencies beyond pip packages (faster-whisper, zhconv); ffmpeg/subprocess inlined

## Parameter Structure

`--help` organized in three groups:

| Group | Key params |
|-------|-----------|
| **Common** | `--input` (video/audio for transcribe/all, subtitle for translate), `--step`, `--out-fmt` (ass/srt/vtt), `-o` |
| **Transcribe options** | `--whisper` (default base), `--source-lang` (default auto), `--max-chars` (default 0), `--vad-threshold` (default 0.5) |
| **Translate options** | `--target-lang` (default auto: zh→en, else→zh), `--ai-provider` (default ollama), `--ai-model`, `--ai-api-key`, `--ai-ollama-url`, `--ai-prompt`, `--ai-dual`, `--ai-list-models`, `--timeout`, `--retries`, `--chunk-size`, `--no-cache`, `--dry-run` |

Every parameter help shows its default value.

## AI Providers

| Provider | Local/Remote | Authentication | Default Model |
|----------|-------------|---------------|---------------|
| **Ollama** | Local | None (`--ai-ollama-url` defaults to `http://localhost:11434`) | `maternion/hy-mt2:1.8b` |
| **DeepSeek** | Remote API | `--ai-api-key` or `DEEPSEEK_API_KEY` env var | `deepseek-v4-flash` |

`--ai-list-models` lists available models for the selected provider.

## Translation Pipeline

- **BASE_PROMPT** (default): `"Translate the following {src} sentences to {trg}. Output ONLY the translations, one per line, numbered the same way. Keep the line numbers. No explanations."`
- **DUAL_PROMPT** (`--ai-dual`): `"For each sentence below, output the corrected {src} text and the {trg} translation, separated by \" ||| \". Format: N. corrected {src} ||| {trg}"`
- `--ai-prompt` is supplementary, appended after the base prompt, applied to translation output. With `--ai-dual`, also corrects source text
- Chunked LLM calls (default chunk-size 100), each chunk sent independently
- Response parsing: strip `N. ` prefix; dual mode splits by ` ||| `
- Retry on failure (`--retries`, default 3), timeout (`--timeout`, default 60s)
- Supports Ollama `/api/generate` and DeepSeek `/v1/chat/completions` API formats

## Dual Mode

- `--ai-prompt --ai-dual`: AI outputs `corrected source ||| translation`
- Updates `segs[i]['text']` and `segs[i]['translated']`
- Compatibility check: if <30% lines contain `|||`, auto fallback to translate-only

## Language Support

- Source `--source-lang`: auto (default), zh, en, ja, ko, fr, de, es, pt, th, vi, ar, ru
- Target `--target-lang`: auto (default: zh→en, else→zh), en, ja, ko, fr, de, es, pt, th, vi, ar, ru
- `auto` mode: CJK ratio heuristic for text; whisper auto-detect for audio
- Traditional→Simplified auto-conversion when source is `zh`

## Output Formats

| Format | Generator | Extension |
|--------|-----------|-----------|
| ASS | `gen_ass()` with styles, Microsoft YaHei 32px, `\k` karaoke tags per character/word | `.ass` |
| SRT | `gen_srt()`, index + timeline + body | `.srt` |
| VTT | `gen_vtt()`, WEBVTT header, `.` decimal separator | `.vtt` |

Time format: SRT uses `,` decimal, ASS/VTT uses `.`.

## Input Readers

Auto-selected by file extension:

- `read_ass_segs()` — Parses `Dialogue:` lines, strips ASS tags `{...}` and `\N`, takes first text line
- `read_srt_segs()` — Splits by blank lines, finds `-->` timeline, skips index rows
- `read_vtt_segs()` — Same as SRT, skips `WEBVTT` header, uses `.` decimal

All return `[{'start': float, 'end': float, 'text': str}]`.

## Sentence Splitting

Whisper segments are post-processed by `_split_segments()`:
1. Split at pause boundaries (`。！？.!?；;、，，`)
2. CJK-heavy text further split at spaces
3. If `--max-chars > 0`, split long segments at word boundaries
4. Trailing punctuation stripped from each subtitle, punctuation replaced with spaces
5. Timing distributed proportionally by character count across splits
6. VAD filter (`--vad-threshold`) trims silence before whisper transcription

## Translation Cache

- **Location**: `{input_file}.vp-cache.json` (same directory as input)
- **Hit condition**: input file sha256 + AI params (model + target-lang + prompt_extra) all match
- **Auto-saved**: after every successful translation (including `--dry-run`)
- **Force retranslate**: `--no-cache`

## Model Defaults

- Whisper: `base` (balance of speed and accuracy)
- Ollama: `maternion/hy-mt2:1.8b` (good Chinese↔English translation)
- DeepSeek: `deepseek-v4-flash` (fast and cheap)

## Logging

- All output via `log()` helper with ISO timestamps
- Per-chunk translation progress printed immediately (not batched)
- Retry attempts logged with attempt count

## Testing

```
python3 fastclip_subtitle.py --step translate --input test.ass --dry-run
python3 fastclip_subtitle.py --step translate --input test.ass --out-fmt srt -o /tmp/test.srt

---

# Mask/Overlay Tool (`fastclip_mask.py`)

## Purpose

Interactive GUI tool for video masking + subtitle burn-in.
Designed to work with subtitle files produced by `fastclip-subtitle`.

## CLI Parameters

| Param | Description |
|-------|-------------|
| `--input-video` (required) | Input video path |
| `--input-subtitle` | ASS subtitle file for burn-in (default: `{video_name}.ass` in same directory) |
| `--ss` | Start time / screenshot point — frame number or timestamp (e.g. `102` or `1:30`) |
| `--size` | Output resolution (e.g. `1280x720`, default: source resolution) |
| `--scale` | Window zoom factor (default: `1.0`) |
| `--output`, `-o` | Output file path (default: auto-versioned `{name}-masked-v{n}.mp4`) |
| `--dry-run` | Print ffmpeg command without running |
| `--bleep-words` | Regex patterns for words to bleep, e.g. `"fuck\|shit\|操"`. The ENTIRE subtitle segment containing a match is bleeped (not just the word). Matched case-insensitively. |

## Bleep (Audio Muting)

Added to existing mask/subtitle workflow via `--bleep-words`:

1. Matches each subtitle segment's text against the regex pattern
2. Bleeps the ENTIRE segment duration containing the match (not just the matched word)
3. Merges adjacent/overlapping segments (±100ms)
4. Replaces audio with 1 kHz sine tone via `volume=enable=…:volume=0` + `aevalsrc` + `amix`
5. Works on both monolingual and bilingual ASS files (no dependency on `\k` tags)

Example: `python3 fastclip_mask.py --input-video input.mp4 --bleep-words "fuck|shit|操" --dry-run`

## Interactive GUI Controls

| Key | Action |
|-----|--------|
| **Drag** (mask mode) | Draw rectangle → add mask region (blur/mosaic/both) |
| **Drag** (subtitle mode) | Move subtitle position |
| **M** | Cycle mask type (blur → mosaic → both) |
| **B** | Cycle subtitle background opacity (0–10, 0=none) |
| **+ / -** | Increase / decrease font size |
| **P** | Toggle mask mode / subtitle drag mode |
| **Del** | Undo last mask region |
| **Space** | Confirm and proceed |
| **Esc** | Cancel |

## Mask Types

| Type | Effect |
|------|--------|
| `blur` | Gaussian blur (gblur sigma=15) |
| `mosaic` | Pixelation (scale down → nearest neighbor up) |
| `both` | blur + mosaic combined |

## Output

- Auto-versioned filename: `{video}-masked-v1.mp4`, `-v2.mp4`, …
- Saves in the same directory as the input video
- ASS file is modified in-place with new style and position tags
```
