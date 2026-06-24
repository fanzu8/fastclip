#!/usr/bin/env python3
"""
Video/Audio → Bilingual Subtitles (ASS/SRT/VTT)

Two-stage: transcribe (speech recognition) + translate (AI translation), independent execution.
AI: local via Ollama, remote via DeepSeek API. Use --ai-list-models to list available models.
Cache: auto-cached by input file + AI params, --no-cache to skip.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import zhconv
except ImportError:
    print("Requires: pip install zhconv")
    sys.exit(1)


def _extract_audio(video: str, audio: str):
    subprocess.run(['ffmpeg', '-y', '-i', video, '-vn',
                    '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', audio],
                   capture_output=True, check=True)


def _transcribe(audio: str, lang: str = None, model: str = 'base', vad_threshold: float = 0) -> list:
    if not WHISPER_AVAILABLE:
        raise ImportError("pip install faster-whisper")
    m = WhisperModel(model, device="cpu", compute_type="int8")
    kwargs = dict(language=lang, word_timestamps=True)
    if vad_threshold > 0:
        kwargs['vad_filter'] = True
        kwargs['vad_parameters'] = dict(threshold=vad_threshold)
    segs, _ = m.transcribe(audio, **kwargs)
    result = []
    for s in segs:
        seg = {'start': s.start, 'end': s.end, 'text': s.text.strip()}
        if hasattr(s, 'words') and s.words:
            seg['words'] = [{'word': w.word.strip(), 'start': w.start, 'end': w.end}
                           for w in s.words]
        result.append(seg)
    return result


def _split_segments(segs, max_chars=0):
    PUNCT = '。！？!?.,;；、：:」』""''…，'
    result = []
    for s in segs:
        txt = s['text'].strip()
        if not txt:
            result.append(s)
            continue

        # 1. Split at pause boundaries
        raw_parts = [p.strip() for p in re.split(r'(?<=[。！？.!?；;、，,])\s*', txt) if p.strip()]
        if not raw_parts:
            raw_parts = [txt]

        # 2. Split CJK text at spaces (Chinese phrase breaks)
        spaced_parts = []
        for p in raw_parts:
            cjk_count = sum(1 for c in p if '\u4e00' <= c <= '\u9fff')
            if cjk_count > len(p) * 0.3 and ' ' in p:
                spaced_parts.extend([s.strip() for s in p.split() if s.strip()])
            else:
                spaced_parts.append(p)

        # 3. Further split long parts at word boundaries (when --max-chars > 0)
        final_parts = []
        for p in spaced_parts:
            if max_chars > 0:
                while len(p) > max_chars:
                    if ' ' in p:
                        pos = p.rfind(' ', 0, max_chars)
                        if pos < max_chars // 3:
                            pos = max_chars
                    else:
                        pos = max_chars
                    final_parts.append(p[:pos].strip())
                    p = p[pos:].strip()
            if p:
                final_parts.append(p)

        # 4. Replace punctuation with spaces, collapse whitespace
        final_parts = [re.sub(r'\s+', ' ', re.sub(f'[{PUNCT}]', ' ', p)).strip() for p in final_parts]
        final_parts = [p for p in final_parts if p]

        if not final_parts:
            result.append(s)
            continue

        if len(final_parts) == 1:
            s['text'] = final_parts[0]
            result.append(s)
            continue

        # 5. Distribute timing proportionally
        dur = s['end'] - s['start']
        total = sum(len(p) for p in final_parts)
        if total == 0:
            result.append(s)
            continue

        cursor = s['start']
        for i, p in enumerate(final_parts):
            frac = len(p) / total
            seg_dur = max(dur * frac, 0.3)
            if i == len(final_parts) - 1:
                end = s['end']
            else:
                end = min(cursor + seg_dur, s['end'])
            result.append({'start': cursor, 'end': max(end, cursor + 0.3), 'text': p})
            cursor = end
    return result


def log(msg):
    from datetime import datetime, timezone
    print(f"[{datetime.now(timezone.utc).astimezone().isoformat()}] {msg}")


def gen_output_path(file_path, suffix="-transcript", fmt="ass"):
    ext = FORMAT_EXT[fmt]
    base = os.path.splitext(os.path.basename(file_path))[0]
    pat = re.compile(rf'{re.escape(base)}{re.escape(suffix)}-v(\d+){re.escape(ext)}$')
    outdir = os.path.dirname(file_path) or '.'
    exist = [int(m.group(1)) for f in os.listdir(outdir) for m in [pat.match(f)] if m]
    ver = max(exist) + 1 if exist else 1
    return os.path.join(outdir, f"{base}{suffix}-v{ver}{ext}")


def _ts(t):
    t = t.replace(',', '.')
    h, m, s = t.split(':')
    return int(h) * 3600 + int(m) * 60 + float(s)


def read_ass_segs(path):
    segs = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            if not line.startswith('Dialogue:'):
                continue
            line = re.sub(r'(\d+:\d+:\d+),(\d+)', r'\1.\2', line)
            parts = line.split(',', 9)
            if len(parts) < 10:
                continue
            st = _ts(parts[1].strip())
            et = _ts(parts[2].strip())
            txt = parts[9].strip()
            # Parse \k tags for word timestamps
            words = []
            pos = 0
            for m in re.finditer(r'\{[^}]*\\k(\d+)\}([^{]*)', txt):
                dur_cs = int(m.group(1))
                w_text = m.group(2).strip()
                w_start = st + pos
                w_end = w_start + dur_cs / 100.0
                words.append({'word': w_text, 'start': w_start, 'end': w_end})
                pos += dur_cs / 100.0
            txt = re.sub(r'\{.*?\}', '', txt)
            txt = txt.split('\\N')[0]
            seg = {'start': st, 'end': et, 'text': txt}
            if words:
                seg['words'] = words
            segs.append(seg)
    return segs


def read_srt_segs(path):
    segs = []
    with open(path, encoding='utf-8') as f:
        raw = f.read()
    blocks = re.split(r'\n\n+', raw.strip())
    for b in blocks:
        lines = b.split('\n')
        if len(lines) < 3:
            continue
        time_line = None
        for l in lines:
            if '-->' in l:
                time_line = l
                break
        if not time_line:
            continue
        parts = time_line.split('-->')
        st = _ts(parts[0].strip().replace(',', '.'))
        et = _ts(parts[1].strip().replace(',', '.'))
        txt = '\n'.join(l for l in lines if '-->' not in l and not l.isdigit())
        if txt:
            segs.append({'start': st, 'end': et, 'text': txt.strip().split('\n')[0]})
    return segs


def read_vtt_segs(path):
    segs = []
    with open(path, encoding='utf-8') as f:
        raw = f.read()
    blocks = re.split(r'\n\n+', raw.strip())
    for b in blocks:
        lines = b.split('\n')
        if not lines or lines[0] == 'WEBVTT':
            continue
        time_line = None
        for l in lines:
            if '-->' in l:
                time_line = l
                break
        if not time_line:
            continue
        parts = time_line.split('-->')
        st = _ts(parts[0].strip())
        et = _ts(parts[1].strip())
        txt = '\n'.join(l for l in lines if '-->' not in l)
        if txt:
            segs.append({'start': st, 'end': et, 'text': txt.strip().split('\n')[0]})
    return segs


READERS = {'ass': read_ass_segs, 'srt': read_srt_segs, 'vtt': read_vtt_segs}


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()


def _cache_path(input_path):
    return input_path + ".vp-cache.json"


def _load_cache(input_path, params_key):
    path = _cache_path(input_path)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        data = json.load(f)
    if data.get("input_sha256") != _file_sha256(input_path):
        return None
    if data.get("params_key") != params_key:
        return None
    return data.get("results")


def _save_cache(input_path, params_key, results):
    path = _cache_path(input_path)
    data = {"input_sha256": _file_sha256(input_path), "params_key": params_key,
            "results": results}
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)


def _params_key(model, trg_lang, prompt_extra):
    h = hashlib.sha256()
    for s in (model or '', trg_lang or '', prompt_extra or ''):
        h.update(s.encode())
    return h.hexdigest()


def _detect_lang_from_text(texts):
    cjk = sum(1 for t in texts for c in t if '\u4e00' <= c <= '\u9fff')
    total = sum(len(t) for t in texts)
    return 'zh' if total > 0 and cjk / total > 0.3 else 'en'


LANG_NAMES = {
    'zh': 'Chinese', 'en': 'English', 'ja': 'Japanese', 'ko': 'Korean',
    'fr': 'French', 'de': 'German', 'es': 'Spanish', 'pt': 'Portuguese',
    'th': 'Thai', 'vi': 'Vietnamese', 'ar': 'Arabic', 'ru': 'Russian',
}


def fmt_srt_time(t):
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace('.', ',')


def _ass_karaoke(text, start, end):
    """Wrap each word in ASS karaoke tags with proportional timing.
    Splits by spaces (English) or by character (CJK)."""
    words = text.split()
    if len(words) < 2:
        words = list(text)  # CJK: each character is a karaoke unit
    if len(words) < 2:
        return text
    total_chars = sum(len(w) for w in words)
    seg_dur_cs = int((end - start) * 100)
    if total_chars == 0 or seg_dur_cs == 0:
        return text
    parts = []
    for w in words:
        dur_cs = max(1, int(seg_dur_cs * len(w) / total_chars))
        parts.append(f"{{\\k{dur_cs}}}{w}")
    return ''.join(parts)


def fmt_ass_time(t):
    """ASS timestamp: h:mm:ss.cc (centiseconds, 2 digits).
    libass rejects 3-digit millisecond timestamps (SRT-style)."""
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = int(t % 60)
    cs = int(round((t - int(t)) * 100))
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def gen_ass(segs, path, w=1280, h=720, fs=32):
    pc = "&H00FFFFFF"
    bc = "&H4CB2B2B2"
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Default,Microsoft YaHei,{fs},{pc},&H000000FF,&H00000000,{bc},0,0,0,0,100,100,0,0,1,2,0,2,10,10,10,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for s in segs:
        st = fmt_ass_time(s['start'])
        et = fmt_ass_time(s['end'])
        txt = _ass_karaoke(s['text'], s['start'], s['end'])
        tr = s.get('translated', '')
        line = f"Dialogue: 0,{st},{et},Default,,0,0,0,,{txt}" + (f"\\N{tr}" if tr else "")
        lines.append(line)
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


def gen_srt(segs, path):
    out = []
    for i, s in enumerate(segs, 1):
        st = fmt_srt_time(s['start'])
        et = fmt_srt_time(s['end'])
        txt = s['text']
        tr = s.get('translated', '')
        body = txt + (f"\n{tr}" if tr else "")
        out.append(f"{i}\n{st} --> {et}\n{body}\n")
    Path(path).write_text('\n'.join(out), encoding='utf-8')


def gen_vtt(segs, path):
    out = ["WEBVTT", ""]
    for i, s in enumerate(segs, 1):
        st = fmt_srt_time(s['start']).replace(',', '.')
        et = fmt_srt_time(s['end']).replace(',', '.')
        txt = s['text']
        tr = s.get('translated', '')
        body = txt + (f"\n{tr}" if tr else "")
        out.append(f"{st} --> {et}\n{body}\n")
    Path(path).write_text('\n'.join(out), encoding='utf-8')


FORMAT_EXT = {'ass': '.ass', 'srt': '.srt', 'vtt': '.vtt'}
AUDIO_EXTS = ('.mp3', '.wav', '.flac', '.m4a', '.ogg', '.wma')


def write_subtitles(segs, path, fmt):
    if fmt == 'ass':
        gen_ass(segs, path)
    elif fmt == 'srt':
        gen_srt(segs, path)
    elif fmt == 'vtt':
        gen_vtt(segs, path)


BASE_PROMPT = (
    "Translate the following {src} sentences to {trg}. "
    "Output ONLY the translations, one per line, numbered the same way. "
    "Keep the line numbers. No explanations."
)

DUAL_PROMPT = (
    "For each sentence below, output the corrected {src} text and the {trg} translation, "
    "separated by \" ||| \".\n"
    "Format: N. corrected {src} ||| {trg}\n"
)


def _call_llm(prompt, model, provider, api_key, ollama_url, timeout):
    if provider == 'deepseek':
        key = api_key or os.environ.get('DEEPSEEK_API_KEY', '')
        if not key:
            log("deepseek requires --ai-api-key or DEEPSEEK_API_KEY environment variable")
            sys.exit(1)
        base = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
        body = json.dumps({
            'model': model, 'stream': False, 'temperature': 0.1,
            'messages': [{'role': 'user', 'content': prompt}],
        }).encode()
        req = urllib.request.Request(base + '/v1/chat/completions', body,
                                     {'Content-Type': 'application/json',
                                      'Authorization': f'Bearer {key}'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())['choices'][0]['message']['content']
    else:
        url = (ollama_url or 'http://localhost:11434') + '/api/generate'
        body = json.dumps({
            'model': model, 'prompt': prompt, 'stream': False,
            'options': {'temperature': 0.1},
        }).encode()
        req = urllib.request.Request(url, body, {'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read()).get('response', '')


def translate_chunk(texts, src_lang, trg_lang, model, timeout, retries, prompt_extra=None, dual=False, ollama_url=None, provider='ollama', api_key=None):
    lines = '\n'.join(f'{i+1}. {t}' for i, t in enumerate(texts))
    src_name = LANG_NAMES.get(src_lang, src_lang)
    trg_name = LANG_NAMES.get(trg_lang, trg_lang)
    if prompt_extra and dual:
        prompt = DUAL_PROMPT.format(src=src_name, trg=trg_name)
        if prompt_extra:
            prompt += prompt_extra + '\n'
        prompt += '\n' + lines
    else:
        prompt = BASE_PROMPT.format(src=src_name, trg=trg_name)
        if prompt_extra:
            prompt += ' ' + prompt_extra
        prompt += '\n\n' + lines
    for attempt in range(1, retries + 1):
        try:
            reply = _call_llm(prompt, model, provider, api_key, ollama_url, timeout)
            if prompt_extra and dual:
                items = []
                sep_count = 0
                for idx, line in enumerate(reply.split('\n')):
                    line = line.strip()
                    if not line:
                        continue
                    line = re.sub(r'^\d+\.\s*', '', line)
                    if ' ||| ' in line:
                        src, tgt = line.split(' ||| ', 1)
                        items.append({'text': src.strip(), 'translated': tgt.strip()})
                        sep_count += 1
                    else:
                        items.append({'text': texts[len(items)], 'translated': line})
                if sep_count < len(items) * 0.3:
                    log("dual format recognition rate low, falling back to translation only")
                    return [r['translated'] for r in items][:len(texts)]
                return items[:len(texts)]
            else:
                result = []
                for line in reply.split('\n'):
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split('. ', 1)
                    if len(parts) == 2 and parts[0].isdigit():
                        result.append(parts[1])
                    else:
                        result.append(line)
                if len(result) != len(texts):
                    result = [l for l in reply.split('\n') if l.strip()]
                return result[:len(texts)]
        except Exception as e:
            if attempt < retries:
                log(f"AI translation error (retry {attempt}/{retries}): {e}")
            else:
                log(f"AI translation error (max retries {retries} reached): {e}")
    return None


def translate_all(texts, src_lang, trg_lang, model, timeout, chunk_size, retries,
                  prompt_extra=None, cache_path=None, cache_key=None, no_cache=False, ollama_url=None, segs=None, dual=False, provider='ollama', api_key=None):
    if not no_cache and cache_path and cache_key:
        cached = _load_cache(cache_path, cache_key)
        if cached is not None and len(cached) == len(texts):
            log(f"Cache hit ({_cache_path(cache_path)}) {len(cached)} entries")
            return cached

    all_results = []
    total = len(texts)
    for i in range(0, total, chunk_size):
        chunk = texts[i:i + chunk_size]
        end = min(i + chunk_size, total)
        log(f"Translating [{i+1}-{end}/{total}] ...")
        result = translate_chunk(chunk, src_lang, trg_lang, model, timeout, retries, prompt_extra, dual, ollama_url, provider, api_key)
        if result is None:
            return None
        all_results.extend(result)
        for j, r in enumerate(result):
            idx = i + 1 + j
            src_txt = (r['text'] if isinstance(r, dict) else chunk[j])[:30]
            tgt_txt = (r['translated'] if isinstance(r, dict) else r)[:30]
            if segs:
                t = fmt_srt_time(segs[i + j]['start'])
                log(f"  [{t}] [{idx}/{total}] {src_txt} -> {tgt_txt}")
            else:
                log(f"  [{idx}/{total}] {src_txt} -> {tgt_txt}")

    if not no_cache and cache_path and cache_key:
        _save_cache(cache_path, cache_key, all_results)
        log(f"Cache saved ({_cache_path(cache_path)})")
    return all_results


def run_transcribe(video, model, source_lang, output, fmt="ass", max_chars=0, vad_threshold=0):
    if not WHISPER_AVAILABLE:
        log("Requires faster-whisper: pip install faster-whisper")
        sys.exit(1)

    is_audio = video.lower().endswith(AUDIO_EXTS)
    log(f"{'Audio' if is_audio else 'Extracting audio'} {video}")
    temp_dir = tempfile.mkdtemp(prefix='vp_sub_')
    try:
        audio = video if is_audio else os.path.join(temp_dir, 'audio.wav')
        if not is_audio:
            _extract_audio(video, audio)

        log(f"Speech recognition model={model}, language={source_lang}")
        if source_lang == 'auto':
            segs = _transcribe(audio, lang=None, model=model, vad_threshold=vad_threshold)
        else:
            segs = _transcribe(audio, lang=source_lang, model=model, vad_threshold=vad_threshold)

        segs = _split_segments(segs, max_chars)
        log(f"Segments after sentence splitting: {len(segs)}")

        if source_lang == 'zh' or (source_lang == 'auto' and _detect_lang_from_text([s['text'] for s in segs]) == 'zh'):
            log("Traditional to Simplified ...")
            for s in segs:
                s['text'] = zhconv.convert(s['text'], 'zh-cn')

        for s in segs:
            s['translated'] = ''

        if output:
            write_subtitles(segs, output, fmt)
            log(f"Transcript -> {output} [{len(segs)} segments]")
        return segs
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def run_translate(input_path, input_fmt, source_lang, trg_lang, output, model, timeout, chunk_size, retries, fmt="ass", dry_run=False, prompt_extra=None, no_cache=False, ollama_url=None, dual=False, provider='ollama', api_key=None):
    log(f"Reading {input_path}")
    reader = READERS[input_fmt]
    segs = reader(input_path)
    if not segs:
        log("No subtitles found in file")
        sys.exit(1)
    log(f"Total {len(segs)} entries")

    if source_lang == 'auto':
        source_lang = _detect_lang_from_text([s['text'] for s in segs])
        log(f"Detected source language: {LANG_NAMES.get(source_lang, source_lang)}")
    if trg_lang is None:
        trg_lang = 'en' if source_lang == 'zh' else 'zh'

    if source_lang == 'zh':
        log("Traditional to Simplified ...")
        for s in segs:
            s['text'] = zhconv.convert(s['text'], 'zh-cn')

    log(f"AI translation {LANG_NAMES.get(source_lang,source_lang)}->{LANG_NAMES.get(trg_lang,trg_lang)}, model={model}")
    texts = [s['text'] for s in segs]
    ck = _params_key(model, trg_lang, prompt_extra)
    translated = translate_all(texts, source_lang, trg_lang, model, timeout, chunk_size, retries,
                                prompt_extra, cache_path=input_path, cache_key=ck, no_cache=no_cache,
                                ollama_url=ollama_url, segs=segs, dual=dual, provider=provider, api_key=api_key)
    if translated is None:
        log("Translation failed, outputting source-only subtitles")
        for s in segs:
            s['translated'] = ''
    else:
        for s, r in zip(segs, translated):
            if isinstance(r, dict):
                s['text'] = r['text']
                s['translated'] = r['translated']
            else:
                s['translated'] = r

    if dry_run:
        log("--dry-run enabled, no file written")
        return segs

    write_subtitles(segs, output, fmt)
    log(f"Translation -> {output}")
    return segs


def run_all(video, whisper_model, source_lang, trg_lang, output, ai_model, timeout, chunk_size, retries, fmt="ass", dry_run=False, prompt_extra=None, no_cache=False, ollama_url=None, dual=False, provider='ollama', api_key=None, max_chars=0, vad_threshold=0):
    sub_path = gen_output_path(video, suffix="-transcript", fmt=fmt)
    segs = run_transcribe(video, whisper_model, source_lang, sub_path, fmt, max_chars, vad_threshold=vad_threshold)
    if source_lang == 'auto':
        source_lang = _detect_lang_from_text([s['text'] for s in segs])
        log(f"Detected source language: {LANG_NAMES.get(source_lang, source_lang)}")
    if trg_lang is None:
        trg_lang = 'en' if source_lang == 'zh' else 'zh'
    texts = [s['text'] for s in segs]
    log(f"AI translation {LANG_NAMES.get(source_lang,source_lang)}->{LANG_NAMES.get(trg_lang,trg_lang)}, model={ai_model}")
    ck = _params_key(ai_model, trg_lang, prompt_extra)
    translated = translate_all(texts, source_lang, trg_lang, ai_model, timeout, chunk_size, retries,
                                prompt_extra, cache_path=video, cache_key=ck, no_cache=no_cache,
                                ollama_url=ollama_url, segs=segs, dual=dual, provider=provider, api_key=api_key)
    if translated is None:
        log("Translation failed, outputting source-only subtitles")
        for s in segs:
            s['translated'] = ''
    else:
        for s, r in zip(segs, translated):
            if isinstance(r, dict):
                s['text'] = r['text']
                s['translated'] = r['translated']
            else:
                s['translated'] = r

    if dry_run:
        log("--dry-run enabled, no file written")
        return segs

    write_subtitles(segs, output, fmt)
    log(f"Bilingual subtitles -> {output}")
    return segs


def main():
    p = argparse.ArgumentParser(
        description='Video/Audio → Bilingual Subtitles. Two-stage: transcribe (speech recognition) + translate (AI translation). AI: local via Ollama, remote via DeepSeek.',
        epilog='''Examples:
  %(prog)s --input input.mp4                                         # Full pipeline
  %(prog)s --step translate --input sub.srt --ai-provider deepseek --ai-model deepseek-v4-flash --ai-api-key sk-xxx --target-lang en --ai-prompt "keep technical terms"
  %(prog)s --step translate --input sub.srt --ai-prompt "correct technical terms" --ai-dual
  %(prog)s --step translate --input sub.srt --dry-run                # Print only, no file write''',
        formatter_class=argparse.RawDescriptionHelpFormatter)

    p.add_argument('--input', help='Input file: video/audio for transcribe/all, subtitle (.srt/.ass/.vtt) for translate')

    tx = p.add_argument_group('Transcribe options')
    tx.add_argument('--whisper', default='base', help='Whisper model (default base) tiny/base/small/medium/large')
    tx.add_argument('--source-lang', default='auto',
                    help='Source video/subtitle language (default auto detect) zh/en/ja/ko/fr/de/es/pt/th/vi/ar/ru')
    tx.add_argument('--max-chars', type=int, default=0,
                    help='Max characters per subtitle line (default 0 = no char-limit split). Splits long lines at word boundaries')
    tx.add_argument('--vad-threshold', type=float, default=0,
                    help='VAD voice activity detection threshold (default 0 = disabled). Set >0 to enable (e.g. 0.5), trims silence at start/end')

    tl = p.add_argument_group('Translate options')
    tl.add_argument('--target-lang', default=None,
                    help='Target translation language. Auto: if source is Chinese → en, else → zh. Choices: zh/en/ja/ko/fr/de/es/pt/th/vi/ar/ru')
    tl.add_argument('--ai-provider', choices=['ollama', 'deepseek'], default='ollama',
                    help='AI provider (default ollama)')
    tl.add_argument('--ai-model', default='maternion/hy-mt2:1.8b',
                    help='AI model (default maternion/hy-mt2:1.8b; deepseek recommended deepseek-v4-flash)')
    tl.add_argument('--ai-api-key',
                    help='API Key (deepseek required, default $DEEPSEEK_API_KEY)')
    tl.add_argument('--ai-ollama-url', default='http://localhost:11434',
                    help='Ollama API URL (default http://localhost:11434)')
    tl.add_argument('--ai-prompt',
                    help='Additional AI prompt for translation, applies to --target-lang output. With --ai-dual, also corrects --source-lang text')
    tl.add_argument('--ai-dual', action='store_true',
                    help='--ai-prompt also corrects source text. Default only affects translation output, enabling also corrects source text')
    tl.add_argument('--ai-list-models', action='store_true',
                    help='List available models for provider and exit (use with --ai-provider)')
    tl.add_argument('--timeout', type=int, default=60,
                    help='Timeout per API call in seconds (default 60)')
    tl.add_argument('--retries', type=int, default=3,
                    help='Max translation retries (default 3)')
    tl.add_argument('--chunk-size', type=int, default=100,
                    help='Number of segments per batch (default 20)')
    tl.add_argument('--no-cache', action='store_true',
                    help='Ignore cache, force re-translation')
    tl.add_argument('--dry-run', action='store_true',
                    help='Print translation results only, no file write')

    p.add_argument('--step', choices=['all', 'transcribe', 'translate'], default='all',
                   help='Execution step (default all) all/transcribe/translate')
    p.add_argument('--out-fmt', choices=['ass', 'srt', 'vtt'], default='ass',
                   help='Output subtitle format (default ass)')
    p.add_argument('-o', '--output', default=None,
                   help='Output file path (default: versioned in same dir)')
    args = p.parse_args()

    if args.ai_provider == 'deepseek' and args.ai_model == 'maternion/hy-mt2:1.8b':
        args.ai_model = 'deepseek-v4-flash'

    if args.ai_list_models:
        if args.ai_provider == 'deepseek':
            key = args.ai_api_key or os.environ.get('DEEPSEEK_API_KEY', '')
            if not key:
                log("deepseek --ai-list-models requires --ai-api-key or DEEPSEEK_API_KEY environment variable")
                sys.exit(1)
            base = os.environ.get('DEEPSEEK_BASE_URL', 'https://api.deepseek.com').rstrip('/')
            req = urllib.request.Request(base + '/models',
                                         headers={'Authorization': f'Bearer {key}'})
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                models = json.loads(resp.read())['data']
            print(f"DeepSeek available models ({base}):")
            for m in models:
                print(f"  {m['id']}")
        else:
            os.system(f"ollama list 2>/dev/null || echo 'ollama command not found'")
        sys.exit(0)

    SUBTITLE_EXTS = ('.ass', '.srt', '.vtt')
    VIDEO_AUDIO_EXTS = ('.mp4', '.mkv', '.webm', '.mov', '.avi', '.flv',
                        '.mp3', '.wav', '.flac', '.m4a', '.ogg', '.wma')

    if args.step == 'translate':
        if not args.input:
            log("--step translate requires --input to specify subtitle file")
            sys.exit(1)
        ext = os.path.splitext(args.input)[1].lower()
        if ext in VIDEO_AUDIO_EXTS:
            log(f"--input '{args.input}' is a video/audio file; --step translate expects a subtitle file (.srt/.ass/.vtt), use --step all or --step transcribe for video/audio")
            sys.exit(1)
        input_fmt = ext.lstrip('.') if ext in SUBTITLE_EXTS else 'ass'
        out = args.output or gen_output_path(args.input, suffix="-bilingual", fmt=args.out_fmt)
        dual = bool(args.ai_prompt) and args.ai_dual
        run_translate(args.input, input_fmt, args.source_lang, args.target_lang, out,
                      args.ai_model, args.timeout, args.chunk_size, args.retries,
                       fmt=args.out_fmt, dry_run=args.dry_run, prompt_extra=args.ai_prompt,
                       no_cache=args.no_cache, ollama_url=args.ai_ollama_url, dual=dual,
                       provider=args.ai_provider, api_key=args.ai_api_key)
        return

    if not args.input:
        log("--step all/transcribe requires --input to specify a video/audio file")
        sys.exit(1)
    ext = os.path.splitext(args.input)[1].lower()
    if ext in SUBTITLE_EXTS:
        log(f"--input '{args.input}' is a subtitle file; transcribe/all step expects a video/audio file, use --step translate for subtitles")
        sys.exit(1)
    if ext not in VIDEO_AUDIO_EXTS:
        log("Requires a video or audio file as input")
        sys.exit(1)

    if args.step == 'transcribe':
        out = args.output or gen_output_path(args.input, suffix="-transcript", fmt=args.out_fmt)
        run_transcribe(args.input, args.whisper, args.source_lang, out, fmt=args.out_fmt,
                       max_chars=args.max_chars, vad_threshold=args.vad_threshold)
    else:
        out = args.output or gen_output_path(args.input, suffix="-bilingual", fmt=args.out_fmt)
        dual = bool(args.ai_prompt) and args.ai_dual
        run_all(args.input, args.whisper, args.source_lang, args.target_lang, out,
                args.ai_model, args.timeout, args.chunk_size, args.retries,
                fmt=args.out_fmt, dry_run=args.dry_run, prompt_extra=args.ai_prompt,
                no_cache=args.no_cache, ollama_url=args.ai_ollama_url, dual=dual,
                provider=args.ai_provider, api_key=args.ai_api_key, max_chars=args.max_chars,
                vad_threshold=args.vad_threshold)


if __name__ == '__main__':
    main()
    sys.exit(0)
