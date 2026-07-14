#!/usr/bin/env python3
"""Transcribe a meeting recording into a speaker-labelled Markdown transcript.

Engine: faster-whisper directly (robust & light on Apple Silicon). Diarization
(optional) via pyannote.audio, only when HF_TOKEN is set.

Strategy for a 2-channel recording (L = your mic, R = call audio):
  * left  channel -> transcribed alone, everything is labelled "Вы"
  * right channel -> transcribed; if HF_TOKEN is set, pyannote splits it into
                     "Спикер 1..N", otherwise it is labelled "Собеседник"
  * both are merged and sorted by time.

For a mono / single-channel file (or --no-split) the whole mix is transcribed and,
if a token is present, diarized at once.

Runs fully locally on CPU (M-series). Free forever, audio never leaves the machine.
"""
import os
import sys
from pathlib import Path

# Re-exec under the project venv so `./transcribe.py` works without activation.
_VENV_PY = Path(__file__).resolve().parent / ".venv" / "bin" / "python"
if _VENV_PY.exists() and Path(sys.prefix).resolve() != _VENV_PY.parent.parent.resolve():
    os.execv(str(_VENV_PY), [str(_VENV_PY), *sys.argv])

import argparse
import subprocess
import tempfile

# Guard against OpenMP duplicate-runtime abort / thread oversubscription on macOS.
# Must be set before native libs (ctranslate2, onnxruntime) load.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops -> CPU

DEVICE = "cpu"
COMPUTE_TYPE = "int8"
DIARIZE_MODEL = "pyannote/speaker-diarization-community-1"

# MLX runs Whisper on the Apple-Silicon GPU (Metal) — ~5x faster than faster-whisper
# (CPU-only via CTranslate2, which has no Metal backend). Same weights, same quality.
MLX_REPOS = {
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "medium":   "mlx-community/whisper-medium-mlx",
    "small":    "mlx-community/whisper-small-mlx",
    "tiny":     "mlx-community/whisper-tiny-mlx",
}

ROOT = Path(__file__).resolve().parent


def log(msg: str) -> None:
    print(f"  {msg}", file=sys.stderr, flush=True)


def pick_engine(requested: str) -> str:
    """'mlx' (GPU) | 'faster' (CPU) | 'auto' -> prefer MLX (GPU) when importable."""
    if requested == "faster":
        return "faster"
    try:
        import mlx_whisper  # noqa: F401
        return "mlx"
    except Exception:
        if requested == "mlx":
            log("mlx-whisper недоступен — откатываюсь на faster-whisper (CPU).")
        return "faster"


def probe_channels(path: Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=channels", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True,
    )
    try:
        return int(out.stdout.strip())
    except ValueError:
        return 1


def extract_channel(src: Path, channel: str, dst: Path) -> None:
    """channel: 'left' or 'right' -> mono 16k wav."""
    pan = "pan=mono|c0=c0" if channel == "left" else "pan=mono|c0=c1"
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
         "-i", str(src), "-af", f"{pan},aresample=16000", "-ac", "1", str(dst)],
        check=True,
    )


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def vad_speech_regions(audio_path: Path):
    """Silero-VAD speech regions [(start_s, end_s)] via faster-whisper's bundled model.

    MLX Whisper has no built-in VAD and hallucinates on silence ("Спасибо", "Thank
    you", subtitle credits). We run Silero over the audio and keep only transcript
    segments that overlap real speech. Returns None if VAD is unavailable.
    """
    try:
        from faster_whisper.audio import decode_audio
        from faster_whisper.vad import get_speech_timestamps
    except Exception:
        return None
    audio = decode_audio(str(audio_path), sampling_rate=16000)
    ts = get_speech_timestamps(audio, sampling_rate=16000)
    return [(t["start"] / 16000.0, t["end"] / 16000.0) for t in ts]


def drop_nonspeech(segs: list, regions) -> int:
    """Keep only segments overlapping a VAD speech region. Returns #dropped."""
    if not regions:
        return 0
    kept = [s for s in segs
            if any(min(s["end"], b) - max(s["start"], a) > 0 for a, b in regions)]
    dropped = len(segs) - len(kept)
    segs[:] = kept
    return dropped


def merge_regions(regions, max_len: float = 30.0, max_gap: float = 0.8) -> list:
    """Coalesce VAD speech regions into chunks (<=max_len, joined if gap<max_gap)."""
    chunks, cs, ce = [], None, None
    for a, b in regions:
        if cs is None:
            cs, ce = a, b
        elif a - ce < max_gap and b - cs <= max_len:
            ce = b
        else:
            chunks.append((cs, ce))
            cs, ce = a, b
    if cs is not None:
        chunks.append((cs, ce))
    return chunks


# Stock Whisper hallucinations that surface on near-silence / chunk edges.
_HALLUCINATIONS = ("субтитр", "dimatorzok", "продолжение следует", "спасибо за просмотр",
                   "редактор субтитров", "amara.org", "субтитры делал",
                   "thank you", "thanks for watching", "please subscribe")


def is_hallucination(text: str) -> bool:
    t = text.lower()
    return any(h in t for h in _HALLUCINATIONS)


def is_repetition_loop(text: str) -> bool:
    """True if one token dominates the segment — Whisper's stuck-loop artifact
    ("он, он, он, …", "все все все …") that survives on degraded/echoey audio."""
    words = [w.strip(".,!?—-").lower() for w in text.split()]
    words = [w for w in words if w]
    if len(words) < 8:
        return False
    from collections import Counter
    top = Counter(words).most_common(1)[0][1]
    return top / len(words) > 0.5


def transcribe_file(engine: str, model, audio_path: Path, language: str,
                    label: str = "") -> list:
    """Return [{start, end, text}] segments for one audio file.

    engine='mlx'  -> GPU (Metal), returns all segments at once (fast, no live %).
    engine='faster' -> CPU, streams segments and prints live "прогресс: N%".
    `model` is the MLX repo string for mlx, or a faster-whisper WhisperModel.
    """
    lang = None if language == "auto" else language
    tag = f"{label} " if label else ""

    if engine == "mlx":
        import mlx_whisper
        # MLX has no VAD and loops/hallucinates on long silent or quiet stretches.
        # So we VAD-segment the audio and transcribe each speech chunk on its own
        # (like faster-whisper does internally) — robust, and gives chunk progress.
        regions = vad_speech_regions(audio_path)
        if not regions:
            log(f"{tag}VAD недоступен — распознаю файл целиком на GPU…")
            result = mlx_whisper.transcribe(str(audio_path), path_or_hf_repo=model,
                                            language=lang, word_timestamps=False)
            return [{"start": float(s["start"]), "end": float(s["end"]),
                     "text": s["text"].strip()}
                    for s in result.get("segments", []) if s.get("text", "").strip()]
        chunks = merge_regions(regions)
        log(f"{tag}распознаю на GPU: {len(chunks)} речевых фрагментов…")
        out = []
        with tempfile.TemporaryDirectory() as td:
            for i, (a, b) in enumerate(chunks):
                clip = Path(td) / f"chunk{i}.wav"
                subprocess.run(
                    ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                     "-ss", f"{a:.3f}", "-to", f"{b:.3f}", "-i", str(audio_path),
                     "-ac", "1", "-ar", "16000", str(clip)], check=True)
                r = mlx_whisper.transcribe(str(clip), path_or_hf_repo=model, language=lang,
                                           condition_on_previous_text=False,  # break loops
                                           word_timestamps=False)
                for s in r.get("segments", []):
                    text = (s.get("text") or "").strip()
                    if text and not is_hallucination(text) and not is_repetition_loop(text):
                        out.append({"start": a + float(s["start"]),
                                    "end": a + float(s["end"]), "text": text})
                pct = int(100 * (i + 1) / len(chunks))
                log(f"{tag}прогресс: {pct}% ({i + 1}/{len(chunks)} фрагм.)")
        return out

    segments, info = model.transcribe(
        str(audio_path), language=lang,
        vad_filter=True,               # built-in Silero VAD (light, skips silence)
        beam_size=5,
    )
    total = getattr(info, "duration", 0) or 0
    next_mark = 5.0
    out = []
    for s in segments:                 # generator — iterate to actually run inference
        text = (s.text or "").strip()
        if text:
            out.append({"start": float(s.start), "end": float(s.end), "text": text})
        if total:                      # progress every ~5%
            pct = 100.0 * s.end / total
            if pct >= next_mark:
                log(f"{tag}прогресс: {int(pct)}% ({int(s.end)}/{int(total)}с)")
                next_mark = (int(pct) // 5 + 1) * 5
    return out


def diarize_turns(audio_path: Path, hf_token: str, num_speakers: int | None = None) -> list:
    """Return [(start, end, speaker_label)] from pyannote, or [] on failure.

    num_speakers: if you know how many people talked (on the remote side), pass it —
    pyannote then finds exactly that many and won't merge/split by guesswork.
    """
    try:
        import torch
        from pyannote.audio import Pipeline
    except Exception as e:
        log(f"pyannote недоступен ({e}) — без разметки спикеров.")
        return []
    try:
        pipe = Pipeline.from_pretrained(DIARIZE_MODEL, token=hf_token)
        if torch.backends.mps.is_available():          # run on the M1 GPU (Metal)
            pipe.to(torch.device("mps"))
            log("диаризация на GPU (MPS)…")
        output = pipe(str(audio_path), num_speakers=num_speakers) if num_speakers \
            else pipe(str(audio_path))
    except Exception as e:
        log(f"диаризация не удалась ({e}). Проверь HF_TOKEN и доступ к модели.")
        return []
    # pyannote 4.x community-1 returns DiarizeOutput; use the exclusive (non-overlapping)
    # annotation for clean 1-speaker-per-segment assignment. Fall back for older APIs.
    annotation = getattr(output, "exclusive_speaker_diarization", None)
    if annotation is None:
        annotation = getattr(output, "speaker_diarization", output)
    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append((float(turn.start), float(turn.end), speaker))
    return turns


def assign_speakers(segs: list, turns: list) -> None:
    """Attach s['speaker_raw'] = pyannote label with the largest time overlap.

    If a segment overlaps no turn, fall back to the nearest turn in time so no
    speech is left orphaned (otherwise it would drop to a stray "Собеседник").
    """
    for s in segs:
        best, best_ov = None, 0.0
        for t_start, t_end, spk in turns:
            ov = min(s["end"], t_end) - max(s["start"], t_start)
            if ov > best_ov:
                best_ov, best = ov, spk
        if best is None and turns:                      # no overlap → nearest turn
            mid = (s["start"] + s["end"]) / 2
            best = min(turns, key=lambda t: abs(mid - (t[0] + t[1]) / 2))[2]
        s["speaker_raw"] = best


def relabel_remote(segs: list) -> None:
    """Map pyannote SPEAKER_xx -> stable 'Спикер N'; unlabelled -> 'Собеседник'."""
    if not any(s.get("speaker_raw") for s in segs):
        for s in segs:
            s["speaker"] = "Собеседник"
        return
    order: dict[str, str] = {}
    for s in sorted(segs, key=lambda x: x["start"]):
        raw = s.get("speaker_raw")
        if raw is None:
            s["speaker"] = "Собеседник"
            continue
        if raw not in order:
            order[raw] = f"Спикер {len(order) + 1}"
        s["speaker"] = order[raw]


def attribute_by_channel(segs: list, stereo_path: Path) -> None:
    """Fast 'you vs the call' split via channel energy — no pyannote needed.

    L = mic (you), R = BlackHole (the call). Your voice never enters R (it only
    carries system output), so comparing per-segment RMS reliably tags each line:
    louder-left = "Вы", louder-right = "Собеседник". Instant, works for 1-on-1.
    """
    import wave
    import numpy as np
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "stereo.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(stereo_path),
             "-ar", "16000", "-ac", "2", "-c:a", "pcm_s16le", str(wav)], check=True)
        with wave.open(str(wav), "rb") as w:
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
    a = np.frombuffer(raw, dtype=np.int16).astype(np.float32).reshape(-1, 2)
    left, right = a[:, 0], a[:, 1]
    for s in segs:
        i0 = int(s["start"] * sr)
        i1 = max(i0 + 1, int(s["end"] * sr))
        l = float(np.sqrt(np.mean(left[i0:i1] ** 2) + 1.0))
        r = float(np.sqrt(np.mean(right[i0:i1] ** 2) + 1.0))
        s["speaker"] = "Вы" if l > r else "Собеседник"


def write_markdown(segs: list, src: Path, out: Path, language: str) -> None:
    segs = sorted(segs, key=lambda x: x["start"])
    speakers = sorted({s["speaker"] for s in segs})
    lines = [
        f"# Стенограмма — {src.stem}",
        "",
        f"- Источник: `{src.name}`",
        f"- Язык: {language}",
        f"- Участников распознано: {len(speakers)} ({', '.join(speakers)})",
        "",
        "---",
        "",
    ]
    prev = None
    for s in segs:
        if s["speaker"] != prev:               # group consecutive lines per speaker
            lines.append("")
            lines.append(f"**{s['speaker']}**")
            prev = s["speaker"]
        lines.append(f"- `[{fmt_ts(s['start'])}]` {s['text']}")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Стенограмма созвона (локально, faster-whisper).")
    ap.add_argument("input", type=Path, help="wav/m4a/mp3 запись созвона")
    ap.add_argument("--language", default="ru", help="ru | en | auto (по умолчанию ru)")
    ap.add_argument("--model", default="large-v3",
                    help="small | medium | large-v3 (по умолчанию large-v3 — лучшее "
                         "качество; для скорости на длинных встречах бери medium)")
    ap.add_argument("--speakers", type=int, default=None,
                    help="сколько собеседников на звонке (без тебя) — подсказка для "
                         "диаризации, чтобы не слипались похожие голоса")
    ap.add_argument("--no-split", action="store_true",
                    help="не делить на каналы, обрабатывать весь микс")
    ap.add_argument("--no-diarize", action="store_true",
                    help="не запускать pyannote (быстро; для звонка 1-на-1 в 2-канальном "
                         "режиме каналы и так делят тебя и собеседника)")
    ap.add_argument("--engine", default="auto", choices=["auto", "mlx", "faster"],
                    help="auto (по умолчанию: GPU MLX, если есть) | mlx (GPU) | faster (CPU)")
    ap.add_argument("--out", type=Path, default=None, help="куда писать .md")
    args = ap.parse_args()

    if not args.input.exists():
        log(f"файл не найден: {args.input}")
        return 1

    hf_token = None
    if args.no_diarize:
        log("диаризация выключена (--no-diarize).")
    else:
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if not hf_token:                               # fall back to a local gitignored file
            token_file = ROOT / ".hf_token"
            if token_file.exists():
                hf_token = token_file.read_text(encoding="utf-8").strip()
        if not hf_token:
            log("HF_TOKEN не задан — спикеры не размечаются (см. README → «Токен Hugging Face»).")

    engine = pick_engine(args.engine)
    if engine == "mlx":
        model = MLX_REPOS.get(args.model, MLX_REPOS["large-v3"])
        log(f"движок: MLX (GPU M1), модель {args.model}")
    else:
        from faster_whisper import WhisperModel  # heavy import, after arg validation
        log(f"движок: faster-whisper (CPU/{COMPUTE_TYPE}), модель {args.model}")
        model = WhisperModel(args.model, device=DEVICE, compute_type=COMPUTE_TYPE, cpu_threads=4)

    channels = probe_channels(args.input)
    all_segs: list = []

    if channels >= 2 and not args.no_split and args.no_diarize:
        # FAST path for 1-on-1: transcribe the mix once, split you/them by channel
        # energy. No pyannote — seconds instead of hours on long recordings.
        log("2 канала, без диаризации: распознаю микс + делю по каналам.")
        all_segs = transcribe_file(engine, model, args.input, args.language, label="[микс]")
        attribute_by_channel(all_segs, args.input)
    elif channels >= 2 and not args.no_split:
        log("2 канала: L=микрофон (ты), R=звонок (собеседники).")
        with tempfile.TemporaryDirectory() as td:
            left, right = Path(td) / "left.wav", Path(td) / "right.wav"
            extract_channel(args.input, "left", left)
            extract_channel(args.input, "right", right)

            log("распознаю твой канал…")
            me = transcribe_file(engine, model, left, args.language, label="[ты]")
            for s in me:
                s["speaker"] = "Вы"
            all_segs += me

            log("распознаю собеседников…")
            them = transcribe_file(engine, model, right, args.language, label="[они]")
            if hf_token and them:
                log("диаризую собеседников (pyannote)…")
                assign_speakers(them, diarize_turns(right, hf_token, args.speakers))
            relabel_remote(them)
            all_segs += them
    else:
        log("одноканальный режим: обрабатываю весь микс.")
        segs = transcribe_file(engine, model, args.input, args.language)
        if hf_token and segs:
            log("диаризую (pyannote)…")
            assign_speakers(segs, diarize_turns(args.input, hf_token, args.speakers))
        relabel_remote(segs)
        all_segs += segs

    if not all_segs:
        log("речь не распознана — пустой результат.")
        return 2

    out = args.out or (ROOT / "transcripts" / f"{args.input.stem}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_markdown(all_segs, args.input, out, args.language)
    log(f"готово → {out}")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
