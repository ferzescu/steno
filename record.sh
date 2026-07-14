#!/usr/bin/env bash
# Record a meeting into a 2-channel WAV: L = your mic, R = call audio (BlackHole).
# Stop with Ctrl+C. Device names can be overridden via env vars:
#   MIC_NAME="MacBook Pro Microphone"  SYS_NAME="BlackHole 2ch"  ./record.sh
#
# Uses sox (Core Audio), NOT ffmpeg avfoundation: on this Mac ffmpeg's avfoundation
# capture drops ~13% of samples (choppy, sped-up audio). sox captures cleanly. Since
# sox records one device at a time, we run two captures in parallel and merge to
# stereo after you stop.
set -euo pipefail
cd "$(dirname "$0")"

MIC_NAME="${MIC_NAME:-MacBook Pro Microphone}"
SYS_NAME="${SYS_NAME:-BlackHole 2ch}"
OUTPUT_DEVICE="${OUTPUT_DEVICE:-Meeting Capture}"

command -v sox >/dev/null 2>&1 || {
  echo "!! sox не установлен. Поставь: brew install sox" >&2; exit 1; }

# Sanity-check device names exist (they appear in ffmpeg's device listing).
DEVS="$(ffmpeg -hide_banner -f avfoundation -list_devices true -i "" 2>&1 || true)"
for d in "$MIC_NAME" "$SYS_NAME"; do
  if ! echo "$DEVS" | grep -q "$d"; then
    echo "!! Аудио-устройство не найдено: '$d'" >&2
    echo "$DEVS" | grep -A20 "audio devices" >&2
    echo "   Установлен ли BlackHole? Задай MIC_NAME=/SYS_NAME= вручную." >&2
    exit 1
  fi
done

# --- Route system audio into BlackHole for the recording only; restore on exit. ---
PREV_OUT=""
_restored=0
restore_output() {
  [[ "$_restored" == 1 ]] && return; _restored=1
  if [[ -n "$PREV_OUT" ]]; then
    SwitchAudioSource -s "$PREV_OUT" >/dev/null 2>&1 && echo "🔈 Выход возвращён на: $PREV_OUT"
  fi
}
if command -v SwitchAudioSource >/dev/null 2>&1; then
  PREV_OUT="$(SwitchAudioSource -c 2>/dev/null)"
  if SwitchAudioSource -s "$OUTPUT_DEVICE" >/dev/null 2>&1; then
    echo "🔊 Выход переключён на [$OUTPUT_DEVICE] (вернётся на [$PREV_OUT] после стопа)"
  else
    echo "⚠️  Не нашёл выходной девайс [$OUTPUT_DEVICE]. Правый канал может быть пустым." >&2
    PREV_OUT=""
  fi
else
  echo "⚠️  SwitchAudioSource не установлен — переключи выход на $OUTPUT_DEVICE вручную." >&2
fi

TS="$(date +%Y%m%d-%H%M%S)"
OUT="recordings/meeting-${TS}.wav"
TMP="$(mktemp -d)"
MICW="$TMP/mic.wav"
SYSW="$TMP/sys.wav"

echo "🎙  Пишу созвон (sox) → $OUT"
echo "    L (микрофон): $MIC_NAME"
echo "    R (звонок):   $SYS_NAME"
echo "    Останови на Ctrl+C."

# Two independent, drop-free Core Audio captures (mono 16 kHz each).
sox -q -t coreaudio "$MIC_NAME" -b 16 -r 16000 -c 1 "$MICW" & MIC_PID=$!
sox -q -t coreaudio "$SYS_NAME" -b 16 -r 16000 -c 1 "$SYSW" & SYS_PID=$!

# On Ctrl+C, forward the signal to sox so they finalize their WAV files. The merge
# below runs AFTER the waits regardless — more robust than doing it inside the trap.
trap 'kill -INT "$MIC_PID" "$SYS_PID" 2>/dev/null || true' INT TERM

wait "$MIC_PID" 2>/dev/null || true
wait "$SYS_PID" 2>/dev/null || true
# wait can return early on a signal; make sure both captures have really exited.
while kill -0 "$MIC_PID" 2>/dev/null || kill -0 "$SYS_PID" 2>/dev/null; do sleep 0.2; done

echo "⏳ Свожу каналы…"
# Merge to stereo (L=mic, R=sys). Per-channel speech normalization lifts quiet audio.
ffmpeg -y -hide_banner -loglevel error -i "$MICW" -i "$SYSW" \
  -filter_complex "[0:a]speechnorm[l];[1:a]speechnorm[r];[l][r]join=inputs=2:channel_layout=stereo[a]" \
  -map "[a]" -c:a pcm_s16le "$OUT" 2>/dev/null || \
  ffmpeg -y -hide_banner -loglevel error -i "$MICW" -i "$SYSW" \
    -filter_complex "[0:a][1:a]join=inputs=2:channel_layout=stereo[a]" \
    -map "[a]" -c:a pcm_s16le "$OUT"
rm -rf "$TMP"
restore_output
echo "✅ Готово → $OUT"
