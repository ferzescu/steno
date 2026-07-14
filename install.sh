#!/usr/bin/env bash
# One-time setup: create a Python 3.12 venv and install WhisperX.
set -euo pipefail
cd "$(dirname "$0")"

PY="$(command -v python3.12 || true)"
if [[ -z "$PY" ]]; then
  echo "python3.12 не найден. Ставлю через brew…"
  brew install python@3.12
  PY="$(brew --prefix python@3.12)/bin/python3.12"
fi

# CLI to flip the audio output device automatically during recording.
if ! command -v SwitchAudioSource >/dev/null 2>&1; then
  echo "Ставлю switchaudio-osx (авто-переключение выхода на запись)…"
  brew install switchaudio-osx
fi

# sox does the actual capture (ffmpeg's avfoundation drops ~13% of samples on macOS).
if ! command -v sox >/dev/null 2>&1; then
  echo "Ставлю sox (чистый захват звука через Core Audio)…"
  brew install sox
fi

echo "Использую $PY ($($PY --version))"
"$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip wheel
python -m pip install -r requirements.txt

echo
echo "✅ Готово. Дальше:"
echo "   1) один раз настрой звук: см. setup-audio.md"
echo "   2) задай токен:  export HF_TOKEN=hf_xxx   (см. README, нужен для спикеров)"
echo "   3) запись:       ./record.sh"
echo "   4) стенограмма:  ./transcribe.py recordings/<файл>.wav"
echo
echo "Первый transcribe скачает модели (~3 ГБ) в кэш — это разово."
