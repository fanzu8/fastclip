#!/bin/bash
set -e

echo "==> Installing system dependencies (Homebrew)..."
which brew >/dev/null 2>&1 || /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
brew install ffmpeg yt-dlp

echo "==> Installing Python dependencies..."
pip3 install -r requirements.txt

echo "==> Done!"
echo ""
echo "Usage examples:"
echo "  python3 fastclip_mask.py video.mp4 -s 2:20 -e 3:43 --blur top-right --res 720p"
echo "  python3 fastclip_mask.py --url https://youtube.com/watch?v=xxx -s 2:20 -e 3:43 --blur top-right"
