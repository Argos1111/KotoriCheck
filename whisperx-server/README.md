# WhisperX OpenAI-Compatible API Server (Windows / Linux CUDA)

`faster-whisper (large-v3-turbo)` + `pyannote` 話者分離（`pyannote/speaker-diarization-community-1`）を、
OpenAI 互換の `POST /v1/audio/transcriptions` (`verbose_json` + `speaker`) として提供する軽量サーバーです。

## セットアップ（Windows + NVIDIA CUDA）

```powershell
# 1. Python 3.11 仮想環境作成 & PyTorch CUDA インストール
uv venv --python 3.11
.\.venv\Scripts\activate
uv pip install torch==2.8.0 torchaudio==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install fastapi uvicorn[standard] python-multipart python-dotenv whisperx

# 2. .env 設定（HF_TOKEN を設定）
copy .env.example .env

# 3. 起動（ポート 8005）
python server.py
```

### pyannote 話者分離の事前準備
Hugging Face アカウントで以下のモデルページの規約（CC-BY-4.0 等）に同意したうえで、Read トークンを `.env` の `HF_TOKEN` へ設定してください：
- https://huggingface.co/pyannote/speaker-diarization-community-1
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/segmentation-3.0
