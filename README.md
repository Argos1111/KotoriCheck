<div align="center">
  <img src="docs/logo.svg" alt="KotoriCheck Logo" width="88" height="88" />
  <h1>KotoriCheck</h1>
  <p><strong>国産AI×マルチエンジン 音声文字起こし・照合ツール</strong></p>
  <p>
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-38bdf8.svg?style=flat-square" alt="License: MIT" height="20" /></a>
    <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab.svg?style=flat-square&logo=python&logoColor=white" alt="Python 3.11+" height="20" /></a>
    <a href="https://react.dev/"><img src="https://img.shields.io/badge/React-18%20%2B%20TypeScript-61dafb.svg?style=flat-square&logo=react&logoColor=0f172a" alt="React + TypeScript" height="20" /></a>
    <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" height="20" /></a>
  </p>
</div>

KotoriCheck は、`Haas-ja`・`Sarashina3.2`・`PLaMo 3.1 Prime`・`LLM-jp 4.1` などの国産AIと、ローカル実行の `WhisperX`（`faster-whisper` + `pyannote` 話者分離）を組み合わせ、複数の音声認識エンジンの出力を突き合わせて「食い違い・誤変換・聞き落とし」を可視化し、人間が音声を聴きながら正確に照合・確定するためのワークベンチです。

## 主な機能

- **機密区分に応じた自動ルーティング (`backend/app/policy.py`)**
  - 4プロファイル（`public_open` / `broadcast_copyrighted` / `confidential_domestic` / `local_only`）に基づき、3エンジン構成から完全ローカル2エンジン構成・ローカル `LLM-jp` 限定まで自動制御。無料APIプランの学習利用・個人情報リスクを自動ブロック。
- **① 独立マルチエンジン文字起こし (`backend/app/services/pass1_runner.py`)**
  - キーワード・プロンプト注入なしの完全独立認識。
  - ローカル `WhisperX`（話者分離＋単語タイムスタンプ）を文境界アンカーとし、ローカル `Haas-ja`（5分自動チャンク分割・直列保護）および `Sarashina3.2 ASR`（59秒以下自動分割）を並列実行（WhisperX 非稼働時は Haas アンカーへ自動フォールバック）。
- **チャンク時刻拘束 3-Way アライナー (`backend/app/services/aligner.py`)**
  - 脱落疑い（`anchor_omission_suspect`）と単独幻聴疑い（`phantom_suspect`）を分離し、語間ギャップ秒数とWAVのRMS音声エネルギー（dBFS）を物理計測。
- **SudachiPy 読みカナ・ホワイトリスト厳格リスク判定 (`backend/app/services/risk_analyzer.py`)**
  - 活用形・可能形・文末述部・極性・否定接頭辞・応答語・数値・同音異義語（漢字／カタカナ・ひらがな別語を含む）の差分を捕捉し、`要確認 (RED)` / `表現差 (YELLOW)` / `一致 (GREEN)` に自動分類（最小対ベンチマークで `False-Green Rate = 0.0%`）。
- **② AI照合・補完 — もっともらしさ最優先スロット統合 (`backend/app/services/llm_merger.py`)**
  - 全体文脈（対象区間マスク済み）＋バッチ処理＋モデル名ブラインド仮名化（`asr_a` / `asr_b` / `asr_c`）により、`Sarashina3.2 mini thinking` / `PLaMo 3.1 Prime` / ローカル `LLM-jp 4.1` が多数決に引きずられず文脈・専門知識・表記のもっともらしさで各差分スロットを統合（未出現語の勝手な混入ゼロ）。
  - 全ASRが誤変換している箇所は、複数候補・おとり語・警告付きの別レーン（`AI候補`）として提示し、聴取必須（`要確認`）へ自動昇格。
- **局所再切り出し & 3条件おとり検証 (`backend/app/services/pass2_runner.py`)**
  - 気になる区間だけを前後マージン付きで再切り出し（＋任意のノイズ除去）し、ヒントなし／推定語ヒント／同音おとり語の3条件で再認識して誘導バイアスを検証。
- **音声照合・字幕同期 Web UI (`frontend/`)**
  - React + Vite + TypeScript + `wavesurfer.js`。連続再生に連動して左カラムの発言ボックスが簡易字幕のようにハイライト＆自動スクロール追従。
  - サーバー側再生カバレッジ（95%聴取）記録、初回聴取完了までAI候補を伏せるブラインド確認、話者名一括変更・複数話者分割、Markdown エクスポートに対応。

## セットアップ & 起動

前提: Python 3.11+、Node.js 18+、`ffmpeg` / `ffprobe`（PATH が通っていること）

```powershell
# 1. バックエンド依存関係インストール（uv 推奨）
uv sync

# 2. 環境変数設定（.env にローカル WhisperX / Haas / LLM-jp のURLや各APIキーを設定）
copy .env.example .env

# 3. バックエンド自動テスト＆最小対ベンチマーク実行
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe backend/eval/minimal_pairs.py

# 4. バックエンド FastAPI サーバー起動（ポート 8000）
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload --port 8000

# 5. フロントエンド起動（別ターミナル / ポート 5173 -> /api を 8000 へプロキシ）
cd frontend
npm install
npm run dev
```

ローカルで `WhisperX` サーバーを立てる手順は [whisperx-server/README.md](whisperx-server/README.md) を参照してください。

## CLI ユーティリティ

```powershell
# 全プロバイダ疎通確認
.\.venv\Scripts\python.exe backend/cli.py health

# Pass 1 独立マルチASR実行
.\.venv\Scripts\python.exe backend/cli.py pass1 --audio sample.mp3 --profile public_open --out report.json

# Stage 2 AI照合・補完
.\.venv\Scripts\python.exe backend/cli.py merge --project-id proj_xxxx --out merged.json

# Pass 2 局所再切り出し検証
.\.venv\Scripts\python.exe backend/cli.py recheck --segment-id seg_xxxx --targets "中古の軽,軽" --distractor "計"
```

## ライセンス

本リポジトリのソースコードは **MIT License** の下で公開しています。詳細は [LICENSE](LICENSE) を参照してください。

### 外部ソフトウェア・AIモデル・API について
本リポジトリには外部バイナリおよび AI モデルの重みファイルは同梱していません。実際に運用する際は、利用者が各自で用意・接続する以下の外部コンポーネントについて、それぞれのライセンスおよび利用規約に従ってください。

- **FFmpeg / FFprobe**: 外部コマンドとして呼び出します（配布ビルドに応じた LGPL / GPL が適用されます）。
- **Whisper / pyannote（ローカル `whisperx-server` 利用時）**: OpenAI Whisper `large-v3-turbo` は MIT、話者分離モデル `pyannote/speaker-diarization-community-1` は **CC-BY-4.0**（Hugging Face での利用条件同意およびクレジット表記が必要）です。
- **ローカル国産モデル**: `Haas-ja-v1.0`（Apache-2.0）、`LLM-jp`（Apache-2.0）など。
- **外部クラウド API**: `Sarashina3.2`（SB Intuitions）、`PLaMo`（Preferred Networks）等は各提供者の利用規約に従ってください（特に無料枠・ベータ枠におけるデータの学習利用・個人情報入力制限にご注意ください）。
