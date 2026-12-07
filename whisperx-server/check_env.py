from __future__ import annotations

import inspect
import os
import pathlib
import shutil
import subprocess
import sys

venv_scripts = pathlib.Path(sys.executable).resolve().parent
site_packages = venv_scripts.parent / "Lib" / "site-packages"

# Add CUDA DLL directories to PATH before importing ctranslate2/torch
for rel in ("torch/lib", "nvidia/cudnn/bin", "nvidia/cublas/bin", "nvidia/cuda_runtime/bin", "ctranslate2"):
    d = site_packages / rel
    if d.is_dir():
        os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass

os.environ["PATH"] = str(venv_scripts) + os.pathsep + os.environ.get("PATH", "")

import imageio_ffmpeg

ffmpeg_dst = venv_scripts / "ffmpeg.exe"
if not ffmpeg_dst.exists():
    ffmpeg_src = imageio_ffmpeg.get_ffmpeg_exe()
    shutil.copy2(ffmpeg_src, ffmpeg_dst)
    print(f"Copied ffmpeg.exe -> {ffmpeg_dst}")

ff_out = subprocess.run([str(ffmpeg_dst), "-version"], capture_output=True, text=True, check=True)
print("FFMPEG:", ff_out.stdout.splitlines()[0])

import ctranslate2
import torch
import whisperx

print("PYTHON:", sys.version.split()[0])
print("TORCH:", torch.__version__, "CUDA_AVAILABLE:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("CTRANSLATE2:", ctranslate2.__version__, "CUDA_DEVICES:", ctranslate2.get_cuda_device_count())

try:
    from whisperx.diarize import DiarizationPipeline
    print("DIARIZE_IMPORT: whisperx.diarize.DiarizationPipeline", inspect.signature(DiarizationPipeline.__init__))
except Exception as exc:
    print("DIARIZE_IMPORT_ERR:", exc)
