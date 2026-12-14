"""Download and verify public CPU model files. Install only complete downloads."""

import hashlib
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

ROOT = Path("models")
RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
FILES = {
    "silero_vad_v5.onnx": (
        RELEASE + "asr-models/silero_vad_v5.onnx",
        "6b99cbfd39246b6706f98ec13c7c50c6b299181f2474fa05cbc8046acc274396",
    ),
    "sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2": (
        RELEASE + "asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        "639e25b578e9e997131402199419c13a941f8e4e198e2da1ce57dbf5cf401282",
    ),
    "kokoro-en-v0_19.tar.bz2": (
        RELEASE + "tts-models/kokoro-en-v0_19.tar.bz2",
        "912804855a04745fa77a30be545b3f9a5d15c4d66db00b88cbcd4921df605ac7",
    ),
    "smart-turn/smart-turn-v3.2-cpu.onnx": (
        "https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/"
        "f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx",
        "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f",
    ),
    "qwen.gguf": (
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    ),
}


def install():
    ROOT.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        target = ROOT / name.removesuffix(".tar.bz2")
        if target.exists():
            continue
        print("Installing", name, flush=True)
        with TemporaryDirectory(dir=ROOT) as work:
            tmp = Path(work) / Path(name).name
            urlretrieve(url, tmp)
            with tmp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                    raise ValueError(f"Unexpected digest for {name}")
            if name.endswith(".bz2"):
                with tarfile.open(tmp) as archive:
                    archive.extractall(work, filter="data")
                tmp = Path(work) / target.name
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp.rename(target)


if __name__ == "__main__":
    install()
