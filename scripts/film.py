"""Arrange the real returned audio buffers using the recorded receipt and interruption times."""

import json
import subprocess
import wave
from pathlib import Path

import numpy as np

root = Path("evidence/travel")
assets = Path("lab-film/assets")
assets.mkdir(parents=True, exist_ok=True)
events = json.loads(Path("results/browser-reservation.json").read_text())
pcm = np.zeros(24000 * 19, dtype="<i2")
offset = 1050
end = 0
for e in events:
    if e["type"] == "interrupt":
        end = (offset + e["at"]) * 24
        pcm[end:] = 0
    if e["type"] != "audio":
        continue
    with wave.open(str(root / f"reply-{e['turn']}-{e['seq']}.wav"), "rb") as f:
        data = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    start = max(end, (offset + e["at"] + 15) * 24)
    end = start + len(data)
    pcm[start:end] = data
with wave.open(str(root / "mix.wav"), "wb") as f:
    f.setparams((1, 2, 24000, 0, "NONE", ""))
    f.writeframes(pcm.tobytes())
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(root / "session.webm"),
        "-vf",
        "setpts=PTS/1.2,fps=30",
        "-c:v",
        "libx264",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        str(assets / "session.mp4"),
    ],
    check=True,
)
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(root / "mix.wav"),
        "-af",
        "atempo=1.2",
        str(assets / "mix.wav"),
    ],
    check=True,
)
