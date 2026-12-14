"""Cross-engine recognition comparison on identical audio.

Each engine transcribes the same 50 generated booking requests, clean and in
pink noise at 10 dB, and the same slot parser scores the transcript. The output
records word error, whether the parser recovered the destination, weekday and
seat count, whether the phonetic lexicon recovered the city, and wall time.

This compares recognition only. It does not measure end-to-end dialogue, and it
reuses the synthetic fixtures, so no human speaker is represented.

Run:  uv run --no-sync python -m benchmarks.engines [--skip gemini]
Output: results/engines.json
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import time
import wave
from pathlib import Path

import numpy as np

from benchmarks.corpus import ROOT as CORPUS
from benchmarks.corpus import prompts
from benchmarks.recognition import errors
from benchmarks.stress import mixture
from cadence.booking import parse_details
from cadence.lexicon import match as lexicon_match
from cadence.speech import Listener, Speech

SR = 16000
FRAME = 512
OUT = Path("results/engines.json")
CONDITIONS = (("clean", None), ("pink10", 10.0))
REFERENCE_PROMPT = (
    "Transcribe the speech verbatim. Output only the words, with no "
    "punctuation, labels or explanation."
)


def audio(i: int, snr: float | None) -> np.ndarray:
    x = np.load(CORPUS / f"{i}.npy").astype(np.float32)
    if snr is not None:
        x = mixture(x, "pink", snr, seed=i * 7 + 1, lead_s=0)[0]
    return np.clip(x, -1, 1).astype(np.float32)


def wav_bytes(x: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(SR)
        fh.writeframes((x * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


class Zipformer:
    name = "zipformer"

    def __init__(self) -> None:
        self.speech = Speech()

    def transcribe(self, x: np.ndarray) -> str:
        listener = Listener(self.speech)
        pcm = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
        for start in range(0, len(pcm), FRAME * 2):
            frame = pcm[start : start + FRAME * 2]
            if len(frame) < FRAME * 2:
                frame = frame + b"\x00" * (FRAME * 2 - len(frame))
            listener.feed(frame)
        return listener.finish()


class Whisper:
    name = "faster-whisper-small"

    def __init__(self) -> None:
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            "small", device="cpu", compute_type="int8", cpu_threads=4
        )

    def transcribe(self, x: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            x.astype(np.float32), language="en", beam_size=5, vad_filter=False
        )
        return " ".join(segment.text for segment in segments).strip()


class Gemini:
    """Non-live audio transcription. The Live API is not on this key."""

    name = "gemini-3.1-flash-lite"
    attempts = 0

    def __init__(self) -> None:
        from google import genai

        key = os.getenv("GEMINI_API_KEY") or (
            Path.home().joinpath(".config/gemini-api-key").read_text().strip()
        )
        self.client = genai.Client(api_key=key)
        self.model = os.getenv("ENGINE_MODEL", "gemini-3.1-flash-lite")

    def transcribe(self, x: np.ndarray) -> str:
        from google.genai import types

        payload = [
            types.Part.from_bytes(data=wav_bytes(x), mime_type="audio/wav"),
            REFERENCE_PROMPT,
        ]
        for attempt in range(5):
            self.attempts = attempt + 1
            try:
                result = self.client.models.generate_content(
                    model=self.model,
                    contents=payload,
                    config=types.GenerateContentConfig(
                        temperature=0, max_output_tokens=64
                    ),
                )
            except Exception:  # noqa: BLE001 - transient quota and server errors
                if attempt == 4:
                    raise
                time.sleep(2**attempt + 2)
                continue
            text = (result.text or "").strip()
            time.sleep(1.0)
            return text
        return ""


def score(text: str, n: int, city: str, day: str) -> dict[str, object]:
    words = " ".join(text.lower().replace(".", " ").split())
    reference = f"book {n} seats to {city} on {day}".split()
    heard = words.split()
    spotted = lexicon_match(text)
    plain = parse_details(text)
    tuned = parse_details(text, lexicon=True)
    return {
        "text": text,
        "wer": round(errors(reference, heard) / len(reference), 4),
        "plain_city": plain.get("destination") == city,
        "tuned_city": tuned.get("destination") == city,
        "day": tuned.get("day") == day,
        "count": tuned.get("passengers") == n,
        "lexicon": spotted.destination if spotted else None,
    }


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for engine in {row["engine"] for row in rows}:
        for label, _snr in CONDITIONS:
            subset = [
                row
                for row in rows
                if row["engine"] == engine and row["noise"] == label
            ]
            if not subset:
                continue
            summary[f"{engine} {label}"] = {
                "n": len(subset),
                "wer": round(statistics.mean(row["wer"] for row in subset), 4),
                "critical_fields": sum(
                    row["tuned_city"] and row["day"] and row["count"]
                    for row in subset
                ),
                "city_plain": sum(row["plain_city"] for row in subset),
                "city_lexicon": sum(row["tuned_city"] for row in subset),
                "day": sum(row["day"] for row in subset),
                "count": sum(row["count"] for row in subset),
                "seconds_median": round(
                    statistics.median(row["seconds"] for row in subset), 3
                ),
                "failures": sum(1 for row in subset if row["failure"]),
            }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="", help="comma separated engine names")
    args = parser.parse_args()
    only = {name.strip() for name in args.only.split(",") if name.strip()}
    factories = (Zipformer, Whisper, Gemini)
    engines = [cls() for cls in factories if not only or cls.name in only]
    if not engines:
        raise SystemExit("no engine matched --only")
    rows = []
    if only and OUT.exists():
        kept = json.loads(OUT.read_text())["rows"]
        rows = [row for row in kept if row["engine"] not in only]
    for engine in engines:
        for i, n, city, day, _text in prompts():
            for label, snr in CONDITIONS:
                x = audio(i, snr)
                start = time.monotonic()
                try:
                    heard = engine.transcribe(x)
                    failure = None
                except Exception as exc:  # noqa: BLE001 - record provider failure
                    heard, failure = "", f"{type(exc).__name__}: {exc}"[:200]
                seconds = round(time.monotonic() - start, 3)
                row = {
                    "engine": engine.name,
                    "i": i,
                    "noise": label,
                    "seconds": seconds,
                    "failure": failure,
                    "attempts": getattr(engine, "attempts", 1),
                    "note": str(failure) if failure else None,
                    **score(heard, n, city, day),
                    "expected": {"n": n, "city": city, "day": day},
                }
                rows.append(row)
                print(
                    engine.name,
                    label,
                    i,
                    round(row["wer"], 2),
                    heard,
                    flush=True,
                )
    summary = summarize(rows)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
