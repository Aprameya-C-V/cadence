"""Second-opinion check: does Whisper agree with the streaming recogniser?

The lexicon arm accepts a destination when the transcript sounds like one of
the booking cities. A second recogniser can contradict it. This script
transcribes a subset of the StressBench mixtures with faster-whisper and
compares the destination each engine reports after the same slot parser.

It measures the gate, not the dialogue: for every disagreement it records which
engine was right, so the cost of requiring agreement can be read off directly.

Workers use spawn and one thread each. A default pool with four threads per
worker stalled twice on this machine at zero CPU; see results/VERIFY.md.

Run:  uv run --no-sync --with faster-whisper python -m benchmarks.verify
Output: results/verify.json
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")

from benchmarks.corpus import ROOT as CORPUS  # noqa: E402
from benchmarks.corpus import prompts  # noqa: E402
from benchmarks.stress import mixture  # noqa: E402
from cadence.booking import parse_details  # noqa: E402

OUT = Path("results/verify.json")
SNRS = (None, 20, 10, 0)
WORKERS = 3


def setup() -> None:
    global model
    from faster_whisper import WhisperModel

    model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1)


def transcribe(job: tuple[int, float | None, int]) -> dict:
    i, snr, repeat = job
    x = np.load(CORPUS / f"{i}.npy").astype(np.float32)
    kind = ["pink", "white", "hum"][repeat]
    if snr is not None:
        x = mixture(x, kind, snr, seed=i * 100 + repeat, lead_s=0)[0]
    segments, _info = model.transcribe(
        np.clip(x, -1, 1).astype(np.float32),
        language="en",
        beam_size=5,
        vad_filter=False,
    )
    text = " ".join(segment.text for segment in segments).strip()
    return {
        "i": i,
        "snr": snr,
        "repeat": repeat,
        "text": text,
        "destination": parse_details(text, lexicon=True).get("destination"),
    }


def main() -> None:
    jobs = [
        (i, snr, repeat)
        for i in range(50)
        for snr in SNRS
        for repeat in ([0] if snr is None else range(3))
    ]
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(WORKERS, mp_context=context, initializer=setup) as pool:
        whisper = []
        for index, row in enumerate(pool.map(transcribe, jobs, chunksize=2)):
            whisper.append(row)
            if index % 25 == 0:
                print("transcribed", index, flush=True)
    print("transcribed", len(whisper), flush=True)

    streaming = [
        json.loads(line)
        for line in Path("results/matrix.jsonl").read_text().splitlines()
    ]
    keys = {(row["i"], row["snr"], row["repeat"]): row for row in streaming}
    expected = {i: city for i, _n, city, _day, _text in prompts()}
    pairs = [(keys[(row["i"], row["snr"], row["repeat"])], row) for row in whisper]

    agree = disagree = streaming_only = whisper_only = neither = 0
    disagreements = []
    for fast, slow in pairs:
        stream_city = fast["lexicon"]
        whisper_city = slow["destination"]
        truth = expected[fast["i"]]
        if stream_city and whisper_city:
            if stream_city == whisper_city:
                agree += 1
            else:
                disagree += 1
                disagreements.append(
                    {
                        "i": fast["i"],
                        "noise": fast["noise"],
                        "expected": truth,
                        "streaming": stream_city,
                        "whisper": whisper_city,
                        "streaming_text": fast["text"],
                        "whisper_text": slow["text"],
                    }
                )
        elif stream_city:
            streaming_only += 1
        elif whisper_city:
            whisper_only += 1
        else:
            neither += 1

    def right(city, truth):
        return city == truth

    streaming_right = sum(right(c["streaming"], c["expected"]) for c in disagreements)
    whisper_right = sum(right(c["whisper"], c["expected"]) for c in disagreements)
    both_wrong = len(disagreements) - streaming_right - whisper_right
    summary = {
        "rows": len(whisper),
        "agree": agree,
        "disagree": disagree,
        "streaming_only": streaming_only,
        "whisper_only": whisper_only,
        "neither": neither,
        "disagreement_streaming_right": streaming_right,
        "disagreement_whisper_right": whisper_right,
        "disagreement_both_wrong": both_wrong,
        "wrong_streaming_matches": sum(
            1 for row in streaming if row["lexicon"] and row["lexicon"] != expected[row["i"]]
        ),
        "wrong_whisper_matches": sum(
            1 for row in whisper if row["destination"] and row["destination"] != expected[row["i"]]
        ),
        "correct_streaming_matches": sum(
            1 for row in streaming if row["lexicon"] == expected[row["i"]]
        ),
        "correct_whisper_matches": sum(
            1 for row in whisper if row["destination"] == expected[row["i"]]
        ),
    }
    OUT.write_text(
        json.dumps({"summary": summary, "disagreements": disagreements, "whisper": whisper}, indent=1)
    )
    print(json.dumps(summary, indent=2))
    for case in disagreements[:12]:
        print(
            case["noise"],
            "expected",
            case["expected"],
            "| streaming",
            case["streaming"],
            "| whisper",
            case["whisper"],
        )


if __name__ == "__main__":
    main()
