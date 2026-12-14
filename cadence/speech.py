import os
import threading
from pathlib import Path

import numpy as np
import sherpa_onnx as so

ROOT = Path("models")
ASR = ROOT / "sherpa-onnx-streaming-zipformer-en-2023-06-26"
VOICE = ROOT / "kokoro-en-v0_19"
# Four matches the performance cores of the measured machine.
THREADS = min(4, os.cpu_count() or 2)


class Speech:
    def __init__(self):
        def file(name):
            return str(
                min(ASR.glob(name + "*.onnx"), key=lambda x: "int8" not in x.name)
            )

        self.asr = so.OnlineRecognizer.from_transducer(
            tokens=str(ASR / "tokens.txt"),
            encoder=file("encoder"),
            decoder=file("decoder"),
            joiner=file("joiner"),
            num_threads=1,
        )
        model = so.OfflineTtsKokoroModelConfig(
            model=str(VOICE / "model.onnx"),
            voices=str(VOICE / "voices.bin"),
            tokens=str(VOICE / "tokens.txt"),
            data_dir=str(VOICE / "espeak-ng-data"),
        )
        self.tts = so.OfflineTts(
            so.OfflineTtsConfig(
                model=so.OfflineTtsModelConfig(kokoro=model, num_threads=THREADS)
            )
        )
        self.lock = threading.Lock()
        self.decode_lock = threading.Lock()

    def synth(self, text, sid=0):
        with self.lock:
            out = self.tts.generate(text, sid=sid, speed=1.06)
            return (np.clip(out.samples, -1, 1) * 32767).astype(
                "<i2"
            ).tobytes(), out.sample_rate


class Listener:
    def __init__(self, speech):
        self.speech = speech
        config = so.VadModelConfig()
        config.silero_vad.model = str(ROOT / "silero_vad_v5.onnx")
        config.silero_vad.min_speech_duration = 0.096
        config.silero_vad.min_silence_duration = 0.1
        config.sample_rate = 16000
        self.vad = so.VoiceActivityDetector(config, buffer_size_in_seconds=35)
        self.reset()

    def reset(self):
        self.stream = self.speech.asr.create_stream()
        self.frames = self.silence = self.voiced = 0

    def decode(self, audio):
        with self.speech.decode_lock:
            r = self.speech.asr
            self.stream.accept_waveform(16000, audio)
            while r.is_ready(self.stream):
                r.decode_stream(self.stream)
            return r.get_result(self.stream).strip().lower()

    def feed(self, pcm):
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        self.vad.accept_waveform(samples)
        while not self.vad.empty():
            self.vad.pop()
        active = self.vad.is_speech_detected()
        self.frames += 1
        if active:
            self.voiced += 32
            self.silence = 0
        else:
            self.silence += 32
        return active, self.decode(samples)

    def finish(self):
        text = self.decode(np.zeros(8000, dtype=np.float32))
        self.reset()
        return text

    def finish_scored(self):
        """Finish the utterance and return (text, mean token log probability)."""
        tail = np.zeros(8000, dtype=np.float32)
        with self.speech.decode_lock:
            recognizer = self.speech.asr
            self.stream.accept_waveform(16000, tail)
            while recognizer.is_ready(self.stream):
                recognizer.decode_stream(self.stream)
            result = recognizer.get_result_all(self.stream)
        text = result.text.strip().lower()
        probs = list(result.ys_probs)
        confidence = float(np.mean(probs)) if probs else -10.0
        self.reset()
        return text, confidence
