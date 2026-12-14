import asyncio
import os
import threading
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from google import genai
from google.genai import types

SYSTEM = "You are Cadence, a voice assistant. Give one clear, short spoken answer under 35 words. No Markdown."
MODEL = Path("models/qwen.gguf")
KEY = os.getenv("GEMINI_API_KEY")


class Local:
    def __init__(self):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=str(MODEL),
            n_ctx=2048,
            n_threads=min(4, os.cpu_count() or 2),
            verbose=False,
            chat_format="chatml",
            n_gpu_layers=0,
        )
        self.lock = threading.Lock()

    def infer(self, messages):
        with self.lock:
            response = self.llm.create_chat_completion(
                messages=messages, temperature=0.2, max_tokens=72
            )
            return response["choices"][0]["message"]["content"].strip()

    async def answer(self, messages):
        return await asyncio.to_thread(self.infer, messages)


class Flash:
    async def answer(self, messages):
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages[1:]
        ]
        async with genai.Client(api_key=KEY).aio as client:
            result = await client.models.generate_content(
                model=os.getenv("FLASH_MODEL", "gemini-3.8-flash"),
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=messages[0]["content"], max_output_tokens=512
                ),
            )
            return result.text or ""


async def clock():
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime(
        "In India, it is %I:%M %p on %A, %B %d."
    )


async def native(ws, emit):
    config = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        system_instruction=SYSTEM,
        input_audio_transcription={},
        output_audio_transcription={},
    )
    async with genai.Client(
        api_key=KEY, http_options=types.HttpOptions(api_version="v1alpha")
    ).aio as api:
        async with api.live.connect(
            model=os.getenv("LIVE_MODEL", "gemini-4-live"),
            config=config,
        ) as live:

            async def upstream():
                while True:
                    event = await ws.receive()
                    if event["type"] == "websocket.disconnect":
                        return
                    if data := event.get("bytes"):
                        if len(data) != 1024:
                            return
                        await live.send_realtime_input(
                            audio=types.Blob(
                                data=data, mime_type="audio/pcm;rate=16000"
                            )
                        )

            async def downstream():
                import base64

                turn = 1
                while True:
                    async for message in live.receive():
                        c = message.server_content
                        if not c:
                            continue
                        if c.interrupted:
                            await emit("interrupt", turn=turn)
                            turn += 1
                            continue
                        for side, transcript in [
                            ("user", c.input_transcription),
                            ("agent", c.output_transcription),
                        ]:
                            if transcript and transcript.text:
                                await emit(side, text=transcript.text, turn=turn)
                        if c.model_turn:
                            for part in c.model_turn.parts or []:
                                if part.inline_data and part.inline_data.data:
                                    await emit(
                                        "audio",
                                        turn=turn,
                                        rate=24000,
                                        data=base64.b64encode(
                                            part.inline_data.data
                                        ).decode(),
                                    )
                        if c.turn_complete:
                            await emit("complete", turn=turn)
                            turn += 1

            await emit("ready", context="provider-managed")
            jobs = [asyncio.create_task(f()) for f in (upstream, downstream)]
            try:
                done, _ = await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
                for job in done:
                    job.result()
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)


class Groq:
    """Optional text inference for modular sessions. No browser credentials."""

    async def answer(self, messages):
        import httpx

        async with httpx.AsyncClient(timeout=20) as client:
            response = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                json={
                    "model": os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
                    "messages": messages,
                    "max_completion_tokens": 768,
                },
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"] or ""
