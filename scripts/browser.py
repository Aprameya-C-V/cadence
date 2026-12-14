"""Exercise the browser with a generated microphone fixture and save real audio and video."""

import base64
import json
import subprocess
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

from cadence.speech import Speech

root = Path("evidence").resolve()
root.mkdir(exist_ok=True)
speech = Speech()


def wav(name, pcm, rate):
    with wave.open(str(root / name), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(pcm)


pcm, rate = speech.synth("What is the capital of Japan?", 1)
wav("input.wav", bytes(rate) + pcm + bytes(rate * 24), rate)
subprocess.run(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(root / "input.wav"),
        "-ar",
        "48000",
        str(root / "mic.wav"),
    ],
    check=True,
)
with sync_playwright() as p:
    browser = p.chromium.launch(
        args=[
            "--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream",
            "--use-file-for-fake-audio-capture=" + str(root / "mic.wav") + "%noloop",
        ]
    )
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 900},
        record_video_dir=root,
        record_video_size={"width": 1440, "height": 900},
    )
    page = ctx.new_page()
    page.set_default_timeout(16000)
    page.on("pageerror", lambda e: print("error", e, flush=True))

    def capture(data):
        event = json.loads(data)
        audio = event.pop("data", None)
        print(event, flush=True)
        if audio:
            wav(
                f"answer-{event['turn']}-{event['seq']}.wav",
                base64.b64decode(audio),
                event["rate"],
            )

    page.on("websocket", lambda socket: socket.on("framereceived", capture))
    page.goto("http://127.0.0.1:7860")
    page.wait_for_selector("text=Runtime online")
    page.wait_for_timeout(800)
    page.screenshot(path=root / "idle.png")
    page.get_by_text("Start session").click()
    page.wait_for_selector("text=Speaking")
    page.wait_for_timeout(600)
    page.screenshot(path=root / "speaking.png")
    page.locator(".trace").get_by_text("played", exact=False).first.wait_for()
    assert "tokyo" in page.locator(".log").inner_text().lower()
    page.wait_for_timeout(800)
    page.get_by_text("End session").click()
    page.wait_for_timeout(500)
    video = page.video
    page.close()
    ctx.close()
    video.save_as(root / "run.webm")
    ctx = browser.new_context(viewport={"width": 390, "height": 844})
    page = ctx.new_page()
    page.goto("http://127.0.0.1:7860")
    page.get_by_text("Text", exact=True).click()
    page.get_by_text("Start session").click()
    page.get_by_placeholder("Type a message").fill("What time is it?")
    page.get_by_label("Send").click()
    page.wait_for_selector("text=Speaking")
    page.get_by_text("Interrupt", exact=True).click()
    page.wait_for_selector("text=No full phrase confirmed")
    page.screenshot(path=root / "mobile.png", full_page=True)
    assert page.evaluate("document.body.scrollWidth") <= 390
    browser.close()
