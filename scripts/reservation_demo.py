"""Record actual browser playback and transaction events on the local sandbox."""

import base64
import json
import wave
from pathlib import Path

from playwright.sync_api import sync_playwright

root = Path("evidence/travel").resolve()
root.mkdir(exist_ok=True, parents=True)
events = []
with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(
        viewport={"width": 1440, "height": 960},
        record_video_dir=root,
        record_video_size={"width": 1440, "height": 960},
    )
    page = ctx.new_page()
    page.set_default_timeout(45000)

    def event(raw):
        item = json.loads(raw)
        if audio := item.pop("data", None):
            name = f"reply-{item['turn']}-{item['seq']}.wav"
            with wave.open(str(root / name), "wb") as f:
                f.setparams((1, 2, item["rate"], 0, "NONE", ""))
                f.writeframes(base64.b64decode(audio))
        if item["type"] != "signal":
            events.append(item)
            print(item, flush=True)

    page.on("websocket", lambda ws: ws.on("framereceived", event))
    page.goto("http://127.0.0.1:7860")
    page.get_by_text("Runtime online").wait_for()
    page.locator("select").first.select_option("booking")
    page.get_by_text("Text", exact=True).click()
    page.locator("input[type=checkbox]").check()
    page.get_by_text("Start session").click()
    box = page.get_by_placeholder("Type a message")

    def submit(text):
        box.fill(text)
        page.wait_for_timeout(450)
        box.press("Enter")
        page.get_by_text("Speaking", exact=True).wait_for()

    submit("Book fifteen seats to Delhi on Tuesday")
    page.wait_for_timeout(620)
    page.get_by_text("Interrupt", exact=True).click()
    page.get_by_text("Interrupted", exact=True).wait_for()
    submit("Actually Mumbai on Friday")
    page.locator(".ledger").get_by_text("Acknowledged", exact=True).wait_for()
    page.screenshot(path=root / "receipt.png")
    submit("Confirm")
    page.get_by_text("Ready", exact=True).wait_for()
    page.wait_for_timeout(400)
    page.screenshot(path=root / "committed.png")
    page.get_by_text("End session").click()
    video = page.video
    page.close()
    ctx.close()
    video.save_as(root / "session.webm")
    browser.close()
    Path("results/browser-reservation.json").write_text(json.dumps(events, indent=2))
    state = [e["state"] for e in events if e.get("state")][-1]
    assert state["count"] == 1 and state["recovered"]
    assert state["destination"].lower() == "mumbai" and state["day"].lower() == "friday"
