import asyncio
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import observe
from .providers import KEY, Flash, Local, native
from .runtime import Session
from .speech import Speech


@asynccontextmanager
async def lifespan(app):
    app.state.speech = await asyncio.to_thread(Speech)
    app.state.brains = {"local": await asyncio.to_thread(Local), "booking": None}
    if os.getenv("GROQ_API_KEY"):
        from .providers import Groq

        app.state.brains["groq"] = Groq()
    if KEY:
        app.state.brains["flash"] = Flash()
    yield


app = FastAPI(lifespan=lifespan)
origins = os.getenv(
    "CADENCE_ORIGINS",
    "http://localhost:7861,http://127.0.0.1:7861,http://localhost:7860,http://127.0.0.1:7860,http://localhost:5173,http://127.0.0.1:5173",
).split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins)
app.include_router(observe.router)
slots = asyncio.Semaphore(int(os.getenv("MAX_SESSIONS", "2")))


@app.get("/health")
async def health():
    return {
        "modes": list(app.state.brains) + (["native"] if KEY else []),
        "available": not slots.locked(),
    }


@app.websocket("/session")
async def session(
    ws: WebSocket,
    mode: str = "local",
    strategy: str = "adaptive",
    speculate: bool = False,
    voice: int = 0,
    tune: bool = False,
    dsp: str = "raw",
    fault: bool = False,
    lexicon: bool = True,
    echo: bool = True,
):
    if (
        (ws.headers.get("origin") and ws.headers["origin"] not in origins)
        or voice not in (0, 1)
        or strategy not in ("adaptive", "fixed", "vad", "prosody", "learned", "fused")
        or dsp not in ("raw", "spectral", "wiener", "cascade")
        or (mode == "booking" and tune)
        or (mode not in app.state.brains and not (mode == "native" and KEY))
    ):
        await ws.close(code=1008)
        return
    if slots.locked():
        await ws.close(code=1013)
        return
    async with slots:
        await ws.accept()
        start = time.monotonic()

        async def emit(kind, **args):
            observe.record(kind, args)
            await ws.send_json(
                dict(type=kind, at=round((time.monotonic() - start) * 1000), **args)
            )

        try:
            async with asyncio.timeout(300):
                if mode == "native":
                    await native(ws, emit)
                else:
                    await Session(
                        app.state.speech,
                        app.state.brains[mode],
                        emit,
                        strategy,
                        speculate,
                        voice,
                        tune,
                        booking=mode == "booking",
                        fault=fault,
                        dsp=dsp,
                        lexicon=lexicon,
                        echo=echo,
                    ).run(ws)
        except WebSocketDisconnect:
            return
        except TimeoutError:
            await ws.close(code=1000, reason="Five minute session limit")
        except (ValueError, KeyError, TypeError):
            await ws.close(code=1008)
        except Exception as exc:  # noqa: BLE001 - isolate provider failures per session
            print("Session error", type(exc).__name__, flush=True)
            await ws.close(code=1011)


try:  # optional: install with --extra webrtc
    from .webrtc import router as webrtc_router
except ImportError:
    pass
else:
    app.include_router(
        webrtc_router(slots, lambda: app.state.speech, lambda: app.state.brains)
    )
app.mount("/", StaticFiles(directory="playground/dist", html=True, check_dir=False))
