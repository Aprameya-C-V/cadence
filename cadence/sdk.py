"""Async client for a running Cadence server."""

import json
from contextlib import asynccontextmanager
from urllib.parse import urlencode

from websockets.asyncio.client import connect


class Client:
    def __init__(self, socket):
        self.socket = socket

    async def audio(self, pcm: bytes):
        if len(pcm) != 1024:
            raise ValueError("Expected 512 signed 16-bit mono samples")
        await self.socket.send(pcm)

    async def send(self, kind, **fields):
        await self.socket.send(json.dumps({"type": kind, **fields}))

    async def events(self):
        async for message in self.socket:
            yield json.loads(message)


@asynccontextmanager
async def session(url="ws://127.0.0.1:7860", **options):
    async with connect(
        url.rstrip("/") + "/session?" + urlencode(options),
        max_size=4 * 1024 * 1024,
        proxy=None,
    ) as socket:
        first = json.loads(await socket.recv())
        if first["type"] != "ready":
            raise RuntimeError("Runtime did not initialize")
        yield Client(socket)
