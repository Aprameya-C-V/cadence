import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from cadence.runtime import Session


@pytest.fixture
def runtime():
    speech = Mock()
    speech.synth.return_value = (bytes(1024), 24000)
    brain = AsyncMock()
    brain.answer.return_value = "First phrase. Second phrase."
    return Session(speech, brain, AsyncMock(), speculate=True)


@pytest.mark.asyncio
async def test_interrupt_freezes_context(runtime):
    await runtime.commit("Tell me two things")
    await runtime.reply
    runtime.playback.ack(1, 0)
    await runtime.interrupt()
    runtime.playback.ack(1, 1)
    assert runtime.messages("continue")[-2]["content"] == "First phrase. "


@pytest.mark.asyncio
async def test_before_ack(runtime):
    await runtime.commit("question")
    await runtime.reply
    await runtime.interrupt()
    assert len(runtime.messages("another")) == 2


@pytest.mark.asyncio
async def test_draft_never_speaks_early(runtime):
    draft = asyncio.create_task(runtime.brain.answer([]))
    runtime.pending = "hello", draft
    await draft
    runtime.speech.synth.assert_not_called()
    await runtime.commit("hello")
    await runtime.reply
    runtime.brain.answer.assert_awaited_once()
    assert runtime.speech.synth.call_count == 2


@pytest.mark.asyncio
async def test_draft_change(runtime):
    draft = asyncio.create_task(asyncio.sleep(10))
    runtime.pending = "hello", draft
    await runtime.commit("hello again")
    await runtime.reply
    assert draft.cancelled()
    runtime.brain.answer.assert_awaited_once()


@pytest.mark.asyncio
async def test_clock_routes_without_llm(runtime):
    await runtime.commit("what time is it")
    await runtime.reply
    runtime.brain.answer.assert_not_called()
    assert "India" in runtime.speech.synth.call_args.args[0]
