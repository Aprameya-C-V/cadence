from cadence.tuner import Choice, Tuner


def test_revise_confirm_undo():
    t = Tuner(Choice("fixed", False))
    assert "1056" in t.handle("budget eleven hundred milliseconds")
    assert t.current == Choice("fixed", False)
    assert "1087" in t.handle("compare both runs")
    assert t.pending == Choice("adaptive", False)
    assert "1002" in t.handle("why")
    assert "Applied" in t.handle("confirm")
    assert t.current == Choice("adaptive", False)
    assert "No pending" in t.handle("confirm")
    assert t.revision == 1
    assert "Restored" in t.handle("undo")
    assert t.current == Choice("fixed", False)
    assert "287" in t.handle("budget eight hundred milliseconds")
    assert "No pending" in t.handle("confirm")


def test_cancel_disallows_stale_confirmation():
    t = Tuner(Choice("fixed", False))
    t.handle("budget 1100 ms")
    t.handle("cancel")
    t.handle("confirm")
    assert t.revision == 0
