from cadence.acoustics import Acoustics
from cadence.booking import Booking


def test_challenge_rejects_generic_or_incorrect_confirmation():
    with Booking(fault=True) as b:
        b.handle("Fifteen seats on Friday")
        b.handle("Bravo Oscar Mike")
        b.ack()
        for reply in ("confirm", "confirm fifty friday", "confirm fifteen monday"):
            b.handle(reply)
            assert b.state()["count"] == 0
            b.ack()
        b.handle("confirm fifteen friday")
        assert b.state()["count"] == 1
        assert b.state()["recovered"]


def test_challenge_kept_on_reconnect(tmp_path):
    path = str(tmp_path / "reservations.db")
    with Booking(path) as b:
        b.handle("fifteen seats on tuesday")
        b.handle("delta echo lima")
        b.ack()
    with Booking(path) as b:
        b.handle("confirm")
        assert not b.state()["count"]


def test_pitch_contour_and_risk():
    a = Acoustics("raw")
    for p in (120, 121, 120, 143, 158, 157):
        a.features.append(dict(pitch_hz=p, harmonicity=0.9, risk=False))
    assert a.adjustment() > 0
    a.features.reverse()
    assert a.adjustment() < 0
    for f in a.features:
        f["risk"] = True
    assert a.risk and a.adjustment() > 0
