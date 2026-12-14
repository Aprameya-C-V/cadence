import numpy as np

from cadence.eot_model import NAMES, SR, LearnedEndpoint, features, fit, predict


def test_feature_row_matches_the_saved_weights():
    row = features("book two seats", 0.6, [0.0] * 5, [0.3], 2.0, True)
    assert len(row) == len(NAMES) == len(LearnedEndpoint().beta)
    assert np.isfinite(row).all()


def test_fit_separates_long_and_short_silences():
    rng = np.random.default_rng(0)
    silence = rng.uniform(0, 2, 400)
    x = np.stack([np.ones(400), silence], axis=1)
    y = (silence > 1).astype(float)
    beta = fit(x, y, np.ones(400), ridge=0.1)
    assert ((predict(beta, x) > 0.5) == y).mean() > 0.97


def test_learned_endpoint_waits_for_the_minimum_and_for_speech():
    endpoint = LearnedEndpoint()
    assert endpoint.delay_ms("yes", 2000, False) == endpoint.TIMEOUT_MS
    t = np.arange(SR) / SR
    endpoint.accept((0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32), True)
    endpoint.accept(np.zeros(SR, np.float32), False)
    assert endpoint.delay_ms("yes", 300, False) == endpoint.TIMEOUT_MS
    assert endpoint.delay_ms("yes", 1500, False) in (1500, endpoint.TIMEOUT_MS)
    endpoint.reset()
    assert endpoint.onset is None and not endpoint.holds


def test_saved_trees_give_a_probability_without_the_audio_model():
    import json

    from cadence.eot_model import TREES, FusedEndpoint

    saved = json.loads(TREES.read_text())
    endpoint = FusedEndpoint.__new__(FusedEndpoint)
    endpoint.base, endpoint.trees = saved["base"], saved["trees"]
    assert 0 < endpoint.score(np.zeros(len(NAMES) + 1)) < 1
