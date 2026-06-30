from pathlib import Path

import numpy as np


def tiny_batch() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    sequence = rng.normal(size=(12, 8, 6)).astype(np.float32)
    mask = np.ones((12, 8), dtype=bool)
    mask[:3, :2] = False
    sequence[:3, :2] = 0
    pace = (sequence[:, -3:, 0].mean(axis=1) * 0.2).astype(np.float32)
    pit = (sequence[:, -1, 1] > 0).astype(np.float32)
    return sequence, mask, pace, pit


def assert_prediction_contract(prediction) -> None:
    assert prediction.pace_mean.shape == (12,)
    assert prediction.pace_std.shape == (12,)
    assert prediction.pit_probability.shape == (12,)
    assert np.isfinite(prediction.pace_mean).all()
    assert (prediction.pace_std > 0).all()
    assert ((prediction.pit_probability >= 0) & (prediction.pit_probability <= 1)).all()


def test_keras_lstm_trains_saves_and_reloads(tmp_path: Path) -> None:
    from f1_strategy.models.keras_model import KerasLstmPredictor

    sequence, mask, pace, pit = tiny_batch()
    predictor = KerasLstmPredictor.build(sequence_length=8, feature_count=6, seed=7)
    history = predictor.fit(sequence, mask, pace, pit, epochs=1, batch_size=4)
    assert np.isfinite(history["loss"]).all()
    before = predictor.predict_batch(sequence, mask)
    assert_prediction_contract(before)
    predictor.save(tmp_path)
    after = KerasLstmPredictor.load(tmp_path).predict_batch(sequence, mask)
    np.testing.assert_allclose(before.pace_mean, after.pace_mean, rtol=1e-5, atol=1e-5)


def test_pytorch_transformer_masks_padding_and_reloads(tmp_path: Path) -> None:
    from f1_strategy.models.pytorch_model import TorchTransformerPredictor

    sequence, mask, pace, pit = tiny_batch()
    predictor = TorchTransformerPredictor.build(sequence_length=8, feature_count=6, seed=7)
    history = predictor.fit(sequence, mask, pace, pit, epochs=1, batch_size=4)
    assert np.isfinite(history["loss"]).all()
    before = predictor.predict_batch(sequence, mask)
    assert_prediction_contract(before)
    changed = sequence.copy()
    changed[~mask] = 999
    padded = predictor.predict_batch(changed, mask)
    np.testing.assert_allclose(before.pace_mean, padded.pace_mean, atol=1e-5)
    predictor.save(tmp_path)
    after = TorchTransformerPredictor.load(tmp_path).predict_batch(sequence, mask)
    np.testing.assert_allclose(before.pace_mean, after.pace_mean, rtol=1e-5, atol=1e-5)


def test_tensorflow_tcn_custom_loop_checkpoints_and_exports(tmp_path: Path) -> None:
    from f1_strategy.models.tensorflow_model import TensorFlowTcnPredictor

    sequence, mask, pace, pit = tiny_batch()
    predictor = TensorFlowTcnPredictor.build(sequence_length=8, feature_count=6, seed=7)
    history = predictor.fit(sequence, mask, pace, pit, epochs=1, batch_size=4)
    assert np.isfinite(history["loss"]).all()
    before = predictor.predict_batch(sequence, mask)
    assert_prediction_contract(before)
    predictor.save(tmp_path)
    after = TensorFlowTcnPredictor.load(tmp_path).predict_batch(sequence, mask)
    np.testing.assert_allclose(before.pace_mean, after.pace_mean, rtol=1e-5, atol=1e-5)
    export_path = predictor.export(tmp_path / "saved_model")
    assert (export_path / "saved_model.pb").exists()
