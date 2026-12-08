"""Verifier orchestration tests; feature extraction and inference are stubbed."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


@pytest.mark.parametrize("mode", ["baseline", "cache", "sdpa"])
def test_verifier_extracts_union_and_preserves_parity_modes(tmp_path, monkeypatch, mode):
    script = Path(__file__).resolve().parents[1] / "packaging" / "verify_runtime.py"
    spec = importlib.util.spec_from_file_location("verify_runtime_under_test", script)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)

    root = tmp_path / "app"
    families = root / "models"
    families.mkdir(parents=True)
    for family in ("a", "b"):
        directory = families / family
        directory.mkdir()
        (directory / "family.json").write_text(json.dumps({
            "heads": {d: f"{d}.npz" for d in
                      ("accuracy", "fluency", "prosody")}
        }))
    reference = tmp_path / "reference.txt"
    reference.write_text("spoken words", encoding="utf-8")
    audio = tmp_path / "audio.wav"
    audio.touch()
    output = tmp_path / "output"
    resources = tmp_path / "resources"
    events = []
    legacy = {"xeus", "xlsr", "phoneticxeus", "ipa"}
    selected = {
        ("a", "accuracy"): ["xeus:baseline"],
        ("a", "fluency"): ["xlsr:block16", "ipa"],
        ("a", "prosody"): ["phoneticxeus:block17"],
        ("b", "accuracy"): ["xeus:block17"],
        ("b", "fluency"): ["xlsr:baseline"],
        ("b", "prosody"): ["phoneticxeus:baseline"],
    }
    expected_blocks = legacy | {n for blocks in selected.values() for n in blocks}
    widths = {n: 17 if n == "ipa" else 2048 for n in expected_blocks}
    features = {
        n: np.full((1, width), i + 1, dtype=np.float32)
        for i, (n, width) in enumerate(sorted(widths.items()))
    }

    class Head:
        def __init__(self, path):
            self.family = path.parent.name
            self.dimension = path.stem
            self.blocks = selected[self.family, self.dimension]

        def predict_features(self, x):
            expected = np.concatenate([features[n] for n in self.blocks], axis=1)
            np.testing.assert_array_equal(x, expected)
            events.append(("score", self.family, self.dimension))
            return np.array([[11.0, 22.0, 33.0]])

    def extract_blocks(given_audio, text, requested, given_resources):
        assert given_audio == audio
        assert text == "spoken words"
        assert given_resources == resources
        assert set(requested) == expected_blocks
        events.append(("extract",))
        return features

    class Attention:
        calls = 7
        patched = 3

        def __enter__(self):
            events.append(("attention",))
            return self

        def __exit__(self, *exc):
            return False

    class Verification:
        def __enter__(self):
            events.append(("verification",))

        def __exit__(self, *exc):
            return False

    class Cleanup:
        def remove(self):
            events.append(("cleanup",))

    monkeypatch.setitem(sys.modules, "torch", _module(
        "torch", set_num_threads=lambda n: None,
        set_num_interop_threads=lambda n: None))
    monkeypatch.setitem(sys.modules, "oollim_app.common", _module(
        "oollim_app.common", imports_path=lambda: None, RESOURCES=resources))
    monkeypatch.setitem(sys.modules, "oollim_app.layer_features", _module(
        "oollim_app.layer_features", extract_blocks=extract_blocks))
    monkeypatch.setitem(sys.modules, "oollim_app.attention_runtime", _module(
        "oollim_app.attention_runtime", AttentionRuntime=Attention))
    monkeypatch.setitem(sys.modules, "oollim_app.verification", _module(
        "oollim_app.verification",
        install_encoder_cache=lambda: events.append(("cache",)),
        inference_verification=Verification))
    monkeypatch.setitem(sys.modules, "pronunciation", _module("pronunciation"))
    monkeypatch.setitem(sys.modules, "pronunciation.inference_memory", _module(
        "pronunciation.inference_memory", install=Cleanup))
    monkeypatch.setitem(sys.modules, "pronunciation.fusion", _module(
        "pronunciation.fusion", UnifiedScorer=Head))

    verifier.main([
        "--app-root", str(root), "--mode", mode,
        "--audio", str(audio), "--reference", str(reference),
        "--output", str(output),
    ])

    report = json.loads((output / f"{mode}.json").read_text())
    assert report["mode"] == mode
    assert report["seconds"] >= 0
    assert report["attention_calls"] == (7 if mode == "sdpa" else 0)
    assert report["attention_instances"] == (3 if mode == "sdpa" else 0)
    assert report["scores"] == {
        f"models/{family}/family.json/{dimension}": score
        for family in ("a", "b")
        for dimension, score in (
            ("accuracy", 11.0), ("fluency", 22.0), ("prosody", 33.0))
    }
    with np.load(output / f"{mode}.npz") as saved:
        assert set(saved.files) == expected_blocks
        for name in expected_blocks:
            np.testing.assert_array_equal(saved[name], features[name])
    assert events.count(("extract",)) == 1
    assert events.count(("score", "a", "fluency")) == 1
    assert events.count(("cache",)) == (mode != "baseline")
    assert events.count(("verification",)) == (mode != "baseline")
    assert events.count(("attention",)) == (mode == "sdpa")
    assert events[-1] == ("cleanup",)
