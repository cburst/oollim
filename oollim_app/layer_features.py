"""Portable, sequential extraction of pinned final and intermediate features."""

import gc
import json
from pathlib import Path

import numpy as np

from .common import ROOT, OollimError


_ALLOWED = {
    "xeus", "xlsr", "phoneticxeus", "ipa",
    "xeus:baseline", "xeus:block17",
    "xlsr:baseline", "xlsr:block16",
    "phoneticxeus:baseline", "phoneticxeus:block15", "phoneticxeus:block17",
}
for encoder in ("xlsr", "xeus", "phoneticxeus"):
    indices = (8,12,14,16,19,22,24) if encoder == "xlsr" else (6,10,11,13,15,17,19)
    _ALLOWED.update(f"{encoder}:block{i}" for i in indices)
_STAGE = {"xeus": 2, "xlsr": 3, "phoneticxeus": 4}


def _pool(frames):
    import torch

    pooled = torch.cat((
        frames.mean(dim=0),
        torch.sqrt(frames.var(dim=0, unbiased=False) + 1e-5),
    ))
    return pooled.float().cpu().numpy()[None, :]


def _frames(value, name):
    import torch

    if not isinstance(value, torch.Tensor) or value.ndim != 2:
        raise ValueError(f"{name} returned invalid frames")
    if value.shape[0] == 0 or value.shape[1] != 1024:
        raise ValueError(f"{name} native frame width mismatch")
    if not torch.isfinite(value).all().item():
        raise ValueError(f"{name} returned nonfinite frames")
    return value


def _check_phonetic(resources, backbone, sha256, speech_root):
    for file, key in (
        ("phonetic.py", "adapter_sha256"),
        ("audio.py", "audio_sha256"),
        ("scoring.py", "pooling_sha256"),
    ):
        if sha256(speech_root / "pronunciation" / file) != backbone[key]:
            raise ValueError("Phonetic implementation does not match checkpoint")

    directory = resources / "phoneticxeus"
    for file, key in (
        ("config.json", "config_sha256"),
        ("pxeus/model/xeusphoneme/resources/ipa_vocab.json",
         "vocabulary_sha256"),
        ("model.safetensors", "weights_sha256"),
    ):
        if sha256(directory / file) != backbone[key]:
            raise ValueError("Phonetic resource does not match checkpoint")
    for file, expected in backbone["implementation"].items():
        if sha256(directory / file) != expected:
            raise ValueError("Phonetic source does not match checkpoint")


def extract_blocks(audio_path, reference_text, requested, resources, event=None, *, cuda_cache=None, strict_reference=True, research_dictionary=None):
    """Return only requested, single-utterance feature blocks.

    The caller owns runtime attention, verification-cache and memory scopes.
    """
    import torch
    from pronunciation.audio import read_audio
    from pronunciation.encoders import (
        ROOT as speech_root, EncoderConfig, XeusEncoder, XlsrEncoder, sha256,
    )
    from pronunciation.fusion import POOLING_COMPATIBILITY
    from pronunciation.phone_features import phone_evidence
    from pronunciation.phonetic_encoder import PhoneticEncoder, phonetic_config
    from pronunciation.text_reference import load_dictionary
    from pronunciation.reference_lookup import lookup

    requested = set(requested)
    unknown = requested - _ALLOWED
    if unknown:
        raise ValueError(f"Unsupported feature blocks: {sorted(unknown)}")
    resources = Path(resources)
    provenance = json.loads(
        (ROOT / "configs" / "extractor.json").read_text(encoding="utf-8")
    )["experiment_provenance"]
    generator = provenance["reference_generator"]
    dictionary = resources / "text-reference-v1" / "cmudict.dict"
    if sha256(dictionary) != generator["resource"]["sha256"]:
        raise ValueError("Dictionary checksum mismatch")
    for file, expected in (
        ("text_reference.py", generator["code_sha256"]),
        ("phone_features.py", provenance["feature_code_sha256"]),
    ):
        if sha256(speech_root / "pronunciation" / file) != expected:
            raise ValueError("Reference implementation does not match checkpoint")

    entries = load_dictionary(dictionary)
    if research_dictionary:
        if strict_reference or entries.keys() & research_dictionary.keys():
            raise ValueError("Research dictionary cannot override the pinned dictionary")
        entries.update(research_dictionary)
    phones, coverage = lookup(reference_text, entries, strict_reference)
    if not coverage["complete"]:
        raise OollimError(
            "E_REFERENCE_VOCABULARY",
            "Reference contains words outside the pinned pronunciation dictionary.",
            "Check spelling; write numbers and abbreviations as spoken words.",
        )

    needed = {
        name for name in _STAGE
        if any(key == name or key.startswith(name + ":") for key in requested)
        or (name == "phoneticxeus" and "ipa" in requested)
    }
    for name in needed:
        backbone = provenance["backbones"][name]
        if name == "phoneticxeus":
            _check_phonetic(resources, backbone, sha256, speech_root)
        else:
            if sha256(speech_root / "pronunciation" / "encoders.py") != (
                backbone["adapter_source_sha256"]
            ):
                raise ValueError("Encoder adapter does not match checkpoint")
            expected = backbone["pooling_source_sha256"]
            if sha256(speech_root / "pronunciation" / "scoring.py") not in (
                expected, POOLING_COMPATIBILITY.get(expected)
            ):
                raise ValueError("Pooling does not match checkpoint")

    waveform = read_audio(audio_path) if needed else None
    if needed and len(waveform) < 400:
        raise ValueError("Audio must contain at least 25 ms")
    if cuda_cache is not None and waveform is not None:
        from .cuda_runtime import require_cuda
        require_cuda()
        waveform = waveform.to('cuda:0')
    results = {}
    for name in _STAGE:
        stage = _STAGE[name]
        if name not in needed:
            if event:
                event(stage, "skipped", "Not required by selected heads")
            continue

        if event:
            event(stage, "running", f"Extracting {name} features")
        backbone = provenance["backbones"][name]
        if name == "phoneticxeus":
            config = phonetic_config()
            config.directory = str(resources / "phoneticxeus")
            encoder_class = PhoneticEncoder
        else:
            config = EncoderConfig(**backbone["backbone"])
            config.directory = str(resources / Path(config.directory).name)
            encoder_class = XeusEncoder if name == "xeus" else XlsrEncoder

        model = None
        hooks = []
        captured = {}
        try:
            if cuda_cache is None:
                model = encoder_class(config).eval()
            else:
                key = (name, json.dumps(backbone, sort_keys=True), str(resources))
                if key not in cuda_cache:
                    model = encoder_class(config).eval().to('cuda:0')
                    if name == 'phoneticxeus':
                        model.recognizer.model.to('cuda:0')
                    cuda_cache[key] = model
                model = cuda_cache[key]
            block_keys = sorted(k for k in requested if k.startswith(name + ":block"))
            for block_key in block_keys:
                index = int(block_key.split(":block")[1]) - 1
                if name == "xeus":
                    layer = model.encoder.encoders[index]
                elif name == "xlsr":
                    layer = model.model.encoder.layers[index]
                else:
                    layer = model.recognizer.model.encoder.encoders[index]

                def capture(module, args, output, key=block_key):
                    value = output
                    while isinstance(value, tuple):
                        value = value[0]
                    captured[key] = value.detach().clone()

                hooks.append(layer.register_forward_hook(capture))

            with torch.inference_mode():
                frames = _frames(model.encode_one(waveform), name)
                if name in requested or name + ":baseline" in requested:
                    baseline = _pool(frames)
                    for key in (name, name + ":baseline"):
                        if key in requested:
                            results[key] = baseline.copy()
                for block_key in block_keys:
                    middle = captured.get(block_key)
                    if middle is None or middle.shape != (
                        1, frames.shape[0], 1024
                    ):
                        raise ValueError(f"{name} intermediate frame shape mismatch")
                    results[block_key] = _pool(
                        _frames(middle[0], block_key)
                    )
                if name == "phoneticxeus" and "ipa" in requested:
                    logits = model.phone_logits(frames).cpu().numpy()
                    ipa, status = phone_evidence(
                        logits, model.vocabulary, model.blank_id,
                        phones, len(waveform) / 16000,
                    )
                    if not status["reference_complete"]:
                        raise ValueError("Reference-phone coverage is incomplete")
                    results["ipa"] = np.asarray(ipa)[None, :]
        finally:
            for hook in hooks:
                hook.remove()
            captured.clear()
            del model
            if cuda_cache is None:
                gc.collect()

        if event:
            event(stage, "done", f"{name} features ready")

    for key, value in results.items():
        width = 17 if key == "ipa" else 2048
        if value.shape != (1, width) or not np.isfinite(value).all():
            raise ValueError(f"{key} output shape or values are invalid")
    return results
