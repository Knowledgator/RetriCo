"""Tests for the shared model loader."""

import sys
import types
from unittest.mock import MagicMock

import pytest

from retrico.extraction.gliner_engine import GLiNEREngine
from retrico.modeling import model_loader as ml
from retrico.modeling.embeddings import GLiNERBiEncoderEmbedding


@pytest.fixture(autouse=True)
def _cache(monkeypatch):
    monkeypatch.setattr(ml, "_CACHE", {})


def _fake(monkeypatch, module, **attrs):
    monkeypatch.setitem(sys.modules, module, types.SimpleNamespace(**attrs))


@pytest.mark.parametrize("loader,attr", [
    (ml.load_cross_encoder, "CrossEncoder"),
    (ml.load_sentence_transformer, "SentenceTransformer"),
])
def test_cached_per_options(monkeypatch, loader, attr):
    cls = MagicMock(side_effect=lambda *a, **k: object())
    _fake(monkeypatch, "sentence_transformers", **{attr: cls})
    first = loader("m")
    assert loader("m") is first
    assert loader("m", device="cpu") is not first
    assert loader("other") is not first
    assert [c.kwargs for c in cls.call_args_list] == [{}, {"device": "cpu"}, {}]
    ml.clear_model_cache()
    assert loader("m") is not first


def test_failed_load_is_not_cached(monkeypatch):
    cls = MagicMock(side_effect=[OSError("offline"), "model"])
    _fake(monkeypatch, "sentence_transformers", CrossEncoder=cls)
    with pytest.raises(OSError):
        ml.load_cross_encoder("m")
    assert ml.load_cross_encoder("m") == "model"


def test_gliner_shared_by_engine_and_embeddings(monkeypatch):
    cls = MagicMock()
    cls.from_pretrained.return_value.encode_labels.return_value = [[0.0]]
    _fake(monkeypatch, "gliner", GLiNER=cls)
    engine = GLiNEREngine(model="m", device="cuda")
    engine._load_model()
    GLiNERBiEncoderEmbedding(model_name="m", device="cuda").dimension
    cls.from_pretrained.assert_called_once_with("m", map_location="cuda")


@pytest.mark.parametrize("module,load,package", [
    ("gliclass", ml.load_gliclass_pipeline, "gliclass"),
    ("gliner", ml.load_gliner, "gliner"),
    ("sentence_transformers", ml.load_cross_encoder, "sentence-transformers"),
    ("sentence_transformers", ml.load_sentence_transformer, "sentence-transformers"),
])
def test_missing_package(monkeypatch, module, load, package):
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ImportError, match=f"pip install {package}"):
        load("m")


def test_resolve_device():
    assert ml.resolve_device("cuda:3") == "cuda:3"
    assert ml.resolve_device() in ("cpu", "cuda:0")
