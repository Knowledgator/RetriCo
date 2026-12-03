"""Loading of all local models used by RetriCo.

Pretrained models are cached per process, so components that use the same
checkpoint with the same options share one copy in memory. Cached models stay
loaded until :func:`clear_model_cache` is called.

Heavy dependencies are imported on first use.
"""

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple
import json
import logging
import os
import threading

logger = logging.getLogger(__name__)

_CACHE: Dict[Tuple, Any] = {}
_LOCK = threading.RLock()


def _cached(key: Tuple, load: Callable[[], Any]) -> Any:
    with _LOCK:
        if key not in _CACHE:
            _CACHE[key] = load()
        return _CACHE[key]


def clear_model_cache() -> None:
    """Drop all cached models (those still referenced elsewhere stay alive)."""
    with _LOCK:
        _CACHE.clear()


def resolve_device(device: Optional[str] = None) -> str:
    """Return *device*, or ``"cuda:0"`` if available, otherwise ``"cpu"``."""
    if device is not None:
        return device
    try:
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# -- pretrained models --------------------------------------------------------


def load_gliclass_pipeline(
    model_name: str, *, device: Optional[str] = None, max_length: int = 2048
) -> Any:
    """Load a multi-label GLiClass zero-shot classification pipeline.

    Args:
        model_name: HuggingFace model name or path.
        device: Device to run on (default: see :func:`resolve_device`).
        max_length: Max token length of the model input.
    """
    try:
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline
    except ImportError:
        raise ImportError(
            "gliclass package required. Install with: pip install gliclass"
        )
    device = resolve_device(device)

    def load():
        pipeline = ZeroShotClassificationPipeline(
            GLiClassModel.from_pretrained(model_name),
            model_name,  # loads the tokenizer
            classification_type="multi-label",
            max_length=max_length,
            device=device,
        )
        logger.info(f"GLiClass loaded: {model_name} (device={device})")
        return pipeline

    return _cached((ZeroShotClassificationPipeline, model_name, device, max_length), load)


def load_cross_encoder(
    model_name: str, *, device: Optional[str] = None, max_length: Optional[int] = None
) -> Any:
    """Load a sentence-transformers ``CrossEncoder``.

    Args:
        model_name: HuggingFace model name or path.
        device: Device to run on (library default if omitted).
        max_length: Max token length of a pair (model default if omitted).
    """
    try:
        from sentence_transformers import CrossEncoder
    except ImportError:
        raise ImportError(
            "sentence-transformers package required for cross-encoders. "
            "Install with: pip install sentence-transformers"
        )

    def load():
        kwargs: Dict[str, Any] = {}
        if device is not None:
            kwargs["device"] = device
        if max_length is not None:
            kwargs["max_length"] = max_length
        model = CrossEncoder(model_name, **kwargs)
        logger.info(f"CrossEncoder loaded: {model_name}")
        return model

    return _cached((CrossEncoder, model_name, device, max_length), load)


def load_sentence_transformer(model_name: str, *, device: Optional[str] = None) -> Any:
    """Load a ``SentenceTransformer``.

    Args:
        model_name: HuggingFace model name or path.
        device: Device to run on (library default if omitted).
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        raise ImportError(
            "sentence-transformers package required. "
            "Install with: pip install sentence-transformers"
        )

    def load():
        kwargs = {} if device is None else {"device": device}
        model = SentenceTransformer(model_name, **kwargs)
        logger.info(f"SentenceTransformer loaded: {model_name}")
        return model

    return _cached((SentenceTransformer, model_name, device), load)


def load_gliner(model_name: str, *, device: Optional[str] = None) -> Any:
    """Load a GLiNER model (NER, relation extraction or bi-encoder).

    Args:
        model_name: HuggingFace model name or path.
        device: Device to run on (library default if omitted).
    """
    try:
        from gliner import GLiNER
    except ImportError:
        raise ImportError(
            "gliner package required. Install with: pip install gliner"
        )

    def load():
        kwargs = {} if device is None else {"map_location": device}
        model = GLiNER.from_pretrained(model_name, **kwargs)
        logger.info(f"GLiNER loaded: {model_name}")
        return model

    return _cached((GLiNER, model_name, device), load)


# -- trained KG embedding models ----------------------------------------------


@dataclass
class KGEModel:
    """A trained PyKEEN model with its label mappings."""
    model: Any
    entity_to_id: Dict[str, int]
    relation_to_id: Dict[str, int]


def load_kge_model(
    model_path: Optional[str],
    *,
    model_name: str = "RotatE",
    embedding_dim: int = 128,
    device: str = "cpu",
) -> KGEModel:
    """Load a PyKEEN model saved by ``kg_embedding_storer``.

    Not cached: the files change whenever the model is retrained.

    Args:
        model_path: Directory with model weights and mappings.
        model_name, embedding_dim: Used if the directory has no metadata.
        device: Device to load the model on.
    """
    try:
        import torch
        from pykeen.models import get_model_cls
    except ImportError:
        raise ImportError(
            "pykeen and torch are required for KG scoring. "
            "Install with: pip install pykeen"
        )

    if not model_path or not os.path.isdir(model_path):
        raise ValueError(f"Invalid model_path: {model_path}")

    def read_json(name: str) -> Any:
        with open(os.path.join(model_path, name)) as f:
            return json.load(f)

    entity_to_id = read_json("entity_to_id.json")
    relation_to_id = read_json("relation_to_id.json")
    if os.path.exists(os.path.join(model_path, "metadata.json")):
        metadata = read_json("metadata.json")
        model_name = metadata.get("model_name", model_name)
        embedding_dim = metadata.get("entity_dim", embedding_dim)

    model_cls = get_model_cls(model_name)

    from pykeen.triples import TriplesFactory
    from .utils import triples_to_array

    # PyKEEN needs a triples factory to initialize a model.
    entity, relation = next(iter(entity_to_id)), next(iter(relation_to_id))
    triples_factory = TriplesFactory.from_labeled_triples(
        triples_to_array([(entity, relation, entity)]),
        entity_to_id=entity_to_id,
        relation_to_id=relation_to_id,
    )
    model = model_cls(
        triples_factory=triples_factory, embedding_dim=embedding_dim
    ).to(device)
    model.load_state_dict(
        torch.load(os.path.join(model_path, "model.pt"), map_location=device)
    )
    model.eval()
    return KGEModel(model, entity_to_id, relation_to_id)
