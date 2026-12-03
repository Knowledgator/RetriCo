"""Triplet filter backends.

A triplet filter judges which relations of a retrieved subgraph are relevant to
a query. Backends only return decisions; thresholding, ``top_k`` and entity
pruning are handled by :mod:`retrico.query.triplet_filter`, so switching
backends never changes how results are post-processed.

Built-in backends (selected via the ``method`` config key):

- ``"gliclass"``: GLiClass, scoring many triplets per model call
- ``"cross_encoder"``: sentence-transformers ``CrossEncoder``
- ``"triplet_embedding"``: cosine similarity of query and triplet embeddings

Custom backends can be added with :func:`register_triplet_filter`. Extend
:class:`TextTripletFilter` to score verbalized triplets, or
:class:`BaseTripletFilter` to work on the relations themselves.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Type, Union
import logging

from ..models.graph import Subgraph
from ..models.relation import Relation
from .embeddings import create_embedding_model
from .model_loader import load_gliclass_pipeline
from .rerankers import CrossEncoderReranker
from .utils import cosine_similarities, create_verbalizer, filter_kwargs, split_evenly

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TripletDecision:
    """Verdict for one triplet.

    Attributes:
        score: Relevance (higher = more relevant), or None if not scored.
        keep: Explicit verdict, bypassing the score threshold. None leaves the
            decision to the threshold; unscored triplets are then kept.
    """
    score: Optional[float] = None
    keep: Optional[bool] = None


@dataclass
class TripletFilterContext:
    """Query-level information available to a filter.

    Attributes:
        query: The query text.
        query_embedding: Precomputed query vector, if the caller supplied one.
        subgraph: The unfiltered subgraph.
    """
    query: str
    query_embedding: Optional[List[float]] = None
    subgraph: Subgraph = field(default_factory=Subgraph)


class BaseTripletFilter(ABC):
    """Abstract base for triplet filters."""

    #: Used when the config sets no ``score_threshold``.
    default_threshold: Optional[float] = None
    #: Used when the config sets neither ``top_k`` nor ``score_threshold`` (0 = all).
    default_top_k: int = 0

    @abstractmethod
    def judge(
        self, context: TripletFilterContext, relations: List[Relation]
    ) -> List[TripletDecision]:
        """Return one decision per relation, in input order."""
        ...


class TextTripletFilter(BaseTripletFilter):
    """Base for filters that score verbalized triplets.

    Args:
        verbalizer: "arrow" or "natural" (default: the class's
            ``default_verbalizer``).
        template, relation_templates: See
            :func:`retrico.modeling.utils.create_verbalizer`.
    """

    default_verbalizer: str = "natural"

    def __init__(
        self,
        *,
        verbalizer: Optional[str] = None,
        template: Optional[str] = None,
        relation_templates: Optional[Dict[str, str]] = None,
    ):
        self._verbalize = create_verbalizer(
            verbalizer or self.default_verbalizer,
            template=template,
            relation_templates=relation_templates,
        )

    @abstractmethod
    def score(self, context: TripletFilterContext, texts: List[str]) -> List[float]:
        """Score unique triplet texts (higher = more relevant), in input order."""
        ...

    def judge(
        self, context: TripletFilterContext, relations: List[Relation]
    ) -> List[TripletDecision]:
        texts = [self._verbalize(r) for r in relations]
        unique = list(dict.fromkeys(texts))
        if not unique:
            return []
        scores = self.score(context, unique)
        if len(scores) != len(unique):
            raise ValueError(
                f"Triplet filter returned {len(scores)} scores for "
                f"{len(unique)} triplets."
            )
        by_text = dict(zip(unique, scores))
        return [TripletDecision(score=float(by_text[t])) for t in texts]


class GLiClassTripletFilter(TextTripletFilter):
    """GLiClass triplet filter.

    In the default ``"labels"`` mode the query is the text and triplets are
    candidate labels, so one model input covers ``triplets_per_call`` triplets.
    Scores depend on which triplets share an input: a ``score_threshold`` is
    only meaningful for the ``triplets_per_call`` it was tuned with, and small
    groups tend to over-score irrelevant triplets. Groups are kept evenly
    sized for the same reason.

    Args:
        model_name: HuggingFace model name or path.
        device: Defaults to ``"cuda:0"`` when available, otherwise ``"cpu"``.
        triplets_per_call: Max triplets sharing one model input.
        batch_size: Model inputs per forward pass.
        max_length: Max token length of a model input. Groups are made smaller
            when they would not fit.
        prompt: Task description; the mode's default if omitted, "" for none.
        mode: "labels", or "rerank" to score each triplet as its own text
            with the query as the label (ignores ``triplets_per_call``).
    """

    default_verbalizer = "arrow"
    default_threshold = 0.5

    DEFAULT_PROMPTS = {
        "labels": "Select the facts relevant to answering the question.",
        "rerank": "Is this fact relevant to answering the query?",
    }
    # Approximate special tokens per input and per label.
    _INPUT_OVERHEAD = 16
    _LABEL_OVERHEAD = 2

    def __init__(
        self,
        *,
        model_name: str = "knowledgator/gliclass-v4-edge",
        device: Optional[str] = None,
        triplets_per_call: int = 32,
        batch_size: int = 8,
        max_length: int = 2048,
        prompt: Optional[str] = None,
        mode: str = "labels",
        verbalizer: Optional[str] = None,
        template: Optional[str] = None,
        relation_templates: Optional[Dict[str, str]] = None,
    ):
        super().__init__(
            verbalizer=verbalizer, template=template,
            relation_templates=relation_templates,
        )
        if mode not in self.DEFAULT_PROMPTS:
            raise ValueError(
                f"Unknown mode {mode!r}. Expected one of {list(self.DEFAULT_PROMPTS)}."
            )
        for name, value in (
            ("triplets_per_call", triplets_per_call), ("batch_size", batch_size),
        ):
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}.")
        self.model_name = model_name
        self.device = device
        self.triplets_per_call = triplets_per_call
        self.batch_size = batch_size
        self.max_length = max_length
        self.mode = mode
        self.prompt = self.DEFAULT_PROMPTS[mode] if prompt is None else prompt
        self._pipeline = None

    def _ensure_model(self):
        if self._pipeline is None:
            self._pipeline = load_gliclass_pipeline(
                self.model_name, device=self.device, max_length=self.max_length
            )

    def _token_counts(self, texts: List[str]) -> List[int]:
        tokenizer = getattr(self._pipeline, "pipe", self._pipeline).tokenizer
        # GLiClass may hold a multi-modal processor wrapping the tokenizer.
        tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        return [len(ids) for ids in encoded]

    def _group(self, query: str, texts: List[str]) -> List[List[str]]:
        """Split triplets into even groups that fit into ``max_length``."""
        counts = self._token_counts([query, self.prompt, *texts])
        budget = self.max_length - self._INPUT_OVERHEAD - counts[0] - counts[1]
        costs = [c + self._LABEL_OVERHEAD for c in counts[2:]]

        wanted = -(-len(texts) // self.triplets_per_call)
        n_groups = wanted
        while n_groups < len(texts) and any(
            sum(g) > budget for g in split_evenly(costs, n_groups)
        ):
            n_groups += 1
        if n_groups > wanted:
            logger.warning(
                f"Triplets do not fit into max_length={self.max_length}; using "
                f"{n_groups} model inputs instead of {wanted}. Scores are less "
                "comparable to those at the configured triplets_per_call."
            )
        if any(c > budget for c in costs):
            logger.warning(
                f"A single triplet exceeds max_length={self.max_length} and "
                "will be truncated."
            )
        return split_evenly(texts, n_groups)

    def score(self, context: TripletFilterContext, texts: List[str]) -> List[float]:
        self._ensure_model()
        # threshold=0.0: every label is returned with its score.
        kwargs: Dict[str, Any] = {"threshold": 0.0, "batch_size": self.batch_size}
        if self.prompt:
            kwargs["prompt"] = self.prompt

        if self.mode == "rerank":
            results = self._pipeline(texts, [context.query], **kwargs)
            return [float(preds[0]["score"]) if preds else 0.0 for preds in results]

        groups = self._group(context.query, texts)
        results = self._pipeline([context.query] * len(groups), groups, **kwargs)
        scores: List[float] = []
        for group, preds in zip(groups, results):
            by_label = {p["label"]: float(p["score"]) for p in preds}
            scores.extend(by_label.get(text, 0.0) for text in group)
        return scores


class CrossEncoderTripletFilter(TextTripletFilter):
    """Cross-encoder triplet filter scoring (query, triplet) pairs.

    Accepts the arguments of
    :class:`retrico.modeling.rerankers.CrossEncoderReranker`. Raw scores are
    model-specific logits, so the best 20 triplets are kept by default;
    ``activation="sigmoid"`` maps them to [0, 1] for thresholding.
    """

    default_top_k = 20

    def __init__(
        self,
        *,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: Optional[str] = None,
        batch_size: int = 32,
        max_length: Optional[int] = None,
        activation: Optional[str] = None,
        verbalizer: Optional[str] = None,
        template: Optional[str] = None,
        relation_templates: Optional[Dict[str, str]] = None,
    ):
        super().__init__(
            verbalizer=verbalizer, template=template,
            relation_templates=relation_templates,
        )
        self._model = CrossEncoderReranker(
            model_name=model_name, device=device, batch_size=batch_size,
            max_length=max_length, activation=activation,
        )

    def score(self, context: TripletFilterContext, texts: List[str]) -> List[float]:
        return self._model.score(context.query, texts)


class TripletEmbeddingFilter(TextTripletFilter):
    """Cosine similarity between query and verbalized-triplet embeddings.

    Args:
        embedding_method, model_name, device, batch_size, ...: Passed to
            :func:`retrico.modeling.embeddings.create_embedding_model`.

    A caller-supplied query embedding is used as-is and must come from the
    same model. Cosine ranges are model-specific, so the best 20 triplets are
    kept by default.
    """

    default_top_k = 20

    def __init__(
        self,
        *,
        verbalizer: Optional[str] = None,
        template: Optional[str] = None,
        relation_templates: Optional[Dict[str, str]] = None,
        **embedding_config,
    ):
        super().__init__(
            verbalizer=verbalizer, template=template,
            relation_templates=relation_templates,
        )
        self._model = create_embedding_model(embedding_config)

    def score(self, context: TripletFilterContext, texts: List[str]) -> List[float]:
        if context.query_embedding is not None:
            query_vec = context.query_embedding
            vectors = self._model.encode(texts)
        else:
            query_vec, *vectors = self._model.encode([context.query, *texts])
        return cosine_similarities(query_vec, vectors)


# -- registry / factory ------------------------------------------------------

_TRIPLET_FILTERS: Dict[str, Callable[..., BaseTripletFilter]] = {
    "gliclass": GLiClassTripletFilter,
    "cross_encoder": CrossEncoderTripletFilter,
    "triplet_embedding": TripletEmbeddingFilter,
}

# Keys consumed by the processor, never forwarded to a backend.
_PROCESSOR_KEYS = {
    "method", "score_threshold", "top_k", "min_triplets", "prune_entities", "on_error",
}


def register_triplet_filter(
    name: str,
    factory: Union[Type[BaseTripletFilter], Callable[..., BaseTripletFilter]],
) -> None:
    """Register a custom triplet filter backend.

    ``factory`` is called with the config keys that match its signature (all
    non-pipeline keys if it accepts ``**kwargs``).

    Example::

        class BlocklistFilter(BaseTripletFilter):
            def __init__(self, *, blocked=()):
                self.blocked = set(blocked)
            def judge(self, context, relations):
                return [TripletDecision(keep=r.relation_type not in self.blocked)
                        for r in relations]

        register_triplet_filter("blocklist", BlocklistFilter)
        builder.triplet_filter(method="blocklist", blocked=["MENTIONS"])
    """
    _TRIPLET_FILTERS[name] = factory


def list_triplet_filters() -> List[str]:
    """Return the names of all registered triplet filter backends."""
    return list(_TRIPLET_FILTERS)


def create_triplet_filter(config: Dict[str, Any]) -> BaseTripletFilter:
    """Create a triplet filter from a config dict.

    The ``method`` key selects the backend (default ``"gliclass"``). Pipeline
    keys and keys the backend does not accept are ignored; ``None`` values are
    dropped so that backend defaults apply.
    """
    method = config.get("method", "gliclass")
    if method not in _TRIPLET_FILTERS:
        raise ValueError(
            f"Unknown triplet filter method {method!r}. "
            f"Available: {list_triplet_filters()}"
        )
    factory = _TRIPLET_FILTERS[method]
    backend_cfg = {
        k: v for k, v in config.items()
        if k not in _PROCESSOR_KEYS and not k.startswith("__") and v is not None
    }
    result = factory(**filter_kwargs(factory, backend_cfg))
    if not isinstance(result, BaseTripletFilter):
        raise TypeError(
            f"Triplet filter factory for {method!r} returned "
            f"{type(result).__name__}, expected a BaseTripletFilter instance."
        )
    return result
