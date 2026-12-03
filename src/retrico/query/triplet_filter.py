"""Triplet filter — keep only the relations relevant to the query."""

from typing import Any, Dict, List, Optional, Set, Tuple
import logging

from ..core.base import BaseProcessor
from ..core.registry import query_registry
from ..modeling.utils import canonical_triplet, get_field
from ..models.document import Chunk
from ..models.entity import Entity
from ..models.graph import Subgraph
from ..models.relation import Relation
from .base_retriever import is_relation_chunk

logger = logging.getLogger(__name__)


class TripletFilterProcessor(BaseProcessor):
    """Filter the relations of a subgraph by relevance to the query.

    Judges every distinct triplet with a backend (see
    :mod:`retrico.modeling.triplet_filters`), applies ``score_threshold`` and
    ``top_k``, and stores scores in
    ``relation.properties["triplet_filter_score"]`` (``relation.score``, the
    extraction confidence, is untouched). Kept relations are sorted by score.
    Copies of the same triplet share one decision and count once. Chunks that a
    retriever fetched only as the source of dropped triplets are removed.

    Config keys:
        method: str — backend: "gliclass" (default), "cross_encoder",
            "triplet_embedding", or a name added with ``register_triplet_filter``.
        score_threshold: float — drop triplets scoring below this (default:
            the backend's; 0.5 for gliclass, none for the others).
        top_k: int — max triplets to keep, 0 = all (default: the backend's if
            ``score_threshold`` is unset too, otherwise 0).
        min_triplets: int — restore the best-scoring dropped triplets until
            this many are kept (default: 0).
        prune_entities: str — "orphaned" (default) removes entities whose
            relations were all dropped, "none" keeps all entities. Entities
            mentioned in the query or without relations before filtering are
            always kept.
        on_error: str — "raise" (default), or "passthrough" to log backend
            failures and return the subgraph unfiltered.
        Remaining keys are forwarded to the backend.
    """

    default_inputs = {
        "query": "$input.query",
        "subgraph": "retriever_result.subgraph",
    }
    default_output = "triplet_filter_result"

    def __init__(self, config_dict: Dict[str, Any], pipeline: Any = None):
        super().__init__(config_dict, pipeline)
        self.score_threshold: Optional[float] = config_dict.get("score_threshold")
        self.top_k: Optional[int] = config_dict.get("top_k")
        self.min_triplets: int = config_dict.get("min_triplets") or 0
        self.prune_entities: str = config_dict.get("prune_entities", "orphaned")
        self.on_error: str = config_dict.get("on_error", "raise")
        if self.prune_entities not in ("orphaned", "none"):
            raise ValueError(
                f"Unknown prune_entities {self.prune_entities!r}. "
                "Expected 'orphaned' or 'none'."
            )
        if self.on_error not in ("raise", "passthrough"):
            raise ValueError(
                f"Unknown on_error {self.on_error!r}. Expected 'raise' or 'passthrough'."
            )
        if (self.top_k or 0) < 0 or self.min_triplets < 0:
            raise ValueError("top_k and min_triplets must be >= 0.")
        if self.top_k and self.min_triplets > self.top_k:
            raise ValueError(
                f"min_triplets ({self.min_triplets}) exceeds top_k ({self.top_k})."
            )
        # Built eagerly so bad options fail at build time; models load lazily.
        from ..modeling.triplet_filters import create_triplet_filter
        self._filter = create_triplet_filter(config_dict)

    def __call__(
        self,
        *,
        query: str,
        subgraph: Any,
        entities: Any = None,
        query_embedding: Optional[List[float]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Filter the subgraph's relations.

        Args:
            query: Query text.
            subgraph: Subgraph or dict.
            entities: Optional query entity mentions, protected from pruning.
            query_embedding: Optional precomputed query vector.

        Returns:
            {"subgraph": Subgraph, "scored_triples": kept triplets as dicts,
             "stats": dict}
        """
        if isinstance(subgraph, dict):
            subgraph = Subgraph(**subgraph)
        elif not isinstance(subgraph, Subgraph):
            subgraph = Subgraph()

        groups = _group_duplicates(subgraph.relations)
        if not groups:
            return self._result(subgraph, subgraph, [])

        from ..modeling.triplet_filters import TripletFilterContext
        context = TripletFilterContext(
            query=query, query_embedding=query_embedding, subgraph=subgraph
        )
        try:
            decisions = self._filter.judge(context, [g[0] for g in groups])
            if len(decisions) != len(groups):
                raise ValueError(
                    f"Triplet filter returned {len(decisions)} decisions for "
                    f"{len(groups)} triplets."
                )
        except Exception as e:
            if self.on_error == "raise":
                raise
            logger.warning(f"Triplet filter failed, returning subgraph unfiltered: {e}")
            return self._result(subgraph, subgraph, [])

        relations: List[Relation] = []
        scored_triples: List[Dict[str, Any]] = []
        for idx in self._select(decisions):
            score = decisions[idx].score
            for relation in groups[idx]:
                if score is not None:
                    relation = relation.model_copy(update={"properties": {
                        **relation.properties, "triplet_filter_score": float(score),
                    }})
                relations.append(relation)
            first = groups[idx][0]
            scored_triples.append({
                "head": first.head_text,
                "relation": first.relation_type,
                "tail": first.tail_text,
                "score": score,
            })

        kept_entities = subgraph.entities
        if self.prune_entities == "orphaned":
            kept_entities = _prune_orphaned(
                subgraph.entities, subgraph.relations, relations, entities or []
            )
        filtered = Subgraph(
            entities=kept_entities,
            relations=relations,
            chunks=_drop_unsupported_chunks(subgraph.chunks, relations),
        )
        return self._result(subgraph, filtered, scored_triples)

    def _select(self, decisions: List[Any]) -> List[int]:
        """Return indices of kept triplets, best first."""
        threshold, top_k = self.score_threshold, self.top_k
        if top_k is None:
            top_k = self._filter.default_top_k if threshold is None else 0
            if top_k:
                top_k = max(top_k, self.min_triplets)
        if threshold is None:
            threshold = self._filter.default_threshold

        def keeps(d) -> bool:
            if d.keep is not None:
                return d.keep
            return d.score is None or threshold is None or d.score >= threshold

        # Stable: ties keep retrieval order, unscored triplets go last.
        def rank(i: int):
            score = decisions[i].score
            return (score is None, -score if score is not None else 0.0)

        order = sorted(range(len(decisions)), key=rank)
        kept = [i for i in order if keeps(decisions[i])]
        if top_k:
            kept = kept[:top_k]
        if len(kept) < self.min_triplets:
            chosen = set(kept)
            # An explicit keep=False is final.
            spare = [i for i in order if i not in chosen and decisions[i].keep is not False]
            chosen.update(spare[:self.min_triplets - len(kept)])
            kept = [i for i in order if i in chosen]
        return kept

    def _result(
        self, before: Subgraph, after: Subgraph, scored_triples: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        stats = {
            "relations_in": len(before.relations),
            "relations_kept": len(after.relations),
            "entities_in": len(before.entities),
            "entities_kept": len(after.entities),
        }
        logger.debug(f"Triplet filter: {stats}")
        return {"subgraph": after, "scored_triples": scored_triples, "stats": stats}


def _group_duplicates(relations: List[Relation]) -> List[List[Relation]]:
    """Group copies of the same triplet, including reversed copies."""
    groups: Dict[Tuple, List[Relation]] = {}
    for r in relations:
        head, rel, tail = canonical_triplet(r)
        head_id, tail_id = r.head_id, r.tail_id
        if head != " ".join(r.head_text.split()):  # reversed copy
            head_id, tail_id = tail_id, head_id
        groups.setdefault((head_id or head, rel, tail_id or tail), []).append(r)
    return list(groups.values())


def _endpoints(relations: List[Relation]) -> Tuple[Set[str], Set[str]]:
    """Return (ids, lowercased labels) of relation endpoints.

    Labels are only used for endpoints without an ID.
    """
    ids: Set[str] = set()
    labels: Set[str] = set()
    for r in relations:
        for eid, text in ((r.head_id, r.head_text), (r.tail_id, r.tail_text)):
            if eid:
                ids.add(eid)
            else:
                labels.add(text.strip().lower())
    return ids, labels


def _drop_unsupported_chunks(
    chunks: List[Chunk], relations: List[Relation]
) -> List[Chunk]:
    """Drop chunks fetched only as the source of relations that were removed."""
    supported = {cid for r in relations for cid in r.chunk_id}
    return [c for c in chunks if not is_relation_chunk(c) or c.id in supported]


def _prune_orphaned(
    entities: List[Entity],
    before: List[Relation],
    after: List[Relation],
    mentions: List[Any],
) -> List[Entity]:
    """Drop entities that lost all their relations, except query entities."""
    def touched(entity: Entity, endpoints: Tuple[Set[str], Set[str]]) -> bool:
        ids, labels = endpoints
        return entity.id in ids or entity.canonical_name in labels

    protected: Set[str] = set()
    for mention in mentions:
        linked = get_field(mention, "linked_entity_id")
        if linked:
            protected.add(linked)
            continue
        text = (get_field(mention, "text") or "").strip().lower()
        if not text:
            continue
        # Mirror the stores' label lookup: exact match, then prefix match.
        matched = [e.id for e in entities if e.canonical_name == text]
        if not matched:
            matched = [e.id for e in entities if e.canonical_name.startswith(text)]
        protected.update(matched)

    had, has = _endpoints(before), _endpoints(after)
    return [
        e for e in entities
        if e.id in protected or touched(e, has) or not touched(e, had)
    ]


@query_registry.register("triplet_filter")
def create_triplet_filter_processor(config_dict: dict, pipeline=None):
    return TripletFilterProcessor(config_dict, pipeline)
