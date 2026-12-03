"""Chunk retriever — get source text chunks for subgraph entities."""

from typing import Any, Dict, List, Optional
import logging

from ..core.base import BaseProcessor
from ..core.registry import query_registry
from ..models.document import Chunk
from ..models.graph import Subgraph
from .base_retriever import is_relation_chunk

logger = logging.getLogger(__name__)


def _to_chunk(raw: Dict[str, Any]) -> Chunk:
    return Chunk(
        id=raw.get("id", ""),
        document_id=raw.get("document_id", ""),
        text=raw.get("text", ""),
        index=raw.get("index", 0),
        start_char=raw.get("start_char", 0),
        end_char=raw.get("end_char", 0),
    )


class ChunkRetrieverProcessor(BaseProcessor):
    """Retrieve source text chunks for the entities or relations of a subgraph.

    Config keys:
        neo4j_uri: str — bolt URI (default: "bolt://localhost:7687")
        neo4j_user: str — (default: "neo4j")
        neo4j_password: str — (default: "password")
        neo4j_database: str — (default: "neo4j")
        max_chunks: int — optional limit on chunks returned (default: None, no limit)
        chunk_source: str — where chunks come from:
            "entity" (default) — all chunks mentioning the subgraph's entities
            "relation" — only chunks the subgraph's relations were extracted
            from, in relation order (best triplets first after a triplet
            filter). Falls back to "entity" if no relation has source chunks.
        chunk_entity_source: str — with entity chunks, which entities to get chunks for:
            "all" (default) — all entities in subgraph
            "head" — only head entities from scored triples
            "tail" — only tail entities from scored triples
            "both" — explicit alias for "all"
    """

    default_inputs = {"subgraph": "retriever_result.subgraph"}
    default_output = "chunk_result"

    def __init__(self, config_dict: Dict[str, Any], pipeline: Any = None):
        super().__init__(config_dict, pipeline)
        self.max_chunks: int = config_dict.get("max_chunks", 0)
        self.chunk_entity_source: str = config_dict.get("chunk_entity_source", "all")
        self.chunk_source: str = config_dict.get("chunk_source", "entity")
        if self.chunk_source not in ("entity", "relation"):
            raise ValueError(
                f"Unknown chunk_source {self.chunk_source!r}. "
                "Expected 'entity' or 'relation'."
            )
        self._store = None

    def _ensure_store(self):
        if self._store is None:
            from ..store.pool import resolve_from_pool_or_create
            self._store = resolve_from_pool_or_create(self.config_dict, "graph")

    def _select_entities(self, subgraph: Subgraph, scored_triples: Any = None):
        """Select which entities to retrieve chunks for based on chunk_entity_source."""
        if self.chunk_entity_source in ("all", "both") or not scored_triples:
            return subgraph.entities

        # Build set of labels to filter by
        target_labels = set()
        for triple in scored_triples:
            if isinstance(triple, dict):
                if self.chunk_entity_source in ("head", "both"):
                    head = triple.get("head", "")
                    if head:
                        target_labels.add(head.lower())
                if self.chunk_entity_source in ("tail", "both"):
                    tail = triple.get("tail", "")
                    if tail:
                        target_labels.add(tail.lower())

        if not target_labels:
            return subgraph.entities

        return [e for e in subgraph.entities if e.label.lower() in target_labels]

    def _entity_chunks(self, subgraph: Subgraph, scored_triples: Any) -> List[Chunk]:
        """Chunks mentioning the subgraph's entities, after any existing chunks."""
        by_id = {}
        for existing in subgraph.chunks:
            by_id.setdefault(existing.id, existing)
        for entity in self._select_entities(subgraph, scored_triples):
            for raw in self._store.get_chunks_for_entity(entity.id):
                if raw is not None and raw.get("id", "") not in by_id:
                    by_id[raw.get("id", "")] = _to_chunk(raw)
        return list(by_id.values())

    def _relation_chunks(self, subgraph: Subgraph) -> Optional[List[Chunk]]:
        """Source chunks of the subgraph's relations, in relation order.

        Chunks a retriever matched directly come first. Returns None if no
        source chunk could be found.
        """
        wanted = list(dict.fromkeys(
            cid for r in subgraph.relations for cid in r.chunk_id if cid
        ))
        existing = {}
        for chunk in subgraph.chunks:
            existing.setdefault(chunk.id, chunk)
        missing = [cid for cid in wanted if cid not in existing]
        found = dict(existing)
        if missing:
            for raw in self._store.get_chunks_by_ids(missing):
                if raw is not None:
                    found[raw.get("id", "")] = _to_chunk(raw)
        sourced = [cid for cid in wanted if cid in found]
        if not sourced:
            logger.debug("No relation source chunks found, using entity chunks")
            return None

        direct = [c for c in existing.values() if not is_relation_chunk(c)]
        derived = [c for c in existing.values() if is_relation_chunk(c)]
        ordered = {}
        for chunk in [*direct, *(found[cid] for cid in sourced), *derived]:
            ordered.setdefault(chunk.id, chunk)
        return list(ordered.values())

    def __call__(self, *, subgraph: Any, **kwargs) -> Dict[str, Any]:
        """Retrieve chunks for the subgraph.

        Args:
            subgraph: Subgraph or dict with entities/relations.
            scored_triples: Optional list of scored triple dicts (for
                chunk_entity_source filtering).

        Returns:
            {"subgraph": Subgraph} with chunks populated
        """
        self._ensure_store()

        # Accept Subgraph or dict
        if isinstance(subgraph, dict):
            subgraph = Subgraph(**subgraph)
        elif not isinstance(subgraph, Subgraph):
            subgraph = Subgraph()

        chunks = None
        if self.chunk_source == "relation":
            chunks = self._relation_chunks(subgraph)
        if chunks is None:
            chunks = self._entity_chunks(subgraph, kwargs.get("scored_triples"))

        if self.max_chunks > 0:
            chunks = chunks[:self.max_chunks]

        return {
            "subgraph": Subgraph(
                entities=subgraph.entities,
                relations=subgraph.relations,
                chunks=chunks,
            )
        }


@query_registry.register("chunk_retriever")
def create_chunk_retriever(config_dict: dict, pipeline=None):
    return ChunkRetrieverProcessor(config_dict, pipeline)
