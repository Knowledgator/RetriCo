"""HydraDB graph store for knowledge graph persistence.

HydraDB speaks Neo4j Bolt and an OpenCypher subset. This store uses the
existing ``neo4j`` driver and stays inside that subset: integer vertex ids,
``UNWIND`` upserts for edgeless nodes, directed typed edges, auto-commit
``session.run``, and no schema indexes.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import ast
import hashlib
import json
import logging
import uuid

from neo4j import GraphDatabase

from .base import BaseGraphStore
from .neo4j_store import _sanitize_label
from ...models.document import Chunk, Document
from ...models.entity import Entity, EntityMention
from ...models.relation import Relation

logger = logging.getLogger(__name__)

# HydraDB rejects UNWIND batches larger than 1024 rows.
_BATCH_SIZE = 1024

_META_KIND = "meta"
_META_ID = "rel_types"
_META_LABEL = "RetriCoMeta"

_ENTITY_RETURN = (
    "e.uid AS uid, e.label AS label, e.entity_type AS entity_type, "
    "e.properties AS properties, e.embedding AS embedding"
)
_CHUNK_RETURN = (
    "c.uid AS uid, c.document_id AS document_id, c.text AS text, "
    "c.index AS index, c.start_char AS start_char, c.end_char AS end_char, "
    "c.embedding AS embedding"
)
_COMMUNITY_RETURN = (
    "co.uid AS uid, co.level AS level, co.title AS title, "
    "co.summary AS summary, co.embedding AS embedding"
)


def hydradb_vertex_id(kind: str, retrico_id: str) -> int:
    """Map a RetriCo string id to a non-negative HydraDB vertex id.

    HydraDB node ids are caller-supplied non-negative 64-bit integers.
    The mapping hashes ``"{kind}:{retrico_id}"`` with SHA-256 and keeps
    the first 60 bits so the value always fits a signed 64-bit integer.
    """
    digest = hashlib.sha256(f"{kind}:{retrico_id}".encode("utf-8")).hexdigest()
    return int(digest[:15], 16)


class HydraDBGraphStore(BaseGraphStore):
    """CRUD operations for a knowledge graph in HydraDB.

    Schema::

        (:Entity {id, uid, label, entity_type, properties})
        (:Chunk {id, uid, document_id, text, index, start_char, end_char})
        (:Document {id, uid, source, metadata})

        (entity)-[:MENTIONED_IN {start, end, score, text}]->(chunk)
        (entity)-[:REL_TYPE {score, chunk_id, id}]->(entity)
        (chunk)-[:PART_OF]->(document)

    ``id`` is the HydraDB integer vertex key. ``uid`` stores RetriCo's
    original string id and is what every read returns as ``id``.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "",
        password: str = "",
        database: str = "default",
    ):
        self.uri = uri
        self.user = user
        self.password = password
        self.database = database
        self._driver = None
        self._rel_types: Optional[set] = None

    @property
    def driver(self):
        if self._driver is None:
            if self.password:
                auth = (self.user, self.password)
            else:
                auth = None
            self._driver = GraphDatabase.driver(self.uri, auth=auth)
        return self._driver

    def close(self):
        if self._driver:
            self._driver.close()
            self._driver = None

    def _run(self, query: str, parameters: dict = None) -> list:
        params = self._sanitize_params(parameters or {})
        with self.driver.session(database=self.database) as session:
            result = session.run(query, params)
            return [record.data() for record in result]

    @staticmethod
    def _sanitize_params(params: dict) -> dict:
        """Remove null bytes from string parameters (issue #7 fix)."""
        return {
            key: HydraDBGraphStore._sanitize_value(value)
            for key, value in params.items()
        }

    @staticmethod
    def _sanitize_value(value: Any) -> Any:
        if isinstance(value, str):
            return value.replace("\x00", "")
        if isinstance(value, dict):
            return {
                k: HydraDBGraphStore._sanitize_value(v) for k, v in value.items()
            }
        if isinstance(value, list):
            return [HydraDBGraphStore._sanitize_value(v) for v in value]
        return value

    def run_cypher(self, query: str, params: dict = None) -> list:
        """Execute a raw Cypher query and return results."""
        return self._run(query, params)

    # -- Setup ---------------------------------------------------------------

    def setup_indexes(self):
        """HydraDB does not use schema indexes."""
        logger.info("HydraDB does not use schema indexes; setup_indexes is a no-op.")

    # -- ID helpers ----------------------------------------------------------

    @staticmethod
    def _vid(kind: str, retrico_id: str) -> int:
        return hydradb_vertex_id(kind, retrico_id)

    @staticmethod
    def _public_node(record: Dict[str, Any]) -> Dict[str, Any]:
        """Return a node dict whose ``id`` is RetriCo's original string id."""
        node = dict(record)
        uid = node.pop("uid", None)
        if uid is not None:
            node["id"] = uid
        if node.get("embedding") is None:
            node.pop("embedding", None)
        return node

    @staticmethod
    def _encode_list(value: Any) -> str:
        if value is None:
            return "[]"
        if isinstance(value, str):
            return value
        return json.dumps(list(value))

    @staticmethod
    def _decode_chunk_id(value: Any) -> List[str]:
        if value is None or value == "":
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, list):
                    return parsed
            except (ValueError, TypeError):
                pass
            return [value]
        return []

    def _upsert_nodes(self, label: str, rows: Sequence[Dict[str, Any]], set_props: Sequence[str]):
        """Write edgeless nodes with the HydraDB UNWIND MERGE form."""
        if not rows:
            return
        assignments = ", ".join(f"n.{prop} = row.{prop}" for prop in set_props)
        query = (
            f"UNWIND $rows AS row MERGE (n {{id: row.id}}) "
            f"SET n:{label}, n.uid = row.uid"
        )
        if assignments:
            query = f"{query}, {assignments}"
        for i in range(0, len(rows), _BATCH_SIZE):
            self._run(query, {"rows": list(rows[i:i + _BATCH_SIZE])})

    # -- Relationship type catalog -------------------------------------------

    def _meta_vid(self) -> int:
        return self._vid(_META_KIND, _META_ID)

    def _load_rel_types(self) -> set:
        if self._rel_types is not None:
            return self._rel_types
        records = self._run(
            f"MATCH (n:{_META_LABEL} {{id: $id}}) RETURN n.rel_types AS rel_types",
            {"id": self._meta_vid()},
        )
        types: set = set()
        if records:
            raw = records[0].get("rel_types") or ""
            if isinstance(raw, str) and raw:
                types = {part for part in raw.split(",") if part}
        self._rel_types = types
        return types

    def _remember_rel_type(self, rel_type: str) -> None:
        types = self._load_rel_types()
        if rel_type in types:
            return
        types.add(rel_type)
        self._rel_types = types
        self._upsert_nodes(
            _META_LABEL,
            [{
                "id": self._meta_vid(),
                "uid": _META_ID,
                "rel_types": ",".join(sorted(types)),
            }],
            ["rel_types"],
        )

    def _entity_rel_types(self) -> List[str]:
        return sorted(self._load_rel_types())

    # -- Documents -----------------------------------------------------------

    def write_document(self, doc: Document):
        self._upsert_nodes(
            "Document",
            [{
                "id": self._vid("document", doc.id),
                "uid": doc.id,
                "source": doc.source,
                "metadata": str(doc.metadata),
            }],
            ["source", "metadata"],
        )

    # -- Chunks --------------------------------------------------------------

    def write_chunk(self, chunk: Chunk):
        self._upsert_nodes(
            "Chunk",
            [{
                "id": self._vid("chunk", chunk.id),
                "uid": chunk.id,
                "document_id": chunk.document_id,
                "text": chunk.text,
                "index": chunk.index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
            }],
            ["document_id", "text", "index", "start_char", "end_char"],
        )

    def write_chunk_document_link(self, chunk_id: str, document_id: str):
        self._run(
            """
            MATCH (c:Chunk {id: $chunk_id})
            MATCH (d:Document {id: $document_id})
            MERGE (c)-[:PART_OF]->(d)
            """,
            {
                "chunk_id": self._vid("chunk", chunk_id),
                "document_id": self._vid("document", document_id),
            },
        )

    # -- Entities ------------------------------------------------------------

    def write_entity(self, entity: Entity):
        self._upsert_nodes(
            "Entity",
            [{
                "id": self._vid("entity", entity.id),
                "uid": entity.id,
                "label": entity.label,
                "entity_type": entity.entity_type,
                "properties": str(entity.properties),
            }],
            ["label", "entity_type", "properties"],
        )

    def write_mention_link(self, entity_id: str, chunk_id: str, mention: EntityMention):
        params = {
            "entity_id": self._vid("entity", entity_id),
            "chunk_id": self._vid("chunk", chunk_id),
            "start": mention.start,
            "end": mention.end,
            "score": mention.score,
            "text": mention.text,
        }
        self._run(
            """
            MATCH (e:Entity {id: $entity_id})
            MATCH (c:Chunk {id: $chunk_id})
            MERGE (e)-[:MENTIONED_IN]->(c)
            """,
            params,
        )
        self._run(
            """
            MATCH (e:Entity {id: $entity_id})-[r:MENTIONED_IN]->(c:Chunk {id: $chunk_id})
            SET r.start = $start, r.end = $end, r.score = $score, r.text = $text
            """,
            params,
        )

    # -- Relations -----------------------------------------------------------

    def write_relation(self, relation: Relation, head_entity_id: str, tail_entity_id: str):
        rel_type = _sanitize_label(relation.relation_type)
        self._remember_rel_type(rel_type)
        params: Dict[str, Any] = {
            "head_id": self._vid("entity", head_entity_id),
            "tail_id": self._vid("entity", tail_entity_id),
            "score": relation.score,
            "chunk_id": self._encode_list(relation.chunk_id),
            "id": relation.id,
        }
        self._run(
            f"""
            MATCH (h:Entity {{id: $head_id}})
            MATCH (t:Entity {{id: $tail_id}})
            MERGE (h)-[:`{rel_type}`]->(t)
            """,
            params,
        )
        set_parts = ["r.score = $score", "r.chunk_id = $chunk_id", "r.id = $id"]
        if relation.start_date is not None:
            set_parts.append("r.start_date = $start_date")
            params["start_date"] = relation.start_date
        if relation.end_date is not None:
            set_parts.append("r.end_date = $end_date")
            params["end_date"] = relation.end_date
        if relation.properties:
            set_parts.append("r.properties = $properties")
            params["properties"] = str(relation.properties)
        self._run(
            f"""
            MATCH (h:Entity {{id: $head_id}})-[r:`{rel_type}`]->(t:Entity {{id: $tail_id}})
            SET {', '.join(set_parts)}
            """,
            params,
        )

    # -- Reads ---------------------------------------------------------------

    def get_entity_by_id(self, entity_id: str) -> Optional[Dict[str, Any]]:
        records = self._run(
            f"MATCH (e:Entity {{id: $id}}) RETURN {_ENTITY_RETURN}",
            {"id": self._vid("entity", entity_id)},
        )
        if records:
            return self._public_node(records[0])
        return None

    def get_all_entities(self) -> List[Dict[str, Any]]:
        records = self._run(f"MATCH (e:Entity) RETURN {_ENTITY_RETURN}")
        return [self._public_node(r) for r in records]

    def get_entity_by_label(self, label: str) -> Optional[Dict[str, Any]]:
        target = label.strip().lower()
        prefix_hit = None
        for entity in self.get_all_entities():
            entity_label = str(entity.get("label") or "")
            if entity_label.lower() == target:
                return entity
            if prefix_hit is None and entity_label.startswith(label):
                prefix_hit = entity
        return prefix_hit

    def _one_hop_neighbors(self, vertex_id: int) -> List[Tuple[int, str]]:
        found: List[Tuple[int, str]] = []
        seen = set()
        for rel_type in self._entity_rel_types():
            outgoing = self._run(
                f"""
                MATCH (e:Entity {{id: $id}})-[:`{rel_type}`]->(neighbor:Entity)
                RETURN neighbor.id AS vid, neighbor.uid AS uid
                """,
                {"id": vertex_id},
            )
            incoming = self._run(
                f"""
                MATCH (e:Entity {{id: $id}})<-[:`{rel_type}`]-(neighbor:Entity)
                RETURN neighbor.id AS vid, neighbor.uid AS uid
                """,
                {"id": vertex_id},
            )
            for rec in outgoing + incoming:
                vid = rec.get("vid")
                uid = rec.get("uid")
                if vid is None or vid in seen:
                    continue
                seen.add(vid)
                found.append((vid, uid))
        return found

    def get_entity_neighbors(self, entity_id: str, max_hops: int = 1) -> List[Dict[str, Any]]:
        start = self._vid("entity", entity_id)
        hops = max(1, int(max_hops))
        frontier = {start}
        visited = {start}
        neighbor_ids: List[str] = []
        seen_uids = set()
        for _ in range(hops):
            next_frontier = set()
            for vid in frontier:
                for nvid, uid in self._one_hop_neighbors(vid):
                    if nvid in visited:
                        continue
                    visited.add(nvid)
                    next_frontier.add(nvid)
                    if uid and uid not in seen_uids:
                        seen_uids.add(uid)
                        neighbor_ids.append(uid)
            frontier = next_frontier
            if not frontier:
                break
        results = []
        for uid in neighbor_ids:
            entity = self.get_entity_by_id(uid)
            if entity is not None:
                results.append(entity)
        return results

    def _relation_active(
        self,
        rec: Dict[str, Any],
        active_after: Optional[str],
        active_before: Optional[str],
    ) -> bool:
        end_date = rec.get("end_date")
        start_date = rec.get("start_date")
        if active_after and end_date is not None and end_date < active_after:
            return False
        if active_before and start_date is not None and start_date > active_before:
            return False
        return True

    def _normalize_relation_record(self, rec: Dict[str, Any], rel_type: str, target_id: str, target_label: str) -> Dict[str, Any]:
        return {
            "relation_type": rel_type,
            "score": rec.get("score"),
            "target_id": target_id,
            "target_label": target_label,
            "chunk_id": self._decode_chunk_id(rec.get("chunk_id")),
            "start_date": rec.get("start_date"),
            "end_date": rec.get("end_date"),
        }

    def get_entity_relations(
        self, entity_id: str, *, active_after: Optional[str] = None, active_before: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        vid = self._vid("entity", entity_id)
        results: List[Dict[str, Any]] = []
        for rel_type in self._entity_rel_types():
            outgoing = self._run(
                f"""
                MATCH (e:Entity {{id: $id}})-[r:`{rel_type}`]->(t:Entity)
                RETURN r.score AS score, r.chunk_id AS chunk_id,
                       r.start_date AS start_date, r.end_date AS end_date,
                       t.uid AS target_id, t.label AS target_label
                """,
                {"id": vid},
            )
            incoming = self._run(
                f"""
                MATCH (s:Entity)-[r:`{rel_type}`]->(e:Entity {{id: $id}})
                RETURN r.score AS score, r.chunk_id AS chunk_id,
                       r.start_date AS start_date, r.end_date AS end_date,
                       s.uid AS target_id, s.label AS target_label
                """,
                {"id": vid},
            )
            for rec in outgoing + incoming:
                if not self._relation_active(rec, active_after, active_before):
                    continue
                results.append(self._normalize_relation_record(
                    rec, rel_type, rec.get("target_id"), rec.get("target_label"),
                ))
        return results

    def get_chunks_for_entity(self, entity_id: str) -> List[Dict[str, Any]]:
        records = self._run(
            f"""
            MATCH (e:Entity {{id: $id}})-[:MENTIONED_IN]->(c:Chunk)
            RETURN {_CHUNK_RETURN}
            """,
            {"id": self._vid("entity", entity_id)},
        )
        return [self._public_node(r) for r in records]

    def _relations_among(self, uids: Iterable[str]) -> List[Dict[str, Any]]:
        uid_set = set(uids)
        relations: List[Dict[str, Any]] = []
        seen = set()
        for uid in uid_set:
            vid = self._vid("entity", uid)
            for rel_type in self._entity_rel_types():
                records = self._run(
                    f"""
                    MATCH (a:Entity {{id: $id}})-[r:`{rel_type}`]->(b:Entity)
                    RETURN a.uid AS head, b.uid AS tail, r.score AS score,
                           r.chunk_id AS chunk_id, r.start_date AS start_date,
                           r.end_date AS end_date, r.id AS id
                    """,
                    {"id": vid},
                )
                for rec in records:
                    tail = rec.get("tail")
                    if tail not in uid_set:
                        continue
                    key = (rec.get("head"), tail, rel_type, rec.get("id"))
                    if key in seen:
                        continue
                    seen.add(key)
                    relations.append({
                        "head": rec.get("head"),
                        "tail": tail,
                        "type": rel_type,
                        "score": rec.get("score"),
                        "chunk_id": self._decode_chunk_id(rec.get("chunk_id")),
                        "start_date": rec.get("start_date"),
                        "end_date": rec.get("end_date"),
                    })
        return relations

    def get_subgraph(
        self, entity_ids: List[str], max_hops: int = 1,
        *, active_after: Optional[str] = None, active_before: Optional[str] = None,
    ) -> Dict[str, Any]:
        entities: Dict[str, Dict[str, Any]] = {}
        frontier: List[str] = []
        for eid in entity_ids:
            entity = self.get_entity_by_id(eid)
            if entity is None:
                continue
            entities[eid] = entity
            frontier.append(eid)

        hops = max(0, int(max_hops))
        for _ in range(hops):
            next_frontier: List[str] = []
            for eid in frontier:
                for neighbor in self.get_entity_neighbors(eid, max_hops=1):
                    nid = neighbor.get("id")
                    if nid and nid not in entities:
                        entities[nid] = neighbor
                        next_frontier.append(nid)
            frontier = next_frontier
            if not frontier:
                break

        relations = []
        for rel in self._relations_among(entities.keys()):
            if self._relation_active(rel, active_after, active_before):
                relations.append(rel)
        return {"entities": list(entities.values()), "relations": relations}

    # -- Chunk lookups -------------------------------------------------------

    def get_entities_for_chunk(self, chunk_id: str) -> list:
        records = self._run(
            f"""
            MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk {{id: $id}})
            RETURN {_ENTITY_RETURN}
            """,
            {"id": self._vid("chunk", chunk_id)},
        )
        return [self._public_node(r) for r in records]

    def get_chunk_by_id(self, chunk_id: str):
        records = self._run(
            f"MATCH (c:Chunk {{id: $id}}) RETURN {_CHUNK_RETURN}",
            {"id": self._vid("chunk", chunk_id)},
        )
        if records:
            return self._public_node(records[0])
        return None

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        if not chunk_ids:
            return []
        results = []
        seen = set()
        unique_ids = []
        for cid in chunk_ids:
            if cid in seen:
                continue
            seen.add(cid)
            unique_ids.append(cid)
        vids = [self._vid("chunk", cid) for cid in unique_ids]
        for i in range(0, len(vids), _BATCH_SIZE):
            records = self._run(
                f"""
                UNWIND $ids AS vid
                MATCH (c:Chunk {{id: vid}})
                RETURN {_CHUNK_RETURN}
                """,
                {"ids": vids[i:i + _BATCH_SIZE]},
            )
            results.extend(self._public_node(r) for r in records)
        return results

    def fulltext_search_chunks(self, query: str, top_k: int = 10, index_name: str = "chunk_text_idx"):
        raise NotImplementedError(
            "HydraDB has no native fulltext index. Use RetriCo's relational "
            "store keyword search (search_source='relational') or a vector store."
        )

    # -- Path queries --------------------------------------------------------

    def _adjacency(self) -> Dict[str, List[Tuple[str, Dict[str, Any]]]]:
        adj: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}
        for entity in self.get_all_entities():
            adj.setdefault(entity["id"], [])
        for rel_type in self._entity_rel_types():
            records = self._run(
                f"""
                MATCH (h:Entity)-[r:`{rel_type}`]->(t:Entity)
                RETURN h.uid AS head, t.uid AS tail, r.score AS score,
                       r.chunk_id AS chunk_id, r.start_date AS start_date,
                       r.end_date AS end_date
                """
            )
            for rec in records:
                head = rec.get("head")
                tail = rec.get("tail")
                if not head or not tail:
                    continue
                edge = {
                    "type": rel_type,
                    "score": rec.get("score"),
                    "chunk_id": self._decode_chunk_id(rec.get("chunk_id")),
                    "start_date": rec.get("start_date"),
                    "end_date": rec.get("end_date"),
                    "head": head,
                    "tail": tail,
                }
                adj.setdefault(head, []).append((tail, edge))
                adj.setdefault(tail, []).append((head, edge))
        return adj

    def get_shortest_paths(self, source_id: str, target_id: str, max_length: int = 5) -> list:
        if source_id == target_id:
            entity = self.get_entity_by_id(source_id)
            if entity is None:
                return []
            return [{"nodes": [entity], "rels": []}]

        adj = self._adjacency()
        if source_id not in adj or target_id not in adj:
            return []

        max_length = max(1, int(max_length))
        queue: List[Tuple[str, List[str], List[Dict[str, Any]]]] = [
            (source_id, [source_id], []),
        ]
        found: List[Dict[str, Any]] = []
        best_len: Optional[int] = None
        while queue:
            node, path_nodes, path_rels = queue.pop(0)
            if best_len is not None and len(path_rels) >= best_len:
                continue
            if len(path_rels) >= max_length:
                continue
            for nxt, edge in adj.get(node, []):
                if nxt in path_nodes:
                    continue
                new_nodes = path_nodes + [nxt]
                new_rels = path_rels + [edge]
                if nxt == target_id:
                    best_len = len(new_rels)
                    node_dicts = []
                    for uid in new_nodes:
                        ent = self.get_entity_by_id(uid)
                        if ent is not None:
                            node_dicts.append(ent)
                    found.append({"nodes": node_dicts, "rels": new_rels})
                else:
                    queue.append((nxt, new_nodes, new_rels))
        return found

    # -- Community CRUD ------------------------------------------------------

    def write_community(self, community_id: str, level: int, title: str, summary: str):
        self._upsert_nodes(
            "Community",
            [{
                "id": self._vid("community", community_id),
                "uid": community_id,
                "level": level,
                "title": title,
                "summary": summary,
            }],
            ["level", "title", "summary"],
        )

    def write_community_membership(self, entity_id: str, community_id: str, level: int):
        params = {
            "entity_id": self._vid("entity", entity_id),
            "community_id": self._vid("community", community_id),
            "level": level,
        }
        self._run(
            """
            MATCH (e:Entity {id: $entity_id})
            MATCH (co:Community {id: $community_id})
            MERGE (e)-[:MEMBER_OF]->(co)
            """,
            params,
        )
        self._run(
            """
            MATCH (e:Entity {id: $entity_id})-[r:MEMBER_OF]->(co:Community {id: $community_id})
            SET r.level = $level
            """,
            params,
        )

    def get_community_members(self, community_id: str) -> list:
        records = self._run(
            f"""
            MATCH (e:Entity)-[:MEMBER_OF]->(co:Community {{id: $id}})
            RETURN {_ENTITY_RETURN}
            """,
            {"id": self._vid("community", community_id)},
        )
        return [self._public_node(r) for r in records]

    def get_all_communities(self) -> list:
        records = self._run(f"MATCH (co:Community) RETURN {_COMMUNITY_RETURN}")
        return [self._public_node(r) for r in records]

    def detect_communities(self, method: str = "louvain", **params) -> dict:
        """Detect communities in Python from entity-entity edges.

        HydraDB has no GDS/MAGE equivalent. This builds an undirected graph
        from stored relations and runs NetworkX Louvain when that package is
        installed; otherwise it falls back to connected components.
        """
        entities = self.get_all_entities()
        if not entities:
            return {}

        try:
            import networkx as nx
            from networkx.algorithms.community import louvain_communities
        except ImportError:
            nx = None
            louvain_communities = None

        if method == "leiden":
            logger.warning(
                "HydraDB has no native Leiden; using a Python Louvain/components fallback."
            )

        if nx is not None and louvain_communities is not None and method in ("louvain", "leiden"):
            graph = nx.Graph()
            for entity in entities:
                graph.add_node(entity["id"])
            for rel_type in self._entity_rel_types():
                records = self._run(
                    f"MATCH (h:Entity)-[:`{rel_type}`]->(t:Entity) "
                    "RETURN h.uid AS head, t.uid AS tail"
                )
                for rec in records:
                    if rec.get("head") and rec.get("tail"):
                        graph.add_edge(rec["head"], rec["tail"])
            resolution = params.get("resolution", 1.0)
            communities = louvain_communities(graph, resolution=resolution)
            mapping: Dict[str, str] = {}
            for idx, members in enumerate(communities):
                for uid in members:
                    mapping[uid] = str(idx)
            return mapping

        # Connected components fallback.
        parent = {e["id"]: e["id"] for e in entities}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for rel_type in self._entity_rel_types():
            records = self._run(
                f"MATCH (h:Entity)-[:`{rel_type}`]->(t:Entity) "
                "RETURN h.uid AS head, t.uid AS tail"
            )
            for rec in records:
                head, tail = rec.get("head"), rec.get("tail")
                if head in parent and tail in parent:
                    union(head, tail)

        roots: Dict[str, str] = {}
        mapping = {}
        next_id = 0
        for uid in parent:
            root = find(uid)
            if root not in roots:
                roots[root] = str(next_id)
                next_id += 1
            mapping[uid] = roots[root]
        return mapping

    def write_community_hierarchy(self, child_id: str, parent_id: str):
        self._run(
            """
            MATCH (child:Community {id: $child_id})
            MATCH (parent:Community {id: $parent_id})
            MERGE (child)-[:CHILD_OF]->(parent)
            """,
            {
                "child_id": self._vid("community", child_id),
                "parent_id": self._vid("community", parent_id),
            },
        )

    def get_top_entities_by_degree(self, entity_ids=None, top_k=10):
        allowed = set(entity_ids) if entity_ids else None
        scored = []
        for entity in self.get_all_entities():
            uid = entity["id"]
            if allowed is not None and uid not in allowed:
                continue
            degree = 0
            vid = self._vid("entity", uid)
            for rel_type in self._entity_rel_types():
                out_recs = self._run(
                    f"MATCH (e:Entity {{id: $id}})-[r:`{rel_type}`]->(:Entity) "
                    "RETURN count(r) AS degree",
                    {"id": vid},
                )
                in_recs = self._run(
                    f"MATCH (e:Entity {{id: $id}})<-[r:`{rel_type}`]-(:Entity) "
                    "RETURN count(r) AS degree",
                    {"id": vid},
                )
                degree += int((out_recs[0].get("degree") if out_recs else 0) or 0)
                degree += int((in_recs[0].get("degree") if in_recs else 0) or 0)
            item = dict(entity)
            item["degree"] = degree
            scored.append(item)
        scored.sort(key=lambda row: row["degree"], reverse=True)
        return scored[:top_k]

    def update_community_embedding(self, community_id: str, embedding):
        self._run(
            "MATCH (co:Community {id: $id}) SET co.embedding = $embedding",
            {
                "id": self._vid("community", community_id),
                "embedding": self._encode_list(embedding),
            },
        )

    def update_entity_embedding(self, entity_id: str, embedding):
        self._run(
            "MATCH (e:Entity {id: $id}) SET e.embedding = $embedding",
            {
                "id": self._vid("entity", entity_id),
                "embedding": self._encode_list(embedding),
            },
        )

    def update_chunk_embedding(self, chunk_id: str, embedding):
        self._run(
            "MATCH (c:Chunk {id: $id}) SET c.embedding = $embedding",
            {
                "id": self._vid("chunk", chunk_id),
                "embedding": self._encode_list(embedding),
            },
        )

    def get_all_triples(self) -> list:
        triples = []
        for rel_type in self._entity_rel_types():
            records = self._run(
                f"""
                MATCH (h:Entity)-[:`{rel_type}`]->(t:Entity)
                RETURN h.label AS head, t.label AS tail
                """
            )
            for rec in records:
                triples.append((rec.get("head"), rel_type, rec.get("tail")))
        return triples

    def get_inter_community_edges(self, community_memberships):
        from collections import Counter
        edge_counts = Counter()
        for rel_type in self._entity_rel_types():
            records = self._run(
                f"MATCH (h:Entity)-[:`{rel_type}`]->(t:Entity) "
                "RETURN h.uid AS head_id, t.uid AS tail_id"
            )
            for rec in records:
                head_comm = community_memberships.get(rec.get("head_id"))
                tail_comm = community_memberships.get(rec.get("tail_id"))
                if head_comm and tail_comm and head_comm != tail_comm:
                    pair = tuple(sorted([head_comm, tail_comm]))
                    edge_counts[pair] += 1
        return [(a, b, w) for (a, b), w in edge_counts.items()]

    # -- Mutations -----------------------------------------------------------

    def delete_entity(self, entity_id: str) -> bool:
        if self.get_entity_by_id(entity_id) is None:
            return False
        self._run(
            "MATCH (e:Entity {id: $id}) DETACH DELETE e",
            {"id": self._vid("entity", entity_id)},
        )
        return True

    def delete_relation(self, relation_id: str) -> bool:
        deleted = 0
        for rel_type in self._entity_rel_types():
            records = self._run(
                f"""
                MATCH (:Entity)-[r:`{rel_type}`]->(:Entity)
                WHERE r.id = $id
                DELETE r
                RETURN count(r) AS cnt
                """,
                {"id": relation_id},
            )
            if records:
                deleted += int(records[0].get("cnt") or 0)
        return deleted > 0

    def delete_chunk(self, chunk_id: str) -> bool:
        if self.get_chunk_by_id(chunk_id) is None:
            return False
        self._run(
            "MATCH (c:Chunk {id: $id}) DETACH DELETE c",
            {"id": self._vid("chunk", chunk_id)},
        )
        return True

    def update_entity(
        self,
        entity_id: str,
        *,
        label: Optional[str] = None,
        entity_type: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None,
    ) -> bool:
        existing = self.get_entity_by_id(entity_id)
        if existing is None:
            return False

        set_parts = []
        params: Dict[str, Any] = {"id": self._vid("entity", entity_id)}

        if label is not None:
            set_parts.append("e.label = $label")
            params["label"] = label
        if entity_type is not None:
            set_parts.append("e.entity_type = $entity_type")
            params["entity_type"] = entity_type
        if properties is not None:
            existing_props: Dict[str, Any] = {}
            raw = existing.get("properties", "{}")
            if isinstance(raw, str):
                try:
                    existing_props = ast.literal_eval(raw)
                except (ValueError, SyntaxError):
                    existing_props = {}
            elif isinstance(raw, dict):
                existing_props = raw
            existing_props.update(properties)
            set_parts.append("e.properties = $properties")
            params["properties"] = str(existing_props)

        if not set_parts:
            return True

        self._run(
            f"MATCH (e:Entity {{id: $id}}) SET {', '.join(set_parts)}",
            params,
        )
        return True

    def add_entity(
        self,
        label: str,
        entity_type: str = "",
        *,
        properties: Optional[Dict[str, Any]] = None,
        id: Optional[str] = None,
    ) -> str:
        entity_id = id or str(uuid.uuid4())
        self.write_entity(Entity(
            id=entity_id,
            label=label,
            entity_type=entity_type,
            properties=properties or {},
        ))
        return entity_id

    def add_relation(
        self,
        head_id: str,
        tail_id: str,
        relation_type: str,
        *,
        properties: Optional[Dict[str, Any]] = None,
        id: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> str:
        if self.get_entity_by_id(head_id) is None:
            raise ValueError(f"Head entity '{head_id}' does not exist")
        if self.get_entity_by_id(tail_id) is None:
            raise ValueError(f"Tail entity '{tail_id}' does not exist")

        rel_id = id or str(uuid.uuid4())
        relation = Relation(
            id=rel_id,
            head_text="",
            tail_text="",
            relation_type=relation_type,
            properties=properties or {},
            start_date=start_date,
            end_date=end_date,
        )
        self.write_relation(relation, head_id, tail_id)
        return rel_id

    def merge_entities(self, source_id: str, target_id: str) -> bool:
        if source_id == target_id:
            return True

        source = self.get_entity_by_id(source_id)
        if source is None:
            return False
        target = self.get_entity_by_id(target_id)
        if target is None:
            return False

        src_vid = self._vid("entity", source_id)
        tgt_vid = self._vid("entity", target_id)

        mention_rows = self._run(
            """
            MATCH (s:Entity {id: $src})-[r:MENTIONED_IN]->(c:Chunk)
            RETURN c.id AS chunk_vid, c.uid AS chunk_uid, r.start AS start,
                   r.end AS end, r.score AS score, r.text AS text
            """,
            {"src": src_vid},
        )
        for rec in mention_rows:
            chunk_uid = rec.get("chunk_uid")
            if not chunk_uid:
                continue
            mention = EntityMention(
                text=rec.get("text") or "",
                label="",
                start=rec.get("start") or 0,
                end=rec.get("end") or 0,
                score=rec.get("score") or 0.0,
                chunk_id=chunk_uid,
            )
            self.write_mention_link(target_id, chunk_uid, mention)
            self._run(
                """
                MATCH (s:Entity {id: $src})-[r:MENTIONED_IN]->(c:Chunk {id: $chunk_id})
                DELETE r
                """,
                {"src": src_vid, "chunk_id": rec.get("chunk_vid")},
            )

        member_rows = self._run(
            """
            MATCH (s:Entity {id: $src})-[r:MEMBER_OF]->(co:Community)
            RETURN co.uid AS community_id, r.level AS level
            """,
            {"src": src_vid},
        )
        for rec in member_rows:
            community_id = rec.get("community_id")
            if not community_id:
                continue
            self.write_community_membership(target_id, community_id, rec.get("level") or 0)
            self._run(
                """
                MATCH (s:Entity {id: $src})-[r:MEMBER_OF]->(co:Community {id: $community_id})
                DELETE r
                """,
                {
                    "src": src_vid,
                    "community_id": self._vid("community", community_id),
                },
            )

        for rel_type in list(self._entity_rel_types()):
            out_rels = self._run(
                f"""
                MATCH (s:Entity {{id: $src}})-[r:`{rel_type}`]->(other:Entity)
                RETURN r.id AS id, r.score AS score, r.chunk_id AS chunk_id,
                       r.start_date AS start_date, r.end_date AS end_date,
                       r.properties AS properties, other.uid AS other_id
                """,
                {"src": src_vid},
            )
            for rec in out_rels:
                other = rec.get("other_id")
                if other == source_id:
                    other = target_id
                relation = Relation(
                    id=rec.get("id") or str(uuid.uuid4()),
                    head_text="",
                    tail_text="",
                    relation_type=rel_type,
                    score=rec.get("score") or 0.0,
                    chunk_id=self._decode_chunk_id(rec.get("chunk_id")),
                    start_date=rec.get("start_date"),
                    end_date=rec.get("end_date"),
                )
                self.write_relation(relation, target_id, other)
                self._run(
                    f"""
                    MATCH (s:Entity {{id: $src}})-[r:`{rel_type}`]->(other:Entity {{id: $other}})
                    DELETE r
                    """,
                    {"src": src_vid, "other": self._vid("entity", rec.get("other_id"))},
                )

            in_rels = self._run(
                f"""
                MATCH (other:Entity)-[r:`{rel_type}`]->(s:Entity {{id: $src}})
                RETURN r.id AS id, r.score AS score, r.chunk_id AS chunk_id,
                       r.start_date AS start_date, r.end_date AS end_date,
                       r.properties AS properties, other.uid AS other_id
                """,
                {"src": src_vid},
            )
            for rec in in_rels:
                other = rec.get("other_id")
                if other == source_id:
                    other = target_id
                relation = Relation(
                    id=rec.get("id") or str(uuid.uuid4()),
                    head_text="",
                    tail_text="",
                    relation_type=rel_type,
                    score=rec.get("score") or 0.0,
                    chunk_id=self._decode_chunk_id(rec.get("chunk_id")),
                    start_date=rec.get("start_date"),
                    end_date=rec.get("end_date"),
                )
                self.write_relation(relation, other, target_id)
                self._run(
                    f"""
                    MATCH (other:Entity {{id: $other}})-[r:`{rel_type}`]->(s:Entity {{id: $src}})
                    DELETE r
                    """,
                    {"src": src_vid, "other": self._vid("entity", rec.get("other_id"))},
                )

        source_props: Dict[str, Any] = {}
        raw = source.get("properties", "{}")
        if isinstance(raw, str):
            try:
                source_props = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                pass
        elif isinstance(raw, dict):
            source_props = raw

        target_props: Dict[str, Any] = {}
        raw = target.get("properties", "{}")
        if isinstance(raw, str):
            try:
                target_props = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                pass
        elif isinstance(raw, dict):
            target_props = raw

        merged = {**source_props, **target_props}
        self._run(
            "MATCH (e:Entity {id: $id}) SET e.properties = $properties",
            {"id": tgt_vid, "properties": str(merged)},
        )
        self._run(
            "MATCH (e:Entity {id: $id}) DETACH DELETE e",
            {"id": src_vid},
        )
        return True

    def clear_all(self):
        """Delete all nodes and relationships."""
        for label in ("Entity", "Chunk", "Document", "Community", _META_LABEL):
            self._run(f"MATCH (n:{label}) DETACH DELETE n")
        self._rel_types = set()
