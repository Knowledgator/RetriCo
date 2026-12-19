"""Tests for HydraDB graph store (mocked Bolt driver)."""

import hashlib
import pytest
from unittest.mock import MagicMock, patch

from retrico.models.document import Chunk, Document
from retrico.models.entity import Entity, EntityMention
from retrico.models.relation import Relation
from retrico.store.graph.hydradb_store import HydraDBGraphStore, hydradb_vertex_id


FORBIDDEN_CYPHER = (
    " IN ",
    " IS NULL",
    "CONTAINS",
    "RETURN *",
    "CREATE INDEX",
    "ENDS WITH",
    "APOC",
)


def _queries(mock_session):
    return [call[0][0] for call in mock_session.run.call_args_list]


def _assert_hydradb_cypher(query: str):
    upper = query.upper()
    for token in FORBIDDEN_CYPHER:
        assert token not in upper, f"{token!r} found in query: {query}"
    assert "RETURN *" not in upper
    # Lone MERGE/CREATE of a node without UNWIND is rejected by HydraDB.
    stripped = " ".join(query.split())
    if stripped.startswith("MERGE (") or stripped.startswith("CREATE ("):
        assert "-[" in stripped or "]->" in stripped, (
            f"edgeless node write must use UNWIND MERGE: {query}"
        )


def _assert_all_queries(mock_session):
    assert mock_session.run.called
    mock_session.begin_transaction.assert_not_called()
    mock_session.execute_write.assert_not_called()
    mock_session.execute_read.assert_not_called()
    for query in _queries(mock_session):
        _assert_hydradb_cypher(query)


def _record(data):
    rec = MagicMock()
    rec.data.return_value = data
    return rec


def _result(rows):
    result = MagicMock()
    result.__iter__ = MagicMock(return_value=iter([_record(r) for r in rows]))
    return result


@pytest.fixture
def mock_hydradb_store():
    store = HydraDBGraphStore(uri="bolt://localhost:7687")

    mock_session = MagicMock()
    mock_session.run.return_value = _result([])
    mock_session.__enter__ = MagicMock(return_value=mock_session)
    mock_session.__exit__ = MagicMock(return_value=False)

    mock_driver = MagicMock()
    mock_driver.session.return_value = mock_session
    store._driver = mock_driver
    yield store, mock_session, mock_driver


class TestHydraDBVertexIds:
    def test_deterministic_non_negative_60_bit(self):
        a = hydradb_vertex_id("entity", "e1")
        b = hydradb_vertex_id("entity", "e1")
        c = hydradb_vertex_id("chunk", "e1")
        assert a == b
        assert a != c
        assert a >= 0
        assert a < 2**60
        digest = hashlib.sha256(b"entity:e1").hexdigest()
        assert a == int(digest[:15], 16)

    def test_round_trip_string_id_on_read(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        mock_session.run.return_value = _result([{
            "uid": "entity-abc",
            "label": "Einstein",
            "entity_type": "person",
            "properties": "{}",
            "embedding": None,
        }])
        entity = store.get_entity_by_id("entity-abc")
        assert entity["id"] == "entity-abc"
        params = mock_session.run.call_args[0][1]
        assert params["id"] == hydradb_vertex_id("entity", "entity-abc")
        assert params["id"] >= 0


class TestHydraDBDefaults:
    def test_default_params(self):
        store = HydraDBGraphStore()
        assert store.uri == "bolt://localhost:7687"
        assert store.user == ""
        assert store.password == ""
        assert store.database == "default"
        assert store._driver is None

    def test_is_base_store_not_neo4j_subclass(self):
        from retrico.store.graph.base import BaseGraphStore
        from retrico.store.graph.neo4j_store import Neo4jGraphStore
        assert issubclass(HydraDBGraphStore, BaseGraphStore)
        assert not issubclass(HydraDBGraphStore, Neo4jGraphStore)

    def test_driver_uses_password_auth(self):
        with patch("retrico.store.graph.hydradb_store.GraphDatabase") as gdb:
            gdb.driver.return_value = MagicMock()
            store = HydraDBGraphStore(user="", password="token-value")
            _ = store.driver
            gdb.driver.assert_called_once_with(
                "bolt://localhost:7687", auth=("", "token-value"),
            )

    def test_driver_no_auth_when_password_empty(self):
        with patch("retrico.store.graph.hydradb_store.GraphDatabase") as gdb:
            gdb.driver.return_value = MagicMock()
            store = HydraDBGraphStore()
            _ = store.driver
            gdb.driver.assert_called_once_with("bolt://localhost:7687", auth=None)


class TestHydraDBSetup:
    def test_setup_indexes_is_noop(self, mock_hydradb_store, caplog):
        import logging
        store, mock_session, _ = mock_hydradb_store
        with caplog.at_level(logging.INFO, logger="retrico.store.graph.hydradb_store"):
            store.setup_indexes()
        mock_session.run.assert_not_called()
        assert "schema indexes" in caplog.text.lower() or "no-op" in caplog.text.lower()

    def test_close(self, mock_hydradb_store):
        store, _, mock_driver = mock_hydradb_store
        store.close()
        mock_driver.close.assert_called_once()
        assert store._driver is None

    def test_session_uses_database_and_autocommit_run(self, mock_hydradb_store):
        store, mock_session, mock_driver = mock_hydradb_store
        store.write_document(Document(id="d1", source="a.txt"))
        mock_driver.session.assert_called_with(database="default")
        mock_session.run.assert_called()
        mock_session.begin_transaction.assert_not_called()


class TestHydraDBWrites:
    def test_write_document_uses_unwind_merge(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_document(Document(id="d1", source="paper.txt", metadata={"k": "v"}))
        query = mock_session.run.call_args[0][0]
        params = mock_session.run.call_args[0][1]
        assert "UNWIND $rows AS row" in query
        assert "MERGE (n {id: row.id})" in query
        assert "SET n:Document" in query
        row = params["rows"][0]
        assert row["id"] == hydradb_vertex_id("document", "d1")
        assert row["uid"] == "d1"
        assert row["source"] == "paper.txt"
        _assert_all_queries(mock_session)

    def test_write_chunk_uses_unwind_merge(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_chunk(Chunk(id="c1", document_id="d1", text="hello", index=0))
        query = mock_session.run.call_args[0][0]
        params = mock_session.run.call_args[0][1]
        assert "UNWIND $rows AS row" in query
        assert "SET n:Chunk" in query
        assert params["rows"][0]["uid"] == "c1"
        assert params["rows"][0]["document_id"] == "d1"
        _assert_all_queries(mock_session)

    def test_write_entity_uses_unwind_merge(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_entity(Entity(id="e1", label="Einstein", entity_type="person"))
        query = mock_session.run.call_args[0][0]
        params = mock_session.run.call_args[0][1]
        assert "UNWIND $rows AS row" in query
        assert "SET n:Entity" in query
        assert params["rows"][0]["uid"] == "e1"
        assert params["rows"][0]["label"] == "Einstein"
        _assert_all_queries(mock_session)

    def test_write_chunk_document_link(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_chunk_document_link("c1", "d1")
        query = mock_session.run.call_args[0][0]
        params = mock_session.run.call_args[0][1]
        assert "PART_OF" in query
        assert "->" in query
        assert params["chunk_id"] == hydradb_vertex_id("chunk", "c1")
        assert params["document_id"] == hydradb_vertex_id("document", "d1")
        _assert_all_queries(mock_session)

    def test_write_mention_link(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        mention = EntityMention(text="Einstein", label="person", start=0, end=8, score=0.9)
        store.write_mention_link("e1", "c1", mention)
        queries = _queries(mock_session)
        assert any("MENTIONED_IN" in q and "MERGE" in q for q in queries)
        assert any("SET r.start" in q for q in queries)
        _assert_all_queries(mock_session)

    def test_write_relation_sanitizes_type_and_merges(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        rel = Relation(
            id="r1", head_text="Einstein", tail_text="Ulm",
            relation_type="born in", score=0.8, chunk_id=["c1"],
        )
        store.write_relation(rel, "e1", "e2")
        queries = "\n".join(_queries(mock_session))
        assert "BORN_IN" in queries
        assert "MERGE" in queries
        _assert_all_queries(mock_session)

    def test_write_community(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_community("com1", level=0, title="Science", summary="...")
        query = mock_session.run.call_args[0][0]
        assert "UNWIND $rows AS row" in query
        assert "SET n:Community" in query
        _assert_all_queries(mock_session)

    def test_write_community_membership(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_community_membership("e1", "com1", level=0)
        queries = "\n".join(_queries(mock_session))
        assert "MEMBER_OF" in queries
        _assert_all_queries(mock_session)


class TestHydraDBReads:
    def test_get_all_entities_returns_string_ids(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        mock_session.run.return_value = _result([{
            "uid": "e1", "label": "Einstein", "entity_type": "person",
            "properties": "{}", "embedding": None,
        }])
        entities = store.get_all_entities()
        assert entities[0]["id"] == "e1"
        query = mock_session.run.call_args[0][0]
        assert "RETURN" in query
        assert "e.uid AS uid" in query
        _assert_all_queries(mock_session)

    def test_get_entity_by_label_filters_in_python(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        mock_session.run.return_value = _result([
            {"uid": "e1", "label": "Einstein", "entity_type": "person",
             "properties": "{}", "embedding": None},
            {"uid": "e2", "label": "Curie", "entity_type": "person",
             "properties": "{}", "embedding": None},
        ])
        found = store.get_entity_by_label("einstein")
        assert found["id"] == "e1"
        _assert_all_queries(mock_session)

    def test_get_chunk_by_id(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        mock_session.run.return_value = _result([{
            "uid": "c1", "document_id": "d1", "text": "hello",
            "index": 0, "start_char": 0, "end_char": 5, "embedding": None,
        }])
        chunk = store.get_chunk_by_id("c1")
        assert chunk["id"] == "c1"
        assert chunk["text"] == "hello"
        _assert_all_queries(mock_session)

    def test_get_chunks_by_ids_uses_unwind(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        mock_session.run.return_value = _result([{
            "uid": "c1", "document_id": "d1", "text": "hello",
            "index": 0, "start_char": 0, "end_char": 5, "embedding": None,
        }])
        chunks = store.get_chunks_by_ids(["c1", "c1"])
        assert len(chunks) == 1
        query = mock_session.run.call_args[0][0]
        params = mock_session.run.call_args[0][1]
        assert "UNWIND $ids AS vid" in query
        assert params["ids"] == [hydradb_vertex_id("chunk", "c1")]
        _assert_all_queries(mock_session)

    def test_get_chunks_by_ids_empty(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        assert store.get_chunks_by_ids([]) == []
        mock_session.run.assert_not_called()

    def test_get_entities_for_chunk(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.get_entities_for_chunk("c1")
        query = mock_session.run.call_args[0][0]
        assert "MENTIONED_IN" in query
        _assert_all_queries(mock_session)

    def test_get_chunks_for_entity(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.get_chunks_for_entity("e1")
        query = mock_session.run.call_args[0][0]
        assert "MENTIONED_IN" in query
        _assert_all_queries(mock_session)

    def test_get_community_members(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        assert store.get_community_members("com1") == []
        _assert_all_queries(mock_session)

    def test_get_all_communities(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        assert store.get_all_communities() == []
        query = mock_session.run.call_args[0][0]
        assert "Community" in query
        _assert_all_queries(mock_session)

    def test_neighbors_subgraph_and_relations_run(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store._rel_types = {"BORN_IN"}
        mock_session.run.return_value = _result([{
            "uid": "e1", "label": "Einstein", "entity_type": "person",
            "properties": "{}", "embedding": None,
        }])
        store.get_entity_neighbors("e1", max_hops=1)
        store.get_entity_relations("e1")
        store.get_subgraph(["e1"], max_hops=1)
        _assert_all_queries(mock_session)
        for query in _queries(mock_session):
            assert "-[" not in query or "]->" in query or "]-" in query or "<-[" in query


class TestHydraDBUnsupported:
    def test_fulltext_search_raises(self, mock_hydradb_store):
        store, _, _ = mock_hydradb_store
        with pytest.raises(NotImplementedError, match="fulltext"):
            store.fulltext_search_chunks("einstein")

    def test_detect_communities_python_fallback(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store._rel_types = set()
        mock_session.run.return_value = _result([{
            "uid": "e1", "label": "Einstein", "entity_type": "person",
            "properties": "{}", "embedding": None,
        }])
        mapping = store.detect_communities()
        assert mapping["e1"] == "0"


class TestHydraDBMutations:
    def test_clear_all_deletes_by_label(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.clear_all()
        queries = _queries(mock_session)
        assert any("DETACH DELETE" in q and "Entity" in q for q in queries)
        assert any("Chunk" in q for q in queries)
        _assert_all_queries(mock_session)

    def test_delete_entity_missing(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        assert store.delete_entity("missing") is False

    def test_delete_chunk_missing(self, mock_hydradb_store):
        store, _, _ = mock_hydradb_store
        assert store.delete_chunk("missing") is False

    def test_add_entity_returns_id(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        eid = store.add_entity("Einstein", "person", id="e1")
        assert eid == "e1"
        _assert_all_queries(mock_session)

    def test_update_entity_missing(self, mock_hydradb_store):
        store, _, _ = mock_hydradb_store
        assert store.update_entity("missing", label="x") is False

    def test_add_relation_requires_entities(self, mock_hydradb_store):
        store, _, _ = mock_hydradb_store
        with pytest.raises(ValueError, match="does not exist"):
            store.add_relation("e1", "e2", "knows")

    def test_null_byte_sanitization(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.write_entity(Entity(id="e1", label="Ein\x00stein", entity_type="person"))
        params = mock_session.run.call_args[0][1]
        assert params["rows"][0]["label"] == "Einstein"
        assert "\x00" not in params["rows"][0]["label"]

    def test_run_cypher(self, mock_hydradb_store):
        store, mock_session, _ = mock_hydradb_store
        store.run_cypher("MATCH (e:Entity {id: $id}) RETURN e.uid AS uid", {"id": 1})
        mock_session.run.assert_called()


class TestCreateStoreHydraDB:
    def test_create_store_hydradb(self):
        from retrico.store import create_store
        store = create_store({
            "store_type": "hydradb",
            "hydradb_uri": "bolt://myhost:7687",
            "hydradb_user": "neo4j",
            "hydradb_password": "token",
            "hydradb_database": "default",
        })
        assert isinstance(store, HydraDBGraphStore)
        assert store.uri == "bolt://myhost:7687"
        assert store.user == "neo4j"
        assert store.password == "token"
        assert store.database == "default"

    def test_create_store_hydradb_defaults(self):
        from retrico.store import create_store
        store = create_store({"store_type": "hydradb"})
        assert store.uri == "bolt://localhost:7687"
        assert store.user == ""
        assert store.password == ""
        assert store.database == "default"

    def test_registry_lists_hydradb(self):
        from retrico.store.graph import graph_store_registry
        assert "hydradb" in graph_store_registry
