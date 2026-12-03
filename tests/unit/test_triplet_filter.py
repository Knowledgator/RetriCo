"""Tests for triplet filtering: verbalization, backends, processor, wiring."""

import sys
import types
from unittest.mock import MagicMock, patch

import pytest
import yaml

from retrico.core.builders import RetriCoFusedSearch, RetriCoSearch
from retrico.core.factory import ProcessorFactory
from retrico.modeling import triplet_filters as tf
from retrico.modeling.rerankers import GLiClassReranker
from retrico.modeling.triplet_filters import (
    BaseTripletFilter, CrossEncoderTripletFilter, GLiClassTripletFilter,
    TextTripletFilter, TripletDecision, TripletEmbeddingFilter,
    TripletFilterContext, create_triplet_filter,
    register_triplet_filter,
)
from retrico.modeling.utils import (
    create_verbalizer, normalize_relations, split_evenly, verbalize_arrow,
    verbalize_natural,
)
from retrico.models.document import Chunk
from retrico.models.entity import Entity, EntityMention
from retrico.models.graph import Subgraph
from retrico.models.relation import Relation
from retrico.query.chunk_retriever import ChunkRetrieverProcessor
from retrico.query.fusion import SubgraphFusionProcessor
from retrico.query.keyword_retriever import KeywordRetrieverProcessor
from retrico.query.path_retriever import PathRetrieverProcessor
from retrico.query.triplet_filter import TripletFilterProcessor


def rel(h, r, t, ids=True, **kw):
    if ids:
        kw.setdefault("head_id", f"id-{h}")
        kw.setdefault("tail_id", f"id-{t}")
    return Relation(head_text=h, relation_type=r, tail_text=t, **kw)


def graph(*relations, extra=(), chunks=()):
    names = dict.fromkeys(
        [n for r in relations for n in (r.head_text, r.tail_text)] + list(extra)
    )
    return Subgraph(
        entities=[Entity(id=f"id-{n}", label=n) for n in names],
        relations=list(relations), chunks=list(chunks),
    )


class FakeFilter(TextTripletFilter):
    """Scores taken from a {relation word: score} table."""

    default_threshold = 0.5
    calls = []

    def __init__(self, *, table=None, fail=False, **kw):
        super().__init__(**kw)
        self.table, self.fail = table or {}, fail

    def score(self, context, texts):
        if self.fail:
            raise RuntimeError("boom")
        FakeFilter.calls.append((context, list(texts)))
        return [next((v for k, v in self.table.items() if k in t), 0.0) for t in texts]


class RuleFilter(BaseTripletFilter):
    def __init__(self, *, rules=None):
        self.rules = rules or {}

    def judge(self, context, relations):
        return [TripletDecision(**self.rules.get(r.relation_type, {})) for r in relations]


@pytest.fixture(autouse=True)
def _registry():
    saved = dict(tf._TRIPLET_FILTERS)
    register_triplet_filter("fake", FakeFilter)
    register_triplet_filter("rules", RuleFilter)
    FakeFilter.calls = []
    yield
    tf._TRIPLET_FILTERS.clear()
    tf._TRIPLET_FILTERS.update(saved)


class TestVerbalization:
    def test_formats(self):
        r = rel("Albert  Einstein", "BORN IN", "Ulm")
        assert verbalize_arrow(r) == "Albert Einstein -born_in-> Ulm"
        assert verbalize_natural(r) == "Albert Einstein born in Ulm"

    def test_reversed_copy_mirrors_original(self):
        assert verbalize_arrow(rel("Ulm", "REV_BORN_IN", "Einstein")) == "Einstein -born_in-> Ulm"

    def test_templates(self):
        v = create_verbalizer(
            "arrow", template="{head}|{relation}|{tail}",
            relation_templates={"BORN_IN": "{head} was born in {tail}"},
        )
        assert v(rel("E", "BORN_IN", "U")) == "E was born in U"
        assert v(rel("E", "WORKED_AT", "P")) == "E|worked at|P"

    def test_relation_template_falls_back_to_base(self):
        v = create_verbalizer("arrow", relation_templates={"x": "y"})
        assert v(rel("E", "WORKED_AT", "P")) == "E -worked_at-> P"

    def test_unknown(self):
        with pytest.raises(ValueError, match="Unknown verbalizer"):
            create_verbalizer("nope")


class TestFactory:
    def test_default_and_pipeline_keys_ignored(self):
        f = create_triplet_filter({
            "top_k": 3, "score_threshold": 0.1, "on_error": "raise",
            "__store_pool__": object(), "neo4j_uri": "x", "model_name": None,
        })
        assert isinstance(f, GLiClassTripletFilter)
        assert (f.triplets_per_call, f.batch_size, f.default_threshold) == (32, 8, 0.5)

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="Unknown triplet filter method"):
            create_triplet_filter({"method": "nope"})

    def test_bad_factory(self):
        register_triplet_filter("bad", lambda **kw: object())
        with pytest.raises(TypeError, match="BaseTripletFilter"):
            create_triplet_filter({"method": "bad"})

    @pytest.mark.parametrize("key", ["triplets_per_call", "batch_size"])
    def test_sizes_validated(self, key):
        with pytest.raises(ValueError, match=key):
            create_triplet_filter({key: 0})

    def test_mode_validated(self):
        with pytest.raises(ValueError, match="Unknown mode"):
            create_triplet_filter({"mode": "x"})


class _Tokenizer:
    def __call__(self, texts, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [t.split() for t in texts]}


def _install_gliclass(monkeypatch):
    def run(texts, labels, **kw):
        per_text = labels if isinstance(labels[0], list) else [labels] * len(texts)
        # Reverse order: scores must be matched by label, not by position.
        return [
            [{"label": l, "score": (len(l) % 7) / 10} for l in reversed(ls)]
            for ls in per_text
        ]
    pipe = MagicMock(side_effect=run)
    pipe.pipe.tokenizer = _Tokenizer()
    ctor, model = MagicMock(return_value=pipe), MagicMock()
    monkeypatch.setitem(sys.modules, "gliclass", types.SimpleNamespace(
        GLiClassModel=model, ZeroShotClassificationPipeline=ctor,
    ))
    return pipe, model


class TestGLiClass:
    ctx = TripletFilterContext(query="q")

    def test_call_shape_and_score_mapping(self, monkeypatch):
        pipe, _ = _install_gliclass(monkeypatch)
        f = GLiClassTripletFilter(triplets_per_call=2, batch_size=4, device="cpu")
        rels = [rel("a", "R" * i, "b") for i in range(1, 6)]
        texts = [verbalize_arrow(r) for r in rels]
        decisions = f.judge(self.ctx, rels)
        (queries, groups), kw = pipe.call_args
        assert queries == ["q"] * 3
        assert groups == [texts[:2], texts[2:4], texts[4:]]
        assert kw == {
            "threshold": 0.0, "batch_size": 4,
            "prompt": "Select the facts relevant to answering the question.",
        }
        assert [d.score for d in decisions] == [(len(t) % 7) / 10 for t in texts]

    def test_groups_are_even(self):
        assert [len(g) for g in split_evenly(list(range(33)), 2)] == [17, 16]

    def test_groups_shrink_to_fit_max_length(self, monkeypatch, caplog):
        pipe, _ = _install_gliclass(monkeypatch)
        # 3 tokens + 2 overhead per triplet; 10 tokens of budget => 2 per group
        f = GLiClassTripletFilter(max_length=16 + 1 + 10, prompt="", device="cpu")
        f.judge(self.ctx, [rel("a", f"R{i}", "b") for i in range(5)])
        assert [len(g) for g in pipe.call_args.args[1]] == [2, 2, 1]
        assert "prompt" not in pipe.call_args.kwargs
        assert "do not fit" in caplog.text

    def test_identical_texts_scored_once(self, monkeypatch):
        pipe, _ = _install_gliclass(monkeypatch)
        f = GLiClassTripletFilter(device="cpu")
        out = f.judge(self.ctx, [rel("a", "R", "b"), rel("a", "r", "b")])
        assert pipe.call_args.args[1] == [["a -r-> b"]]
        assert out[0] == out[1]

    def test_rerank_mode(self, monkeypatch):
        pipe, _ = _install_gliclass(monkeypatch)
        f = GLiClassTripletFilter(mode="rerank", triplets_per_call=1, device="cpu")
        assert len(f.judge(self.ctx, [rel("a", "R", "b"), rel("a", "S", "b")])) == 2
        assert pipe.call_args.args == (["a -r-> b", "a -s-> b"], ["q"])

    def test_model_shared_with_reranker(self, monkeypatch):
        _, model = _install_gliclass(monkeypatch)
        GLiClassTripletFilter(device="cpu").judge(self.ctx, [rel("a", "R", "b")])
        GLiClassReranker(device="cpu").score("q", ["p"])
        assert model.from_pretrained.call_count == 1


class TestOtherBackends:
    def test_cross_encoder(self, monkeypatch):
        model = MagicMock()
        model.predict.return_value = [1.5, -2.0]
        monkeypatch.setitem(sys.modules, "sentence_transformers",
                            types.SimpleNamespace(CrossEncoder=MagicMock(return_value=model)))
        f = create_triplet_filter({"method": "cross_encoder", "batch_size": 3})
        out = f.judge(TripletFilterContext(query="q"), [rel("a", "R_S", "b"), rel("a", "T", "c")])
        assert [d.score for d in out] == [1.5, -2.0]
        assert model.predict.call_args.args[0] == [("q", "a r s b"), ("q", "a t c")]
        assert model.predict.call_args.kwargs["batch_size"] == 3

    def _embedding_filter(self):
        f = create_triplet_filter({"method": "triplet_embedding", "model_name": "m"})
        vecs = {"q": [1.0, 0.0], "a r b": [2.0, 0.0], "a s b": [0.0, 1.0], "a z b": [0.0, 0.0]}
        f._model = MagicMock()
        f._model.encode.side_effect = lambda ts: [vecs[t] for t in ts]
        return f

    def test_triplet_embedding_cosine(self):
        rels = [rel("a", x, "b") for x in "RSZ"]
        out = self._embedding_filter().judge(TripletFilterContext(query="q"), rels)
        assert [d.score for d in out] == [1.0, 0.0, 0.0]

    def test_precomputed_query(self):
        f = self._embedding_filter()
        out = f.judge(TripletFilterContext(query="?", query_embedding=[0.0, 3.0]), [rel("a", "S", "b")])
        assert out[0].score == pytest.approx(1.0)
        f._model.encode.assert_called_once_with(["a s b"])

    def test_dimension_mismatch(self):
        with pytest.raises(ValueError, match="dimension 3"):
            self._embedding_filter().judge(
                TripletFilterContext(query="q", query_embedding=[1, 2, 3]), [rel("a", "S", "b")])

    def test_top_k_defaults(self):
        assert CrossEncoderTripletFilter.default_top_k == TripletEmbeddingFilter.default_top_k == 20


TABLE = {"born": 0.9, "works": 0.6, "likes": 0.2}


class TestProcessor:
    rels = [rel("E", "LIKES", "Tea"), rel("E", "WORKS", "P"), rel("E", "BORN", "Ulm")]

    def run(self, sg=None, *, entities=None, **cfg):
        cfg = {"method": "fake", "table": TABLE, **cfg}
        return TripletFilterProcessor(cfg)(
            query="q", subgraph=sg if sg is not None else graph(*self.rels), entities=entities)

    def kept(self, **kw):
        return [r.relation_type for r in self.run(**kw)["subgraph"].relations]

    def test_threshold_sort_and_score(self):
        sg = graph(*[r.model_copy(update={"score": 0.3}) for r in self.rels])
        out = self.run(sg)
        assert [r.relation_type for r in out["subgraph"].relations] == ["BORN", "WORKS"]
        r = out["subgraph"].relations[0]
        assert r.properties["triplet_filter_score"] == 0.9 and r.score == 0.3
        assert all(x.properties == {} for x in sg.relations)
        assert out["stats"] == {"relations_in": 3, "relations_kept": 2, "entities_in": 4, "entities_kept": 3}
        assert out["scored_triples"][0] == {"head": "E", "relation": "BORN", "tail": "Ulm", "score": 0.9}

    def test_selection_options(self):
        assert self.kept(score_threshold=0.0) == ["BORN", "WORKS", "LIKES"]
        assert self.kept(top_k=1) == ["BORN"]
        assert self.kept(score_threshold=1.0) == []
        assert self.kept(score_threshold=1.0, min_triplets=2) == ["BORN", "WORKS"]

    def test_backend_top_k_default_only_without_selection(self, monkeypatch):
        monkeypatch.setattr(FakeFilter, "default_top_k", 1)
        assert self.kept() == ["BORN"]
        assert len(self.kept(score_threshold=0.0)) == 3
        assert len(self.kept(top_k=0)) == 2
        assert len(self.kept(min_triplets=2)) == 2

    def test_explicit_decisions(self):
        rules = {"BORN": {"keep": False, "score": 1.0}, "LIKES": {"keep": True, "score": 0.0}}
        kw = dict(method="rules", rules=rules, score_threshold=0.5)
        # WORKS is unscored: kept, ranked last.
        assert self.kept(**kw) == ["LIKES", "WORKS"]
        assert self.kept(**kw, min_triplets=3) == ["LIKES", "WORKS"]

    def test_duplicates_count_once(self):
        sg = graph(rel("E", "BORN", "Ulm"), rel("E", "born", "Ulm"),
                   rel("Ulm", "REV_BORN", "E"), rel("E", "WORKS", "P"))
        out = self.run(sg, top_k=1)["subgraph"]
        assert [r.relation_type for r in out.relations] == ["BORN", "born", "REV_BORN"]
        assert len(FakeFilter.calls[0][1]) == 2

    def test_pruning(self):
        sg = graph(*self.rels, extra=["Lone"], chunks=[Chunk(id="c", text="t")])
        out = self.run(sg)["subgraph"]
        assert [e.label for e in out.entities] == ["E", "P", "Ulm", "Lone"]
        assert [c.id for c in out.chunks] == ["c"]
        assert len(self.run(sg, prune_entities="none")["subgraph"].entities) == 5

    def test_pruning_without_ids(self):
        sg = graph(*[rel(r.head_text, r.relation_type, r.tail_text, ids=False) for r in self.rels])
        assert [e.label for e in self.run(sg)["subgraph"].entities] == ["E", "P", "Ulm"]

    def test_ids_disambiguate_same_label(self):
        sg = Subgraph(
            entities=[Entity(id=i, label=l) for i, l in (("1", "Paris"), ("2", "Paris"), ("3", "F"))],
            relations=[rel("Paris", "BORN", "F", head_id="1", tail_id="3"),
                       rel("Paris", "LIKES", "F", head_id="2", tail_id="3")],
        )
        assert [e.id for e in self.run(sg)["subgraph"].entities] == ["1", "3"]

    @pytest.mark.parametrize("mention", [
        EntityMention(text="tea", label=""),
        EntityMention(text="Te", label=""),
        EntityMention(text="?", label="", linked_entity_id="id-Tea"),
        {"text": "Tea"},
    ])
    def test_query_entities_protected(self, mention):
        out = self.run(entities=[mention], score_threshold=1.0)["subgraph"]
        assert [e.label for e in out.entities] == ["Tea"]

    def test_errors(self):
        with pytest.raises(RuntimeError, match="boom"):
            self.run(fail=True)
        sg = graph(*self.rels)
        assert self.run(sg, fail=True, on_error="passthrough")["subgraph"] is sg

    def test_empty_and_dict(self):
        assert self.run(Subgraph())["subgraph"].relations == []
        assert FakeFilter.calls == []
        assert len(self.run(graph(*self.rels).model_dump())["subgraph"].relations) == 2

    def test_decision_count_mismatch(self):
        register_triplet_filter("short", type("S", (RuleFilter,), {"judge": lambda *a: []}))
        with pytest.raises(ValueError, match="0 decisions for 3"):
            self.run(method="short")

    @pytest.mark.parametrize("cfg", [
        {"prune_entities": "x"}, {"on_error": "x"}, {"top_k": -1},
        {"top_k": 1, "min_triplets": 2}, {"method": "nope"},
    ])
    def test_invalid_config(self, cfg):
        with pytest.raises(ValueError):
            TripletFilterProcessor(cfg)


def nodes_of(b):
    return {n["id"]: n for n in b.get_config()["nodes"]}


def search(*, filt=True, name="s"):
    b = RetriCoSearch(name=name)
    b.query_parser(method="gliner", labels=["x"])
    b.retriever()
    if filt:
        b.triplet_filter(triplets_per_call=16, batch_size=4, score_threshold=0.3)
    return b


class TestWiring:
    def test_single(self):
        n = nodes_of(search())
        assert list(n) == ["query_parser", "retriever", "triplet_filter", "chunk_retriever"]
        node = n["triplet_filter"]
        assert node["requires"] == ["retriever", "query_parser"]
        assert node["inputs"]["subgraph"]["source"] == "retriever_result"
        assert node["inputs"]["entities"]["source"] == "parser_result"
        assert node["config"] == {
            "method": "gliclass", "min_triplets": 0, "prune_entities": "orphaned",
            "on_error": "raise", "score_threshold": 0.3, "batch_size": 4, "triplets_per_call": 16,
        }
        assert n["chunk_retriever"]["requires"] == ["triplet_filter"]
        assert n["chunk_retriever"]["inputs"]["subgraph"]["source"] == "triplet_filter_result"

    def test_disabled(self):
        n = nodes_of(search(filt=False))
        assert "triplet_filter" not in n
        assert n["chunk_retriever"]["inputs"]["subgraph"]["source"] == "retriever_result"

    def test_no_parser(self):
        b = RetriCoSearch()
        b.community_retriever()
        b.triplet_filter()
        node = nodes_of(b)["triplet_filter"]
        assert "entities" not in node["inputs"] and node["requires"] == ["retriever"]

    def test_multi_retriever(self):
        b = search()
        b.path_retriever()
        n = nodes_of(b)
        assert n["triplet_filter"]["inputs"]["subgraph"]["source"] == "fusion_result"
        assert n["chunk_retriever"]["requires"] == ["triplet_filter"]

    def test_fused(self):
        f = RetriCoFusedSearch(search(filt=False), search(filt=False))
        f.triplet_filter()
        n = nodes_of(f)
        assert n["triplet_filter"]["requires"] == ["fusion", "query_parser"]
        assert n["chunk_retriever"]["inputs"]["subgraph"]["source"] == "triplet_filter_result"

    def test_fused_rejects_sub_builder_filter(self):
        with pytest.raises(ValueError, match="sub-builder"):
            RetriCoFusedSearch(search(), search(filt=False)).get_config()

    def test_kg_scored(self):
        b = RetriCoSearch()
        b.query_parser(method="tool", api_key="k")
        b.kg_scorer()
        b.chunk_retriever(chunk_entity_source="head")
        b.triplet_filter()
        n = nodes_of(b)
        assert list(n) == ["query_parser", "kg_scorer", "triplet_filter", "chunk_retriever"]
        for key in ("subgraph", "scored_triples"):
            assert n["chunk_retriever"]["inputs"][key]["source"] == "triplet_filter_result"

    def test_kg_scorer_branch_reads_filtered(self):
        b = search()
        b.kg_scorer()
        n = nodes_of(b)
        assert n["kg_scorer"]["inputs"]["subgraph"]["source"] == "triplet_filter_result"
        assert n["kg_scorer"]["requires"] == ["triplet_filter"]

    def test_yaml_round_trip(self, tmp_path):
        path = tmp_path / "p.yaml"
        search().save(str(path))
        assert yaml.safe_load(path.read_text())["nodes"] == search().get_config()["nodes"]
        proc = ProcessorFactory.create_pipeline(str(path)).processors["triplet_filter"]
        assert proc._filter.triplets_per_call == 16


class TestSurface:
    @pytest.mark.parametrize("strategy", ["community", ["community", "chunk_embedding"]])
    def test_query_graph(self, strategy):
        import retrico
        cls = RetriCoFusedSearch if isinstance(strategy, list) else RetriCoSearch
        seen = {}

        def fake_build(self, verbose=False):
            seen.update(nodes_of(self))
            ctx = MagicMock()
            ctx.has.side_effect = lambda k: k == "chunk_result"
            ctx.get.return_value = {"subgraph": Subgraph()}
            return MagicMock(run=MagicMock(return_value=ctx))

        with patch.object(cls, "build", fake_build):
            retrico.query_graph("q", retrieval_strategy=strategy, triplet_filter="gliclass",
                                triplet_filter_kwargs={"triplets_per_call": 5})
        assert seen["triplet_filter"]["config"]["triplets_per_call"] == 5

    def test_cli(self):
        import retrico
        from click.testing import CliRunner
        from retrico.cli import cli
        with patch.object(retrico, "query_graph", return_value=retrico.QueryResult(query="q")) as qg:
            res = CliRunner().invoke(cli, [
                "query", "q", "--entity-labels", "x", "--triplet-filter", "gliclass",
                "--triplet-threshold", "0.4", "--triplets-per-call", "16",
                "--triplet-batch-size", "2", "--triplet-top-k", "9", "--triplet-filter-model", "m"])
        assert res.exit_code == 0, res.output
        assert qg.call_args.kwargs["triplet_filter"] == "gliclass"
        assert qg.call_args.kwargs["triplet_filter_kwargs"] == {
            "model_name": "m", "score_threshold": 0.4, "top_k": 9,
            "triplets_per_call": 16, "batch_size": 2}


class TestPrerequisites:
    def test_path_follows_edge_direction(self):
        p = PathRetrieverProcessor({})
        p._store = MagicMock()
        p._store.get_entity_by_label.side_effect = lambda t: {"id": t, "label": t}
        p._store.get_top_shortest_paths.return_value = [{
            "nodes": [{"id": "Ulm", "label": "Ulm"}, {"id": "E", "label": "E"}],
            "rels": [{"type": "BORN_IN", "head": "E", "tail": "Ulm"}],
        }]
        out = p(entities=[EntityMention(text=t, label="") for t in ("Ulm", "E")])
        r = out["subgraph"].relations[0]
        assert (r.head_text, r.tail_text, r.head_id, r.tail_id) == ("E", "Ulm", "E", "Ulm")

    def test_normalize_store_relations(self):
        recs = [
            {"relation_type": "A", "target_id": "2", "target_label": "B", "direction": "outgoing"},
            {"relation_type": "C", "target_id": "3", "target_label": "D", "direction": "incoming"},
        ]
        ent = {"id": "1", "label": "X"}
        (h,), (t,) = normalize_relations(recs, ent, "head"), normalize_relations(recs, ent, "tail")
        assert (h["head"], h["type"], h["tail"], h["tail_id"]) == ("X", "A", "B", "2")
        assert (t["head"], t["type"], t["tail"], t["head_id"]) == ("D", "C", "X", "3")


class TestChunkSource:
    def retriever(self, **cfg):
        p = ChunkRetrieverProcessor({"chunk_source": "relation", **cfg})
        p._store = MagicMock()
        # Deliberately unordered, as stores make no ordering guarantee.
        p._store.get_chunks_by_ids.side_effect = lambda ids: [
            {"id": i, "text": i} for i in sorted(ids) if i != "gone"]
        p._store.get_chunks_for_entity.side_effect = lambda e: [{"id": f"of-{e}", "text": ""}]
        return p

    def ids(self, sg, **cfg):
        return [c.id for c in self.retriever(**cfg)(subgraph=sg)["subgraph"].chunks]

    sg = graph(rel("E", "BORN", "Ulm", chunk_id=["z", "a"]), rel("E", "WORKS", "P", chunk_id=["a", "b", "gone"]))

    def test_relation_order_and_limit(self):
        assert self.ids(self.sg) == ["z", "a", "b"]
        assert self.ids(self.sg, max_chunks=1) == ["z"]

    def test_entity_default(self):
        assert self.ids(self.sg, chunk_source="entity") == ["of-id-E", "of-id-Ulm", "of-id-P"]
        assert ChunkRetrieverProcessor({}).chunk_source == "entity"

    def test_direct_chunks_first(self):
        sg = self.sg.model_copy(update={"chunks": [
            Chunk(id="b", metadata={"from_relation": True}), Chunk(id="kw"), Chunk(id="a")]})
        p = self.retriever()
        assert [c.id for c in p(subgraph=sg)["subgraph"].chunks] == ["kw", "a", "z", "b"]
        p._store.get_chunks_by_ids.assert_called_once_with(["z", "gone"])

    @pytest.mark.parametrize("sg", [
        graph(rel("E", "BORN", "Ulm")),
        graph(rel("E", "BORN", "Ulm", chunk_id=["gone"])),
        graph(extra=["E", "Ulm"]),
    ])
    def test_fallback_to_entities(self, sg):
        assert self.ids(sg) == ["of-id-E", "of-id-Ulm"]

    @pytest.mark.parametrize("value", ["both", "x"])
    def test_invalid(self, value):
        with pytest.raises(ValueError, match="chunk_source"):
            ChunkRetrieverProcessor({"chunk_source": value})

    def test_filter_drops_chunks_of_removed_triplets(self):
        mark = {"from_relation": True}
        sg = graph(
            rel("E", "BORN", "Ulm", chunk_id=["c1"]), rel("E", "LIKES", "Tea", chunk_id=["c1", "c2", "c3"]),
            chunks=[Chunk(id="c1", metadata=mark), Chunk(id="c2", metadata=mark), Chunk(id="c3")])
        out = TripletFilterProcessor({"method": "fake", "table": TABLE})(query="q", subgraph=sg)
        assert [c.id for c in out["subgraph"].chunks] == ["c1", "c3"]

    def test_fusion_keeps_direct_chunk_and_merges_sources(self):
        sgs = [
            graph(rel("E", "BORN", "Ulm", chunk_id=["c1"]), chunks=[Chunk(id="c", metadata={"from_relation": True})]),
            graph(rel("E", "BORN", "Ulm", chunk_id=["c2"]), chunks=[Chunk(id="c")]),
        ]
        out = SubgraphFusionProcessor({})(subgraph_0=sgs[0], subgraph_1=sgs[1])["subgraph"]
        assert out.relations[0].chunk_id == ["c1", "c2"]
        assert sgs[0].relations[0].chunk_id == ["c1"]
        assert out.chunks[0].metadata == {}

    def test_keyword_retriever_passes_sources(self):
        raw = {"entities": [], "relations": [{"head": "a", "tail": "b", "type": "R", "chunk_id": ["c"]}]}
        assert KeywordRetrieverProcessor._raw_to_subgraph(raw, []).relations[0].chunk_id == ["c"]

    def test_builders(self):
        for b in (search(), RetriCoFusedSearch(search(filt=False))):
            b.chunk_retriever(chunk_source="relation")
            assert nodes_of(b)["chunk_retriever"]["config"]["chunk_source"] == "relation"

    def test_cli(self):
        import retrico
        from click.testing import CliRunner
        from retrico.cli import cli
        with patch.object(retrico, "query_graph", return_value=retrico.QueryResult(query="q")) as qg:
            CliRunner().invoke(cli, ["query", "q", "--entity-labels", "x", "--chunk-source", "relation"])
        assert qg.call_args.kwargs["chunk_source"] == "relation"
