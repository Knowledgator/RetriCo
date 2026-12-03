"""Shared helpers for modeling components."""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import inspect
import math
import re

from ..models.relation import Relation


# -- general -----------------------------------------------------------------


def filter_kwargs(factory: Callable, config: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the *config* keys that *factory* accepts."""
    target = factory.__init__ if inspect.isclass(factory) else factory
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return dict(config)
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(config)
    accepted = {n for n in params if n != "self"}
    return {k: v for k, v in config.items() if k in accepted}


def split_evenly(items: List[Any], n_groups: int) -> List[List[Any]]:
    """Split into contiguous groups whose sizes differ by at most one."""
    size, extra = divmod(len(items), n_groups)
    groups, start = [], 0
    for i in range(n_groups):
        end = start + size + (1 if i < extra else 0)
        groups.append(items[start:end])
        start = end
    return groups


def get_field(obj, field):
    """Get a field from a dict or object."""
    if isinstance(obj, dict):
        return obj.get(field)
    return getattr(obj, field, None)


# -- math --------------------------------------------------------------------


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


def cosine_similarities(
    query: Sequence[float], vectors: Sequence[Sequence[float]]
) -> List[float]:
    """Cosine similarity of *query* to each vector (0 for zero vectors)."""
    import numpy as np

    q = np.asarray(query, dtype=np.float32)
    m = np.asarray(vectors, dtype=np.float32)
    if q.shape[0] != m.shape[1]:
        raise ValueError(
            f"Query embedding has dimension {q.shape[0]}, but the compared "
            f"embeddings have {m.shape[1]}. Use the same embedding model."
        )
    norms = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
    return (m @ q / np.where(norms == 0, 1.0, norms)).tolist()


# -- triplet verbalization ---------------------------------------------------


# Prefix used by graph_writer for reversed copies of relations.
_REVERSED_PREFIX = "rev_"

Verbalizer = Callable[[Relation], str]


def normalize_relation_type(relation_type: str) -> str:
    """Normalize a relation type to lowercase snake_case (``"BORN_IN"`` -> ``"born_in"``)."""
    return re.sub(r"[\s\-]+", "_", relation_type.strip()).lower()


def canonical_triplet(relation: Relation) -> Tuple[str, str, str]:
    """Return ``(head, relation, tail)`` texts in the original direction.

    Reversed copies (``REV_BORN_IN``) are mapped back to the fact they mirror.
    Whitespace in entity names is collapsed so a triplet stays on one line.
    """
    head = " ".join(relation.head_text.split())
    tail = " ".join(relation.tail_text.split())
    rel = normalize_relation_type(relation.relation_type)
    if rel.startswith(_REVERSED_PREFIX) and len(rel) > len(_REVERSED_PREFIX):
        return tail, rel[len(_REVERSED_PREFIX):], head
    return head, rel, tail


def verbalize_arrow(relation: Relation) -> str:
    """``Albert Einstein -born_in-> Ulm`` (the GLiClass graph format)."""
    head, rel, tail = canonical_triplet(relation)
    return f"{head} -{rel}-> {tail}"


def verbalize_natural(relation: Relation) -> str:
    """``Albert Einstein born in Ulm``."""
    head, rel, tail = canonical_triplet(relation)
    return f"{head} {rel.replace('_', ' ')} {tail}"


_VERBALIZERS: Dict[str, Verbalizer] = {
    "arrow": verbalize_arrow,
    "natural": verbalize_natural,
}


def create_verbalizer(
    name: str = "natural",
    *,
    template: Optional[str] = None,
    relation_templates: Optional[Dict[str, str]] = None,
) -> Verbalizer:
    """Create a verbalizer.

    Args:
        name: ``"arrow"`` or ``"natural"``.
        template: Overrides *name*; a format string with ``{head}``,
            ``{relation}`` (words separated by spaces) and ``{tail}``.
        relation_templates: Per-relation-type templates that take precedence
            over *template* and *name*. Keys are matched after normalization.
    """
    if name not in _VERBALIZERS:
        raise ValueError(
            f"Unknown verbalizer {name!r}. Available: {list(_VERBALIZERS)}"
        )
    base = _VERBALIZERS[name]
    per_relation = {
        normalize_relation_type(k): v for k, v in (relation_templates or {}).items()
    }
    if template is None and not per_relation:
        return base

    def verbalize(relation: Relation) -> str:
        head, rel, tail = canonical_triplet(relation)
        tpl = per_relation.get(rel, template)
        if tpl is None:
            return base(relation)
        return tpl.format(head=head, relation=rel.replace("_", " "), tail=tail)

    return verbalize


# -- graph records -----------------------------------------------------------


def normalize_relations(
    records: List[Dict[str, Any]], entity: Dict[str, Any], role: str
) -> List[Dict[str, Any]]:
    """Convert ``get_entity_relations`` records to head/type/tail dicts.

    Stores return records relative to the queried *entity*
    (``relation_type``/``target_*``/``direction``). Only relations where the
    entity plays *role* ("head" or "tail") are kept. Records already carrying
    ``head`` and ``tail`` are returned unchanged.
    """
    expected = "outgoing" if role == "head" else "incoming"
    result = []
    for rec in records:
        if "head" in rec and "tail" in rec:
            result.append(rec)
            continue
        if rec.get("direction", expected) != expected:
            continue
        own = (entity.get("id"), entity.get("label", ""))
        other = (rec.get("target_id"), rec.get("target_label") or "")
        head, tail = (own, other) if role == "head" else (other, own)
        result.append({
            **rec,
            "type": rec.get("relation_type", ""),
            "head_id": head[0], "head": head[1],
            "tail_id": tail[0], "tail": tail[1],
        })
    return result


def extract_entity_labels(entities) -> List[str]:
    """Extract entity labels from various input formats."""
    labels = []
    for ent in entities:
        if isinstance(ent, str):
            labels.append(ent)
        elif isinstance(ent, dict):
            labels.append(ent.get("text") or ent.get("label", ""))
        elif hasattr(ent, "text"):
            labels.append(ent.text)
        elif hasattr(ent, "label"):
            labels.append(ent.label)
    return [l for l in labels if l]


def triples_to_array(triples):
    """Convert list of (head, rel, tail) tuples to numpy string array."""
    import numpy as np
    return np.array(triples, dtype=str)
