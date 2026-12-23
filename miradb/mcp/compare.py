"""Model comparison and graph drawing, built on ``mira.metamodel.comparison``.

Concepts are compared "with context": two concepts match when their
groundings and context (e.g. age group) agree. With ``refinement="dkg"`` a
concept can also be a refinement of another, when its grounding is an
ontological child of the other's (see ``miradb.mcp.refinement``).
"""

import logging
import re
import tempfile
from pathlib import Path

from mira.metamodel.comparison import (
    ModelComparisonGraphdata,
    TemplateModelComparison,
    TemplateModelDelta,
    get_concept_comparison_table,
)

from miradb.mcp.mira_tools import _concept_summary, describe_template
from miradb.mcp.model_store import ModelStore
from miradb.mcp.refinement import RefinementMode, get_refinement_func

logger = logging.getLogger(__name__)

IMAGE_FORMATS = ("png", "svg")
# PNGs larger than this are re-rendered as SVG instead
MAX_INLINE_IMAGE_BYTES = 900_000
DELTA_LEGEND = {
    "blue": "only in model 1",
    "green": "only in model 2",
    "orange": "in both models",
    "red edges": "is_equal / refinement_of between the models",
}


def _with_warning(result: dict, warning: str | None) -> dict:
    if warning:
        result.setdefault("warnings", []).append(warning)
    return result


def compare_models(
    store: ModelStore,
    model_refs: list[str],
    refinement: RefinementMode = "dkg",
    include_graph: bool = False,
) -> dict:
    """Pairwise similarity of models (``ModelComparisonGraphdata``)."""
    if len(model_refs) < 2:
        raise ValueError("Provide at least two model_refs to compare.")
    refs = [store.normalize_ref(r) for r in model_refs]
    func, mode, warning = get_refinement_func(refinement)
    graph_data = ModelComparisonGraphdata.from_template_models(
        [store.get(r) for r in refs], refinement_func=func
    )
    scores = []
    for score in graph_data.get_similarity_scores():
        i, j = score["models"]
        scores.append({"models": [refs[i], refs[j]], "score": score["score"]})
    result = {"model_refs": refs, "refinement": mode,
              "similarity_scores": scores}
    if include_graph:
        # Model indices in the graph follow the order of model_refs
        result["graph"] = graph_data.to_json()
    return _with_warning(result, warning)


def _concept_label(concept, name_only: bool) -> str:
    """Label a concept the way ``get_concept_comparison_table`` does."""
    name = concept.display_name or concept.name or "N/A"
    if name_only:
        return name
    if concept.get_curie():
        name += f" ({':'.join(concept.get_curie())})"
    if concept.context:
        name += " [" + ", ".join(f"{k}: {v}" for k, v
                                 in concept.context.items()) + "]"
    return name


def compare_concepts(
    store: ModelStore,
    model_ref_1: str,
    model_ref_2: str,
    refinement: RefinementMode = "dkg",
    name_only: bool = False,
) -> dict:
    """Relate every concept of one model to every concept of another
    (``get_concept_comparison_table``)."""
    ref1, ref2 = (store.normalize_ref(model_ref_1),
                  store.normalize_ref(model_ref_2))
    tm1, tm2 = store.get(ref1), store.get(ref2)
    func, mode, warning = get_refinement_func(refinement)
    table = get_concept_comparison_table(
        tm1, tm2, refinement_func=func, name_only=name_only,
    )
    relation_names = {
        "=": "is_equal",
        ">": "refinement_of",  # model 1 concept refines model 2 concept
        "<": "refined_by",
    }
    # The table has model 1 concepts as columns and model 2 as rows
    relations = [
        {"model_1_concept": c1, "model_2_concept": c2,
         "relation": relation_names[symbol]}
        for c1 in table.columns
        for c2, symbol in table[c1].items()
        if symbol
    ]
    # The table only has rows/columns for concepts that matched something
    matched_1 = {r["model_1_concept"] for r in relations}
    matched_2 = {r["model_2_concept"] for r in relations}
    labels_1 = {_concept_label(c, name_only)
                for c in tm1.get_concepts_map().values()}
    labels_2 = {_concept_label(c, name_only)
                for c in tm2.get_concepts_map().values()}
    result = {
        "model_refs": [ref1, ref2],
        "refinement": mode,
        "relations": relations,
        "unmatched_in_model_1": sorted(labels_1 - matched_1),
        "unmatched_in_model_2": sorted(labels_2 - matched_2),
        "note": "refinement_of means the model 1 concept is a more specific "
                "version of the model 2 concept, refined_by the reverse.",
    }
    return _with_warning(result, warning)


def compare_context(store: ModelStore, model_refs: list[str]) -> dict:
    """Count the distinct values of each context key (e.g. age, location)
    per model (``TemplateModelComparison.compare_context``)."""
    if len(model_refs) < 2:
        raise ValueError("Provide at least two model_refs to compare.")
    refs = [store.normalize_ref(r) for r in model_refs]
    comparison = TemplateModelComparison(
        [store.get(r) for r in refs],
        refinement_func=lambda a, b: False,  # unused by compare_context
        tags=refs,
        run_on_init=False,
    )
    df = comparison.compare_context()
    return {
        "model_refs": refs,
        "context_value_counts": {
            key: {ref: (int(v) if v != "" else 0) for ref, v in row.items()}
            for key, row in df.iterrows()
        },
    }


def model_delta(
    store: ModelStore,
    model_ref_1: str,
    model_ref_2: str,
    refinement: RefinementMode = "dkg",
    concepts_only: bool = False,
) -> dict:
    """Describe what differs between two models, as text.

    Uses the equality and refinement relations computed by
    ``TemplateModelComparison``.
    """
    ref1, ref2 = (store.normalize_ref(model_ref_1),
                  store.normalize_ref(model_ref_2))
    tms = [store.get(ref1), store.get(ref2)]
    func, mode, warning = get_refinement_func(refinement)
    comparison = TemplateModelComparison(tms, refinement_func=func)
    templates = comparison.template_node_lookup
    concepts = comparison.concept_node_lookup

    def describe(node):
        template = templates[node]
        return describe_template(template,
                                 tms[node[0]].templates.index(template))

    matches = {"concepts": [], "transitions": []}
    matched = set()
    # An edge (a, b, "refinement_of") means that a is a refinement of b
    for node_a, node_b, relation in comparison.inter_model_edges:
        if node_a[0] == 1:
            node_a, node_b = node_b, node_a
            if relation == "refinement_of":
                relation = "refined_by"
        if node_a in templates:
            matches["transitions"].append({"model_1": describe(node_a),
                                           "model_2": describe(node_b),
                                           "relation": relation})
        else:
            matches["concepts"].append({"model_1": concepts[node_a].name,
                                        "model_2": concepts[node_b].name,
                                        "relation": relation})
        matched |= {node_a, node_b}

    result = {
        "model_refs": [ref1, ref2],
        "refinement": mode,
        "concepts": {
            "matched": matches["concepts"],
            "only_in_model_1": [_concept_summary(c)
                                for n, c in concepts.items()
                                if n[0] == 0 and n not in matched],
            "only_in_model_2": [_concept_summary(c)
                                for n, c in concepts.items()
                                if n[0] == 1 and n not in matched],
        },
    }
    if not concepts_only:
        result["transitions"] = {
            "matched": matches["transitions"],
            "only_in_model_1": [describe(n) for n in templates
                                if n[0] == 0 and n not in matched],
            "only_in_model_2": [describe(n) for n in templates
                                if n[0] == 1 and n not in matched],
            "note": "Transitions match on type and concepts. Rate laws are "
                    "not compared.",
        }
    return _with_warning(result, warning)


def _safe_stem(stem: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", stem)


def _render(draw, stem: str, fmt: str) -> tuple[bytes, str]:
    """Call ``draw(path, fmt)`` into a temp dir and return (bytes, fmt).
    A PNG that is too large to inline is redrawn as SVG."""
    if fmt not in IMAGE_FORMATS:
        raise ValueError(f"Unknown format {fmt!r}. Choose from "
                         f"{IMAGE_FORMATS}.")
    with tempfile.TemporaryDirectory(prefix="miradb_img_") as tmp:
        path = Path(tmp) / f"{_safe_stem(stem)}.{fmt}"
        draw(str(path), fmt)
        data = path.read_bytes()
        if fmt == "png" and len(data) > MAX_INLINE_IMAGE_BYTES:
            path = path.with_suffix(".svg")
            draw(str(path), "svg")
            return path.read_bytes(), "svg"
        return data, fmt


def draw_model(
    store: ModelStore,
    model_ref: str,
    use_display_name: bool = False,
    fmt: str = "png",
) -> tuple[bytes, str, dict]:
    """Render a model's graph (``TemplateModel.draw_graph``)."""
    ref = store.normalize_ref(model_ref)
    model = store.get(ref)
    data, fmt = _render(
        lambda p, f: model.draw_graph(p, use_display_name=use_display_name,
                                      format=f, args="-Gdpi=96"),
        ref, fmt,
    )
    return data, fmt, {"model_ref": ref, "name": _safe_stem(ref)}


def draw_model_delta(
    store: ModelStore,
    model_ref_1: str,
    model_ref_2: str,
    refinement: RefinementMode = "dkg",
    concepts_only: bool = False,
    fmt: str = "png",
) -> tuple[bytes, str, dict]:
    """Render the difference of two models (``TemplateModelDelta``)."""
    ref1, ref2 = (store.normalize_ref(model_ref_1),
                  store.normalize_ref(model_ref_2))
    func, mode, warning = get_refinement_func(refinement)
    delta = TemplateModelDelta(
        store.get(ref1), store.get(ref2), refinement_function=func,
        tag1=ref1, tag2=ref2, concepts_only=concepts_only,
    )
    stem = f"{ref1}_vs_{ref2}"
    data, fmt = _render(
        lambda p, f: delta.draw_graph(p, format=f, args="-Gdpi=96"),
        stem, fmt,
    )
    info = {
        "model_refs": [ref1, ref2],
        "name": _safe_stem(stem),
        "refinement": mode,
        "legend": {**DELTA_LEGEND,
                   "blue": f"only in {ref1}", "green": f"only in {ref2}"},
    }
    return data, fmt, _with_warning(info, warning)


def model_graph_json(store: ModelStore, model_ref: str) -> dict:
    """Node-link JSON of a model's graph (``TemplateModel.graph_as_json``)."""
    return store.get(model_ref).graph_as_json()
