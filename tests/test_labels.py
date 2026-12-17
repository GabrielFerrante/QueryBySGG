import json
import os

import pytest

from helpers import mk_graph, mk_store
from sgal.analysis import _vocab_lookup, compare_label_reports, compare_with_labels, plot_label_comparison
from sgal.datasets import build_dataset
from sgal.vocab import VG150_OBJECTS, VG150_PREDICATES
from test_datasets import jpg

O, P = VG150_OBJECTS.index, VG150_PREDICATES.index


class _Refs:
    def __init__(self, refs):
        self.refs = refs

    def reference_triples(self, i):
        return self.refs[i]


def test_vocab_lookup_normalizes_free_names():
    look = _vocab_lookup(VG150_PREDICATES)
    assert look("Wearing a") == P("wearing") and look("has  an") == P("has") and look("to the left of") == -1
    obj = _vocab_lookup(VG150_OBJECTS)
    assert obj("pants") == O("pant") and obj("the man") == O("man") and obj("dragon") == -1


def test_compare_with_labels_recall_precision_and_control():
    g0 = mk_graph([(O("man"), P("wearing"), O("hat"), 0.9), (O("man"), P("has"), O("hand"), 0.65),
                   (O("tree"), P("near"), O("car"), 0.1)])
    g1 = mk_graph([(O("dog"), P("on"), O("street"), 0.9)])
    refs = [[("man", "wearing a", "hat"), ("Man", "has", "hand"), ("dragon", "on", "sky")], [("dog", "on", "street")]]
    r = compare_with_labels(mk_store([g0, g1]), _Refs(refs))
    assert r["n_images_compared"] == 2 and r["frac_gt_expressible"] == pytest.approx(0.75)
    assert r["recall@20"] == pytest.approx(1.0) and r["recall_control@20"] == pytest.approx(0.0)
    pr = r["precision"]
    assert pr["g_plus"]["precision"] == pytest.approx(1.0) and pr["g_plus"]["n_edges"] == 2
    assert pr["g_minus_band"]["precision"] == pytest.approx(1.0) and pr["other"]["precision"] == pytest.approx(0.0)
    assert pr["g_plus"]["precision_control"] == pytest.approx(0.0)
    assert 0 < r["predicate_js"] < 1
    table = compare_label_reports([r])
    assert "R@20 (%)" in table and "100.0" in table


def test_compare_with_labels_skips_images_without_reference():
    store = mk_store([mk_graph([(O("man"), P("on"), O("street"), 0.9)])])
    r = compare_with_labels(store, _Refs([[]]))
    assert r["n_images_compared"] == 0 and "recall@20" not in r
    assert compare_label_reports([r]).count("-") > 0


def test_gqa_scene_graphs_as_reference(tmp_path):
    root = tmp_path / "gqa"
    jpg(str(root / "images" / "images" / "10.jpg")); jpg(str(root / "images" / "images" / "n2.jpg"))
    sg = {"n2": {"objects": {"1": {"name": "man", "relations": [{"object": "2", "name": "wearing"},
                                                                  {"object": "9", "name": "on"}]},
                             "2": {"name": "hat", "relations": [], "x": 3}}}}
    os.makedirs(root / "sceneGraphs")
    (root / "sceneGraphs" / "val_sceneGraphs.json").write_text(json.dumps(sg))
    ds = build_dataset("gqa", str(root), scene_graphs_dir="sceneGraphs")
    assert ds.reference_triples(1) == [("man", "wearing", "hat")] and ds.reference_triples(0) == []
    assert build_dataset("gqa", str(root)).reference_triples(1) is None
    with pytest.raises(FileNotFoundError):
        build_dataset("gqa", str(root), scene_graphs_dir="nada")


def test_plot_label_comparison(tmp_path):
    pytest.importorskip("matplotlib")
    g = mk_graph([(O("man"), P("wearing"), O("hat"), 0.9)])
    reps = []
    for sgg in ("reltr", "egtr"):
        store = mk_store([g, g])
        store.meta["sgg"] = sgg
        reps.append(compare_with_labels(store, _Refs([[("man", "wearing", "hat")]] * 2)))
    path = plot_label_comparison(reps, str(tmp_path / "labels.png"))
    assert os.path.getsize(path) > 0
