import json

import numpy as np
import pytest

from sgal.analysis import analyze_graph_store
from sgal.cycle import CycleConfig
from sgal.experiments import run_experiments
from sgal.graphs import QuantileAligner, SceneGraphStore, align_to_reference
from sgal.subgraphs import SubgraphConfig, build_subgraph_index
from sgal.testing import make_synthetic_store


def _scaled(store: SceneGraphStore, factor: float, name: str) -> SceneGraphStore:
    """Mesmos grafos, com o escore do predicado em outra escala (simula um gerador de escores baixos)."""
    arrays = {k: v.copy() for k, v in store.a.items()}
    arrays["rel_p_score"] = (arrays["rel_p_score"] * factor).astype(np.float32)
    return SceneGraphStore(arrays, {**store.meta, "sgg": name})


@pytest.fixture(scope="module")
def pair():
    ref = make_synthetic_store(1500, seed=3, name="ref")
    ref.meta["sgg"] = "reltr"
    return ref, _scaled(ref, 0.05, "egtr")


def test_aligned_distribution_matches_reference_and_order_is_preserved(pair):
    ref, low = pair
    low.conf_transform = QuantileAligner.fit(low, ref, reference_name="reltr")
    try:
        assert low.confidences().shape == ref.confidences().shape
        for q in (0.1, 0.5, 0.9, 0.99):
            assert abs(np.quantile(low.confidences(), q) - np.quantile(ref.confidences(), q)) < 0.02
        c_raw = SceneGraphStore(low.a, low.meta).confidences()           # sem transformação (novo store)
        c_new = low.confidences()
        assert np.array_equal(np.argsort(c_raw, kind="stable"), np.argsort(c_new, kind="stable")) or \
            np.corrcoef(np.argsort(np.argsort(c_raw)), np.argsort(np.argsort(c_new)))[0, 1] > 0.999
        assert (np.diff(c_new[np.argsort(c_raw, kind="stable")]) >= -1e-12).all()  # transformação monótona
    finally:
        low.conf_transform = None


def test_default_store_has_no_transform_and_reference_is_unchanged(pair):
    ref, low = pair
    assert ref.conf_transform is None and low.conf_transform is None
    before = ref.confidences().copy()
    low.conf_transform = QuantileAligner.fit(low, ref)
    try:
        assert np.array_equal(ref.confidences(), before)               # a referência não é alterada
    finally:
        low.conf_transform = None


def test_alignment_makes_eligibility_comparable(pair):
    ref, low = pair
    cfg = SubgraphConfig(tau_plus=0.8, band_width=0.2)
    e_ref = analyze_graph_store(ref, cfg).data["eligibility"]["eligible_frac"]
    e_raw = analyze_graph_store(low, SubgraphConfig(tau_plus=0.8, band_width=0.2)).data["eligibility"]["eligible_frac"]
    low.conf_transform = QuantileAligner.fit(low, ref)
    try:
        e_aligned = analyze_graph_store(low, SubgraphConfig(tau_plus=0.8, band_width=0.2)).data["eligibility"]["eligible_frac"]
    finally:
        low.conf_transform = None
    assert e_ref > 0.05 and e_raw < 0.5 * e_ref                                  # na escala original, quase ninguém é elegível
    assert abs(e_aligned - e_ref) < 0.03                                         # alinhado, volta à ordem de grandeza da referência


def test_selection_runs_on_the_reltr_scale(pair, tmp_path):
    ref, low = pair
    try:
        assert align_to_reference(ref, low).conf_transform is None                  # o RelTR não muda
        for bad in (None, low, SceneGraphStore(ref.a, {**ref.meta, "dataset": "outro"})):
            with pytest.raises(ValueError):
                align_to_reference(low, bad)
        assert low.conf_transform is None
        align_to_reference(low, ref)
        e_ref, e_low = (build_subgraph_index(s).eligible.mean() for s in (ref, low))
        assert abs(e_low - e_ref) < 0.03
        run_experiments(low, CycleConfig(n_cycles=2, budget=10, init_size=10), include=["random"], out_dir=str(tmp_path))
        saved = json.load(open(tmp_path / "config.json"))["graphs"]
        assert saved == {"sgg": "egtr", "dataset": ref.meta.get("dataset"), "aligned_to": "reltr", "align_topk": 50}
    finally:
        low.conf_transform = None


def test_rank_within_image_orders_edges_per_image():
    from sgal.graphs import rank_within_image
    owner = np.array([0, 0, 0, 1, 1, 2])
    rel_ptr = np.array([0, 3, 5, 6])
    conf = np.array([0.2, 0.9, 0.5, 0.1, 0.7, 0.3])
    assert rank_within_image(owner, rel_ptr, conf).tolist() == [2, 0, 1, 1, 0, 0]


def test_top_per_image_fit_uses_only_the_best_edges_of_each_image(pair):
    from sgal.graphs import _quantile_grid, edge_confidence, rank_within_image
    ref, low = pair
    K = 3
    aligner = QuantileAligner.fit(low, ref, top_per_image=K)
    conf = edge_confidence(ref.a["rel_s_score"], ref.a["rel_p_score"], ref.a["rel_o_score"])
    top = conf[rank_within_image(ref.rel_owner(), ref.rel_ptr, conf) < K]
    assert top.size < conf.size
    assert np.allclose(aligner.reference_knots, np.quantile(top, _quantile_grid()))
    assert aligner.top_per_image == K
    full = QuantileAligner.fit(low, ref, top_per_image=None)
    assert not np.allclose(aligner.reference_knots, full.reference_knots)


def test_extra_low_confidence_edges_inflate_the_alignment_unless_top_per_image_is_used():
    """Gerador com mais arestas de baixa confiança por imagem: ajustar com todas as arestas infla a confiança das melhores."""
    from sgal.graphs import SceneGraph
    rng = np.random.default_rng(0)

    def build(n_extra: int, name: str) -> SceneGraphStore:
        graphs = []
        for _ in range(800):
            top = rng.beta(2, 5, size=10)                                    # as 10 melhores arestas: mesma distribuição
            low = rng.uniform(0.0, 0.02, size=n_extra)                      # arestas de lixo extras no gerador "maior"
            c = np.concatenate([top, low]).astype(np.float32)
            n = c.size
            graphs.append(SceneGraph(np.zeros(n + 1, np.int16), np.ones(n + 1, np.float32), np.zeros(n, np.int16),
                                     np.arange(1, n + 1).astype(np.int16), np.zeros(n, np.int16),
                                     np.ones(n, np.float32), c, np.ones(n, np.float32)))
        st = SceneGraphStore.from_graphs(graphs, [str(i) for i in range(800)], list(range(800)))
        st.meta["sgg"] = name
        return st

    ref, big = build(0, "ref"), build(30, "big")
    cfg = lambda: SubgraphConfig(tau_plus=0.6, band_width=0.1)
    gplus = lambda st: analyze_graph_store(st, cfg()).data["eligibility"]["with_gplus"] / len(st)
    base = gplus(ref)
    big.conf_transform = QuantileAligner.fit(big, ref, top_per_image=None)
    inflated = gplus(big)
    big.conf_transform = QuantileAligner.fit(big, ref, top_per_image=10)
    fixed = gplus(big)
    assert inflated > base + 0.03 and abs(fixed - base) < 0.02


def test_boxplot_stats_of_aligned_top_edges_match_the_reference(pair, tmp_path):
    from sgal.analysis import confidence_box_stats, plot_confidence_boxplot
    ref, low = pair
    low.conf_transform = QuantileAligner.fit(low, ref, reference_name="reltr", top_per_image=3)
    try:
        reps = [analyze_graph_store(ref), analyze_graph_store(low)]
        rows = {(r["sgg"], r["population"]): r for r in confidence_box_stats(reps, top_per_image=3)}
        assert rows[("reltr", "todas")]["n"] == ref.a["rel_p_score"].size
        assert rows[("reltr", "top3")]["n"] < rows[("reltr", "todas")]["n"]
        for p in ("p1", "p25", "p50", "p75", "p99"):                          # população do ajuste: coincide
            assert abs(rows[("egtr", "top3")][p] - rows[("reltr", "top3")][p]) < 0.02
        raw = confidence_box_stats([analyze_graph_store(SceneGraphStore(low.a, low.meta))], top_per_image=3)
        assert raw[1]["p50"] < rows[("reltr", "top3")]["p50"] / 5                # sem alinhamento, escala bem menor
        out = plot_confidence_boxplot(reps, str(tmp_path / "b.png"), top_per_image=3, csv_path=str(tmp_path / "b.csv"))
        assert (tmp_path / "b.png").stat().st_size > 2000 and out.endswith("b.png")
        assert open(tmp_path / "b.csv", encoding="utf-8").read().count("\n") == 5    # cabeçalho e 4 linhas
    finally:
        low.conf_transform = None
