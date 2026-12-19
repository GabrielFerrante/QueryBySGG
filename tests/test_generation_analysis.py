import json
import os

import numpy as np
import pytest

from sgal.analysis import (analyze_dataset, analyze_graph_store, compare_reports, eligibility_fast, gini, head_size,
                           norm_entropy, plot_comparison, plot_report)
from sgal.generation import generate_scene_graphs, subsample_indices
from sgal.graphs import SceneGraphStore, edge_confidence
from sgal.subgraphs import SubgraphConfig, build_subgraph_index
from sgal.testing import FakeSGG, SyntheticImageCaptionDataset, make_synthetic_store


class CountingSGG(FakeSGG):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.n_predicted = 0

    def predict(self, batch):
        self.n_predicted += len(batch)
        return super().predict(batch)


class FlakyDataset(SyntheticImageCaptionDataset):
    def load_image(self, i):
        if i % 5 == 0:
            raise OSError("imagem corrompida")
        return super().load_image(i)


def same_store(a, b):
    assert len(a) == len(b)
    for k in a.a:
        assert np.array_equal(a.a[k], b.a[k]), k


def test_generation_shards_resume_and_alignment(tmp_path):
    ds = SyntheticImageCaptionDataset(n=50)
    out = str(tmp_path / "g")
    sgg = CountingSGG()
    store = generate_scene_graphs(ds, sgg, out, batch_size=7, num_workers=0, shard_size=16, verbose=False)
    assert len(store) == 50 and sgg.n_predicted == 50
    assert store.image_keys.tolist() == ds.image_keys and (store.dataset_index == np.arange(50)).all()
    assert sorted(os.listdir(os.path.join(out, "shards"))) == [f"shard_{i:05d}.npz" for i in range(4)]
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["sgg"] == "fake" and meta["n_images"] == 50 and meta["predicate_names"][0] == "above"
    # retomada: só o shard removido é recalculado, e o resultado é idêntico
    os.remove(os.path.join(out, "shards", "shard_00001.npz"))
    sgg2 = CountingSGG()
    store2 = generate_scene_graphs(ds, sgg2, out, batch_size=7, num_workers=0, shard_size=16, verbose=False)
    assert sgg2.n_predicted == 16
    same_store(store, store2)
    sgg3 = CountingSGG()
    generate_scene_graphs(ds, sgg3, out, batch_size=7, num_workers=0, shard_size=16, verbose=False)
    assert sgg3.n_predicted == 0                                         # nada a refazer


def test_generation_meta_mismatch_and_overwrite(tmp_path):
    ds = SyntheticImageCaptionDataset(n=30)
    out = str(tmp_path / "g")
    generate_scene_graphs(ds, FakeSGG(), out, num_workers=0, shard_size=16, verbose=False)
    with pytest.raises(RuntimeError, match="meta.json"):
        generate_scene_graphs(ds, FakeSGG(), out, indices=np.arange(20), num_workers=0, shard_size=16, verbose=False)
    st = generate_scene_graphs(ds, FakeSGG(), out, indices=np.arange(20), num_workers=0, shard_size=16,
                               overwrite=True, verbose=False)
    assert len(st) == 20


def test_generation_subset_indices_and_workers(tmp_path):
    ds = SyntheticImageCaptionDataset(n=60)
    idx = subsample_indices(60, 25, seed=3)
    assert idx.size == 25 and (np.diff(idx) > 0).all() and (subsample_indices(60, 25, seed=3) == idx).all()
    st = generate_scene_graphs(ds, FakeSGG(), str(tmp_path / "w"), indices=idx, batch_size=4, num_workers=2,
                               shard_size=10, verbose=False)
    assert (st.dataset_index == idx).all() and st.image_keys.tolist() == [ds.image_key(i) for i in idx]
    st0 = generate_scene_graphs(ds, FakeSGG(), str(tmp_path / "w0"), indices=idx, batch_size=4, num_workers=0,
                                shard_size=10, verbose=False)
    same_store(st, st0)                                                  # workers não alteram o resultado


def test_generation_invalid_images_and_transform_guard(tmp_path):
    ds = FlakyDataset(n=20)
    st = generate_scene_graphs(ds, FakeSGG(), str(tmp_path / "f"), num_workers=0, shard_size=8, verbose=False)
    bad = np.arange(20) % 5 == 0
    assert (st.valid == ~bad).all() and (st.n_rel_per_image()[bad] == 0).all()
    assert (st.n_rel_per_image()[~bad] > 0).all()
    idx = build_subgraph_index(st)
    assert not idx.eligible[bad].any()
    with pytest.raises(ValueError, match="transform=None"):
        generate_scene_graphs(SyntheticImageCaptionDataset(n=4, transform=lambda x: x), FakeSGG(), str(tmp_path / "t"),
                              num_workers=0, verbose=False)


def test_store_save_load_roundtrip_without_pickle(tmp_path):
    st = make_synthetic_store(40, seed=2)
    p = str(tmp_path / "s.npz")
    st.save(p)
    back = SceneGraphStore.load(p)
    same_store(st, back)
    assert back.meta["predicate_names"] == st.meta["predicate_names"]
    g0, b0 = st.graph(3), back.graph(3)
    assert np.array_equal(g0.rel_pred, b0.rel_pred) and g0.valid == b0.valid
    both = SceneGraphStore.concat([st, back])
    assert len(both) == 80 and both.graph(43).n_rel == st.graph(3).n_rel


def test_edge_confidence_is_the_product():
    assert abs(edge_confidence(np.array([.8]), np.array([.9]), np.array([.5]))[0] - 0.36) < 1e-12


# ----------------------------------------------------------------------------- análise
@pytest.fixture(scope="module")
def store():
    return make_synthetic_store(1500, seed=5)


@pytest.mark.parametrize("tau,bw", [(0.8, 0.2), (0.7, 0.1), (0.9, 0.3), (0.5, 0.2)])
@pytest.mark.parametrize("free", [(None, None), (0.1, 0.4)])
def test_fast_eligibility_matches_subgraph_index(store, tau, bw, free):
    cfg = SubgraphConfig(tau_plus=tau, band_width=bw, gminus_min=free[0], gminus_max=free[1])
    s = build_subgraph_index(store, cfg).summary()
    f = eligibility_fast(store.confidences(), store.rel_ptr, store.valid, tau, bw, *free)
    assert {k: f[k] for k in ("with_gplus", "with_gminus", "with_both", "eligible")} == \
           {k: s[k] for k in ("with_gplus", "with_gminus", "with_both", "eligible")}


def test_distribution_helpers():
    assert gini(np.array([5, 5, 5, 5])) == pytest.approx(0.0)
    assert gini(np.array([0, 0, 0, 100])) == pytest.approx(0.75)
    assert norm_entropy(np.array([1, 1, 1, 1])) == pytest.approx(1.0)
    assert norm_entropy(np.array([100, 1, 1, 1])) < 0.3
    assert head_size(np.array([80, 10, 5, 5]), 0.8) == 1 and head_size(np.array([40, 40, 10, 10]), 0.8) == 2


def test_graph_report_contents_and_consistency(store, tmp_path):
    rep = analyze_graph_store(store, SubgraphConfig(tau_plus=0.8, band_width=0.2))
    d = rep.data
    assert d["counts"]["n_images"] == 1500 and d["counts"]["frac_empty"] == 0.0
    conf = store.confidences()
    c = d["confidence"]
    assert c["frac_edges_ge_tau_plus"] == pytest.approx((conf >= 0.8).mean())
    assert c["frac_edges_ge_tau_plus"] + c["frac_edges_in_band"] + c["frac_edges_below_band"] == pytest.approx(1.0)
    assert sum(c["hist_edges"]) == conf.size and len(c["bins"]) == len(c["hist_edges"]) + 1
    assert c["percentile_rank_tau_plus"] == pytest.approx(100 * (conf < 0.8).mean())
    mx = np.maximum.reduceat(conf, store.rel_ptr[:-1])
    assert c["frac_images_max_ge_tau_plus"] == pytest.approx((mx >= 0.8).mean())
    # a faixa de varredura inclui o valor configurado e a elegibilidade cai quando tau+ sobe
    sw = d["eligibility_sweep"]
    assert [s["tau_plus"] for s in sw][:2] == [0.5, 0.6] and sw[0]["with_gplus"] >= sw[-1]["with_gplus"]
    assert d["eligibility"]["eligible"] == build_subgraph_index(store).summary()["eligible"]
    # predicados e assinaturas
    assert d["predicates"]["top"][0]["share"] >= d["predicates"]["top"][-1]["share"]
    assert 0 <= d["signatures"]["singleton_share"] <= 1 and d["signatures"]["n_distinct"] > 0
    assert 0 <= d["signatures"]["plural_potential"] <= 1
    # serialização
    p = str(tmp_path / "r.json")
    rep.save_json(p)
    back = json.load(open(p))
    assert back["dataset"] == "synthetic" and back["confidence"]["edges"]["n"] == conf.size
    assert "eligible_%" in rep.kpis() and "synthetic/fake" in compare_reports([rep, rep])
    assert "synthetic / fake" in rep.to_text()


def test_plots_are_written(store, tmp_path):
    rep = analyze_graph_store(store)
    paths = plot_report(rep, str(tmp_path / "p"))
    assert len(paths) == 3 and all(os.path.getsize(p) > 2000 for p in paths)
    assert os.path.getsize(plot_comparison([rep, rep], str(tmp_path / "c.png"))) > 2000


def test_analyze_dataset(tmp_path):
    ds = SyntheticImageCaptionDataset(n=30, size=24)
    r = analyze_dataset(ds, max_images=10)
    assert r["n_images"] == 30 and r["n_sampled"] == 10
    assert r["captions_per_image"]["mean"] == 2 and r["width_px"]["mean"] == 24 and r["frac_without_caption"] == 0
    assert r["caption_words"]["mean"] == 4 and r["frac_unreadable_in_sample"] == 0
    full = analyze_dataset(ds)                                           # padrão: lê tudo
    assert full["n_sampled"] == 30 == full["n_images"]


def test_pipeline_end_to_end(tmp_path):
    """Geração de grafos, análise e ciclos de seleção encadeados (dados sintéticos de teste)."""
    from sgal.cycle import CycleConfig
    from sgal.experiments import run_experiments
    ds = SyntheticImageCaptionDataset(n=400)
    st = generate_scene_graphs(ds, FakeSGG(seed=0), str(tmp_path / "graphs"), batch_size=16, num_workers=0,
                               shard_size=256, verbose=False)
    analyze_graph_store(st, SubgraphConfig()).save_json(str(tmp_path / "report.json"))
    res = run_experiments(st, CycleConfig(n_cycles=4, budget=25, init_size=25), seeds=(0, 1), dataset=ds,
                          out_dir=str(tmp_path / "runs"))
    assert set(res) == {"random", "sg_soft_triple", "sg_hard_triple", "sg_soft_mean", "sg_soft_nbr", "sg_soft_static"}
    cov = {n: np.mean([L.records[L.n_cycles].metrics["cov_all"] for L in r.values()]) for n, r in res.items()}
    assert cov["sg_soft_triple"] > cov["random"]
    assert os.path.exists(tmp_path / "runs" / "metrics.csv") and os.path.exists(tmp_path / "report.json")


def test_cycle_plots(tmp_path):
    from sgal.cycle import CycleConfig
    from sgal.experiments import run_experiments
    from sgal.plots import aggregate, load_metrics_csv, plot_all
    st = make_synthetic_store(300, seed=1)
    run_experiments(st, CycleConfig(n_cycles=3, budget=15, init_size=15), seeds=[0, 1], out_dir=str(tmp_path / "r"))
    rows = load_metrics_csv(str(tmp_path / "r" / "metrics.csv"))
    a = aggregate(rows, "cov_all")["sg_soft_triple"]
    assert a["cycle"].tolist() == [0, 1, 2, 3] and (a["n_seeds"] == 2).all()
    paths = plot_all(str(tmp_path / "r"), str(tmp_path / "f"), title="t", formats=("png", "pdf"))
    names = {os.path.basename(p) for p in paths}
    assert {"panel.png", "panel.pdf", "cov_all.png", "gain_cov_all.png", "overlap_jaccard.png",
            "final_summary.csv"} <= names
    assert all(os.path.getsize(p) > 1500 for p in paths if p.endswith((".png", ".pdf")))
    j = np.loadtxt(str(tmp_path / "f" / "overlap_jaccard.csv"), delimiter=",", skiprows=1, usecols=range(1, 7))
    assert np.allclose(np.diag(j), 1.0) and np.allclose(j, j.T)


def test_coverage_plots_and_run_dir_name(tmp_path):
    import csv as _csv
    from sgal.cycle import CycleConfig
    from sgal.experiments import run_dir_name, run_experiments
    from sgal.plots import aggregate, load_metrics_csv, plot_coverage
    st = make_synthetic_store(300, seed=1)
    st.meta.update(dataset="coco", sgg="egtr")
    cyc = CycleConfig(n_cycles=3, budget=15, init_size=15)
    assert run_dir_name(st, cyc) == "coco_egtr_tau0.8_bw0.2_c3_b15_i15"
    assert run_dir_name(st, cyc, SubgraphConfig(tau_plus=0.7, gminus_min=0.4)) == "coco_egtr_tau0.7_bw0.2_gm0.4-0.7_c3_b15_i15"
    run_experiments(st, cyc, seeds=[0, 1], out_dir=str(tmp_path / "r"))
    rows = load_metrics_csv(str(tmp_path / "r" / "metrics.csv"))
    paths = plot_coverage(rows, str(tmp_path / "f"), title="coco, egtr")
    assert {os.path.basename(p) for p in paths} == {"cobertura.png", "cobertura_final.png", "cobertura_ultimos_ciclos.png"}
    assert all(os.path.getsize(p) > 2000 for p in paths)
    curves = list(_csv.DictReader(open(tmp_path / "f" / "cobertura_curvas.csv", encoding="utf-8")))
    assert {r["metric"] for r in curves} == {"cov_all", "gain_cov_all", "cov_plus", "cov_minus", "F_coverage", "n_new_sigs"}
    assert "0" not in {r["cycle"] for r in curves if r["metric"] == "n_new_sigs"}      # sem a base inicial
    soft = aggregate(rows, "cov_all")["sg_soft_triple"]["mean"][-1]
    rnd = aggregate(rows, "cov_all")["random"]["mean"][-1]
    row = {(r["metric"], r["variant"], r["cycle"]): r for r in curves}
    assert abs(float(row[("cov_all", "sg_soft_triple", "3")]["mean"]) - 100 * soft) < 1e-6      # em porcentagem
    assert abs(float(row[("gain_cov_all", "sg_soft_triple", "3")]["mean"]) - 100 * (soft - rnd)) < 1e-6
    final = list(_csv.DictReader(open(tmp_path / "f" / "cobertura_final.csv", encoding="utf-8")))
    assert len(final) == 3 * 6 and {r["metric"] for r in final} == {"cov_all", "cov_plus", "cov_minus"}
    last = list(_csv.DictReader(open(tmp_path / "f" / "cobertura_ultimos_ciclos.csv", encoding="utf-8")))
    assert {r["cycle"] for r in last} == {"2", "3"} and "fill_frac" in {r["metric"] for r in last}
    paired = list(_csv.DictReader(open(tmp_path / "f" / "comparacao_pareada.csv", encoding="utf-8")))
    assert {r["alternative"] for r in paired} == {"random", "sg_hard_triple", "sg_soft_mean", "sg_soft_nbr", "sg_soft_static"}
    assert {r["stat"] for r in paired} == {"aulc", "final"} and all(r["n_seeds"] == "2" for r in paired)


def test_compare_datasets(tmp_path):
    from sgal.analysis import compare_datasets
    a = analyze_dataset(SyntheticImageCaptionDataset(n=20, size=24))
    b = analyze_dataset(SyntheticImageCaptionDataset(n=40, size=32))
    t = compare_datasets({"pequeno": a, "grande": b}, str(tmp_path / "d.csv"))
    assert "pequeno" in t.splitlines()[0] and "grande" in t.splitlines()[0]
    rows = {l.split()[0]: l for l in t.splitlines()[1:]}
    assert rows["imagens"].split()[-2:] == ["20", "40"]
    import csv as _csv
    got = list(_csv.reader(open(tmp_path / "d.csv", encoding="utf-8")))
    assert got[0] == ["metrica", "pequeno", "grande"] and got[1][1:] == ["20", "40"]


def test_analysis_dir_name_depends_on_thresholds():
    from sgal.analysis import analysis_dir_name
    assert analysis_dir_name(SubgraphConfig()) == "tau0.8_bw0.2"
    assert analysis_dir_name(SubgraphConfig(tau_plus=0.7, band_width=0.15)) == "tau0.7_bw0.15"
    assert analysis_dir_name(SubgraphConfig(gminus_min=0.3, gminus_max=0.5)) == "tau0.8_bw0.2_gm0.3-0.5"
    assert analysis_dir_name(SubgraphConfig(gminus_min=0.3)) == "tau0.8_bw0.2_gm0.3-0.8"     # limite superior padrão: tau+
