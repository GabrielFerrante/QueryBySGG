import numpy as np
import pytest

from sgal import (ActiveLearningLoop, CoverageMetrics, CycleConfig, LabelLedger, Oracle, RandomStrategy,
                  SceneGraphStrategy, SubgraphConfig, build_subgraph_index, build_variants, cycle_batch,
                  labeled_images, run_experiments)
from sgal.strategies import harmonic
from sgal.testing import SyntheticImageCaptionDataset, make_synthetic_store


@pytest.fixture(scope="module")
def store():
    return make_synthetic_store(800, seed=4)


def test_ledger_registration_and_queries():
    led = LabelLedger(20, budget=4)
    led.register_initial([3, 1])
    r = led.register_cycle(1, [5, 6, 7, 8], [5, 7], scores=[1, 1, 1, 1])
    assert r.rejected.tolist() == [6, 8]
    led.register_cycle(2, [0, 6], [0, 6])
    assert led.labeled_indices().tolist() == [3, 1, 5, 7, 0, 6]            # ordem de aquisição
    assert labeled_images(led, 1).tolist() == [3, 1, 5, 7]
    assert cycle_batch(led, 0).tolist() == [3, 1]
    assert cycle_batch(led, 1, "selected").tolist() == [5, 6, 7, 8]
    assert cycle_batch(led, 1, "rejected").tolist() == [6, 8]
    assert led.cycle_of_image(7) == 1 and led.cycle_of_image(6) == 2 and led.cycle_of_image(9) == -1
    assert led.sizes() == [2, 4, 6]
    assert 8 in led.unlabeled_indices() and 5 not in led.unlabeled_indices()
    led.assert_consistent()


def test_ledger_rejects_invalid_operations():
    led = LabelLedger(10, budget=3)
    led.register_initial([0, 1])
    with pytest.raises(RuntimeError):
        led.register_initial([2])
    with pytest.raises(ValueError):
        led.register_cycle(2, [2], [2])                                      # fora de ordem
    with pytest.raises(ValueError):
        led.register_cycle(1, [2, 3, 4, 5], [2])                             # estoura o orçamento
    with pytest.raises(ValueError):
        led.register_cycle(1, [2, 2], [2])                                   # repetida
    with pytest.raises(ValueError):
        led.register_cycle(1, [0, 2], [0, 2])                                # já rotulada
    with pytest.raises(ValueError):
        led.register_cycle(1, [2, 3], [2, 4])                                # aceita sem ter sido selecionada
    with pytest.raises(IndexError):
        led.register_cycle(1, [10], [10])
    assert led.n_cycles == 0 and led.labeled_indices().tolist() == [0, 1]    # nenhum estado parcial


def test_ledger_save_load_roundtrip(tmp_path):
    led = LabelLedger(30, budget=5)
    led.register_initial([4, 9], metrics={"cov_all": 0.1})
    led.register_cycle(1, [1, 2, 3], [1, 3], scores=[2.0, 1.0, 0.5], n_scored=2, n_random_fill=1, metrics={"x": 1.0})
    p = tmp_path / "led.json"
    led.save(str(p))
    back = LabelLedger.load(str(p))
    assert back.labeled_indices().tolist() == led.labeled_indices().tolist()
    assert back.records[1].scores.tolist() == [2.0, 1.0, 0.5] and back.records[1].n_random_fill == 1
    assert back.initial_metrics == {"cov_all": 0.1}
    back.assert_consistent()


def make_loop(store, strat, cfg, balancer=None, dataset=None):
    ref = build_subgraph_index(store, SubgraphConfig())
    oracle = Oracle(dataset, store.dataset_index) if dataset is not None else None
    return ActiveLearningLoop(strat, len(store), cfg, oracle, balancer, CoverageMetrics(ref))


def test_loop_end_to_end_and_budget(store):
    cfg = CycleConfig(n_cycles=6, budget=40, init_size=30, seed=1)
    idx = build_subgraph_index(store)
    led = make_loop(store, SceneGraphStrategy(idx), cfg).run()
    assert led.n_cycles == 6 and led.sizes() == [30 + 40 * k for k in range(7)]
    for k in range(1, 7):
        b = led.batch_of_cycle(k)
        assert b.size == 40 and np.unique(b).size == 40
        assert (led.cycle_of[b] == k).all()
    led.assert_consistent()
    m = led.records[6].metrics
    assert 0 < m["cov_all"] <= 1 and m["n_selected"] == 40 and m["n_accepted"] == 40


def test_same_initial_base_across_strategies_and_seeds(store):
    idx = build_subgraph_index(store)
    cfg = CycleConfig(n_cycles=1, budget=20, init_size=25, seed=7)
    a = make_loop(store, SceneGraphStrategy(idx), cfg).run()
    b = make_loop(store, RandomStrategy(), cfg).run()
    c = make_loop(store, RandomStrategy(), CycleConfig(n_cycles=1, budget=20, init_size=25, seed=8)).run()
    assert (a.initial == b.initial).all() and not (a.initial == c.initial).all()


def test_reproducible_runs(store):
    idx = build_subgraph_index(store)
    cfg = CycleConfig(n_cycles=4, budget=30, init_size=20, seed=3)
    a = make_loop(store, SceneGraphStrategy(idx), cfg).run()
    b = make_loop(store, SceneGraphStrategy(idx), cfg).run()
    for k in range(5):
        assert (a.batch_of_cycle(k) == b.batch_of_cycle(k)).all()


def test_balancer_removes_images_that_return_to_pool(store):
    idx = build_subgraph_index(store)
    strat = SceneGraphStrategy(idx, "soft")
    cfg = CycleConfig(n_cycles=3, budget=40, init_size=20, seed=2)

    def balancer(sel):
        return sel[1::2]                                   # remove metade (inclui a de maior escore)

    loop = make_loop(store, strat, cfg, balancer)
    led = loop.initialize()
    all_rejected = []
    for k in range(1, 4):
        rec = loop.step()
        assert rec.accepted.size == 20 and rec.rejected.size == 20
        assert (led.cycle_of[rec.rejected] == -1).all()    # logo após o ciclo, continuam não rotuladas
        assert np.isin(rec.rejected, led.unlabeled_indices()).all()
        all_rejected.append(rec.rejected)
    # voltaram ao pool e foram reselecionadas depois (a de maior escore continua sendo a melhor)
    assert (led.cycle_of[all_rejected[0]] > 1).any()
    # contagens da estratégia = apenas imagens aceitas (base inicial + aceitas)
    expected = np.zeros_like(strat.counts)
    for i in led.labeled_indices():
        a, b = idx.sig_ptr[i], idx.sig_ptr[i + 1]
        expected[idx.sig_ids[a:b]] += idx.sig_w[a:b]
    assert np.allclose(strat.counts, expected)
    led.assert_consistent()


def test_oracle_reveals_true_labels_after_selection(store):
    ds = SyntheticImageCaptionDataset(n=len(store))
    cfg = CycleConfig(n_cycles=2, budget=10, init_size=5, seed=0)
    led = make_loop(store, SceneGraphStrategy(build_subgraph_index(store)), cfg, dataset=ds).run()
    labeled = led.labeled_indices()
    assert sorted(led.labels) == sorted(labeled.tolist())              # só imagens rotuladas têm rótulo
    for i in labeled:
        rec = led.labels[int(i)]
        assert rec.captions == ds.captions(int(i)) and rec.image_key == ds.image_key(int(i))
    assert not any(int(i) in led.labels for i in led.unlabeled_indices())


def test_loop_validates_pool_size(store):
    with pytest.raises(ValueError):
        ActiveLearningLoop(RandomStrategy(), 10, CycleConfig(budget=8, init_size=5))


def test_pool_exhaustion_stops_gracefully():
    st = make_synthetic_store(45, seed=0)
    led = make_loop(st, RandomStrategy(), CycleConfig(n_cycles=10, budget=20, init_size=10, seed=0)).run()
    assert led.n_cycles == 2 and led.sizes() == [10, 30, 45] and led.unlabeled_indices().size == 0
    assert led.records[2].accepted.size == 15                              # último lote parcial


def test_run_experiments_writes_outputs(store, tmp_path):
    ds = SyntheticImageCaptionDataset(n=len(store))
    res = run_experiments(store, CycleConfig(n_cycles=3, budget=25, init_size=20), seeds=[0, 1], dataset=ds,
                          out_dir=str(tmp_path), include=["random", "sg_soft_triple", "sg_hard_triple"])
    assert set(res) == {"random", "sg_soft_triple", "sg_hard_triple"} and set(res["random"]) == {0, 1}
    assert (tmp_path / "metrics.csv").exists() and (tmp_path / "ledger_sg_soft_triple_seed1.json").exists()
    rows = (tmp_path / "metrics.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + 3 * 2 * 4                                       # 3 variantes x 2 sementes x (ciclos 0..3)
    last = res["sg_soft_triple"][0].records[3].metrics
    assert {"F_coverage", "fill_frac", "ineligible_frac_pool", "select_seconds"} <= set(last)
    # a base inicial é idêntica entre variantes
    assert (res["random"][0].initial == res["sg_soft_triple"][0].initial).all()


def test_build_variants_contents(store):
    names = list(build_variants(store))
    assert names == ["random", "sg_soft_triple", "sg_hard_triple", "sg_soft_mean", "sg_soft_nbr", "sg_soft_static"]
    with pytest.raises(KeyError):
        build_variants(store, include=["nope"])


def test_coverage_metrics_definitions(store):
    ref = build_subgraph_index(store)
    cm = CoverageMetrics(ref)
    m0 = cm.update(np.array([], dtype=np.int64))
    assert m0["cov_all"] == 0 and np.isnan(m0["redundancy"])
    elig = np.flatnonzero(ref.eligible)
    m1 = cm.update(elig[:50])
    m2 = cm.update(elig[:50])                                               # mesmas imagens: nada novo
    assert m1["n_new_sigs"] > 0 and m2["n_new_sigs"] == 0 and m2["redundancy"] == 1.0
    assert m2["cov_all"] == m1["cov_all"] and m1["eligible_frac_batch"] == 1.0
    assert m1["repeat_rate"] == 0.0 and m2["repeat_rate"] == 1.0
    occ = {}
    for i in elig[:50]:
        for s in ref.sigs_of(int(i))[0].tolist():
            occ[s] = occ.get(s, 0) + 1
    assert m1["intra_repeat_rate"] == pytest.approx(np.mean([n > 1 for n in occ.values()]))
    assert CoverageMetrics(ref).update(elig)["intra_repeat_rate"] > 0
    mass = np.zeros(ref.n_signatures)
    for i in np.concatenate([elig[:50], elig[:50]]):
        ids, w = ref.sigs_of(int(i))
        mass[ids] += w
    assert m2["F_coverage"] == pytest.approx(harmonic(mass).sum()) and m2["n_covered_sigs"] == (mass > 0).sum()
    cm_all = CoverageMetrics(ref)
    assert cm_all.update(np.arange(ref.n_images))["cov_all"] == 1.0
    with pytest.raises(ValueError):
        CoverageMetrics(build_subgraph_index(store, SubgraphConfig(signature="triple_nbr")))
