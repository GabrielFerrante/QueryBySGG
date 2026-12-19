import numpy as np
import pytest

from helpers import mk_graph, mk_store
from sgal.strategies import RandomStrategy, SceneGraphStrategy, gather_ptr, harmonic
from sgal.subgraphs import SubgraphConfig, build_subgraph_index
from sgal.testing import make_synthetic_store


@pytest.fixture(scope="module")
def store():
    return make_synthetic_store(600, seed=3)


@pytest.fixture(scope="module")
def index(store):
    return build_subgraph_index(store, SubgraphConfig())


def naive_greedy(strategy, cand, budget, rng):
    """Referência ingênua: recalcula todos os escores a cada passo (mesmo critério de desempate)."""
    ix = strategy.index
    elig = cand[ix.eligible[cand]]
    ranks = np.empty(elig.size, dtype=np.int64)
    ranks[rng.permutation(elig.size)] = np.arange(elig.size)
    work = strategy.counts.copy()
    remaining = dict(zip(elig.tolist(), ranks.tolist()))
    sel, scores = [], []
    while remaining and len(sel) < budget:
        best = None
        for img, rk in remaining.items():
            sc = strategy._score_one(img, work)
            if sc is None:
                continue
            if best is None or (-sc, rk) < best[0]:
                best = ((-sc, rk), img, sc)
        if best is None:
            break
        _, img, sc = best
        sel.append(img); scores.append(sc)
        a, b = ix.sig_ptr[img], ix.sig_ptr[img + 1]
        work[ix.sig_ids[a:b]] += ix.sig_w[a:b]
        del remaining[img]
    return sel, scores


@pytest.mark.parametrize("penalty", ["soft", "hard"])
@pytest.mark.parametrize("score_mode", ["sum", "mean"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lazy_greedy_equals_naive_greedy(index, penalty, score_mode, seed):
    assert (index.sig_w < 1).any()                            # há massas fracionárias no cenário
    strat = SceneGraphStrategy(index, penalty, score_mode=score_mode)
    rng0 = np.random.default_rng(100 + seed)
    base = rng0.choice(index.n_images, 80, replace=False)
    strat.commit(base)
    cand = np.setdiff1d(np.arange(index.n_images), base)
    res = strat.select(cand, 60, np.random.default_rng(seed))
    sel, scores = naive_greedy(strat, cand, 60, np.random.default_rng(seed))
    n = res.n_scored
    assert res.indices[:n].tolist() == sel[:n]
    assert np.allclose(res.scores[:n], scores[:n])
    assert n == len(sel)


def test_select_does_not_mutate_counts_and_commit_does(index):
    strat = SceneGraphStrategy(index, "soft")
    before = strat.counts.copy()
    res = strat.select(np.arange(index.n_images), 50, np.random.default_rng(0))
    assert (strat.counts == before).all()
    strat.commit(res.indices)
    expected = np.zeros_like(before)
    for i in res.indices:
        a, b = index.sig_ptr[i], index.sig_ptr[i + 1]
        expected[index.sig_ids[a:b]] += index.sig_w[a:b]
    assert np.allclose(strat.counts, expected)


def test_budget_unique_subset_and_determinism(index):
    cand = np.arange(10, 500)
    for strat in (SceneGraphStrategy(index, "soft"), SceneGraphStrategy(index, "hard"),
                  RandomStrategy()):
        r1 = strat.select(cand, 70, np.random.default_rng(5))
        r2 = strat.select(cand, 70, np.random.default_rng(5))
        r3 = strat.select(cand, 70, np.random.default_rng(6))
        assert r1.indices.size == 70 == np.unique(r1.indices).size
        assert np.isin(r1.indices, cand).all()
        assert (r1.indices == r2.indices).all()
        assert not (r1.indices == r3.indices).all()
        assert r1.n_scored + r1.n_random_fill == 70


def test_hard_rule_only_novel_images_are_scored(index):
    strat = SceneGraphStrategy(index, "hard")
    base = np.random.default_rng(1).choice(index.n_images, 100, replace=False)
    strat.commit(base)
    cand = np.setdiff1d(np.arange(index.n_images), base)
    res = strat.select(cand, 150, np.random.default_rng(2))
    work = strat.counts.copy()
    for img in res.indices[:res.n_scored]:
        a, b = index.sig_ptr[img], index.sig_ptr[img + 1]
        ids = index.sig_ids[a:b]
        assert (work[ids] == 0).all(), "imagem pontuada tinha assinatura já presente"
        work[ids] += index.sig_w[a:b]


def test_fill_comes_from_ineligible_images_when_eligible_run_out(store, index):
    elig = np.flatnonzero(index.eligible)
    inel = np.flatnonzero(~index.eligible)
    cand = np.concatenate([elig[:5], inel[:40]])
    res = SceneGraphStrategy(index, "soft").select(cand, 30, np.random.default_rng(0))
    assert res.n_scored == 5 and res.n_random_fill == 25
    assert set(res.indices[:5].tolist()) == set(elig[:5].tolist())
    assert np.isin(res.indices[5:], inel).all()
    assert (res.scores[5:] == 0).all()


def test_hard_fill_never_uses_rejected_images(index):
    strat = SceneGraphStrategy(index, "hard")
    elig, inel = np.flatnonzero(index.eligible)[:300], np.flatnonzero(~index.eligible)[:10]
    res = strat.select(np.concatenate([elig, inel]), 300, np.random.default_rng(0))
    assert res.info["n_rejected_hard"] > 10                        # a regra dura esgota a novidade
    assert res.n_random_fill == 10 and np.isin(res.indices[res.n_scored:], inel).all()
    assert res.indices.size == res.n_scored + 10 < 300             # o lote fica menor que o orçamento


def test_soft_prefers_novel_signatures(index):
    strat = SceneGraphStrategy(index, "soft")
    strat.commit(np.arange(0, 200))
    cand = np.arange(200, index.n_images)
    res = strat.select(cand, 40, np.random.default_rng(0))
    rnd = RandomStrategy().select(cand, 40, np.random.default_rng(0))
    def new_sigs(sel):
        seen = set(index.sig_ids[gather_ptr(index.sig_ptr, np.arange(0, 200))].tolist())
        got = set(index.sig_ids[gather_ptr(index.sig_ptr, sel)].tolist())
        return len(got - seen)
    assert new_sigs(res.indices) > new_sigs(rnd.indices)


def test_invalid_penalty():
    with pytest.raises(ValueError):
        SceneGraphStrategy(build_subgraph_index(make_synthetic_store(20)), "x")


def test_harmonic_interpolation():
    k = np.arange(50)
    assert np.allclose(harmonic(k), [sum(1.0 / j for j in range(1, i + 1)) for i in k])
    x = np.linspace(0, 40, 4001)
    h = harmonic(x)
    assert (np.diff(h) > 0).all() and np.diff(h).max() <= 0.01 + 1e-12              # crescente e contínua
    for m in (0.25, 1.0):
        gain = harmonic(x + m) - harmonic(x)
        assert (gain >= 0).all() and (np.diff(gain) <= 1e-12).all()                 # não aumenta com a contagem


def test_numeric_example_from_pseudo_algorithm():
    s1, s2 = (1, 1, 2), (3, 2, 4)
    graphs = [mk_graph([(*s1, 0.9)]), mk_graph([(*s1, 0.9)]),               # base: n_R(s1) = 2
              mk_graph([(*s1, 0.9), (*s2, 0.7)]), mk_graph([(*s1, 0.9)])]   # candidatas A e B
    strat = SceneGraphStrategy(build_subgraph_index(mk_store(graphs)), "soft")
    strat.commit(np.array([0, 1]))
    assert strat._score_one(3, strat.counts) == pytest.approx(1 / 3)
    res = strat.select(np.array([2, 3]), 2, np.random.default_rng(0))
    assert res.indices.tolist() == [2, 3] and res.scores == pytest.approx([4 / 3, 0.25])


def test_counts_accumulate_masses_and_mean_score():
    s1, s2 = (1, 1, 2), (3, 2, 4)
    graphs = [mk_graph([(*s1, 0.9), (*s2, 0.9)]),                           # massa 0,5 em cada assinatura
              mk_graph([(*s1, 0.9)]), mk_graph([(*s1, 0.9)])]
    ix = build_subgraph_index(mk_store(graphs))
    soft = SceneGraphStrategy(ix, "soft")
    soft.commit(np.array([0]))
    assert soft.counts.tolist() == [0.5, 0.5]
    assert soft._score_one(1, soft.counts) == pytest.approx(0.75)           # H(1,5) - H(0,5)
    assert SceneGraphStrategy(ix, score_mode="mean")._score_one(0, np.zeros(2)) == pytest.approx(0.5)
    cand, rng = np.array([1, 2]), np.random.default_rng
    assert SceneGraphStrategy(ix).select(cand, 2, rng(0)).scores == pytest.approx([1.0, 0.5])
    for bad in (dict(score_mode="x"), dict(penalty="none")):          # sempre há alguma penalização
        with pytest.raises(ValueError):
            SceneGraphStrategy(ix, **bad)


def test_gather_ptr():
    ptr = np.array([0, 2, 2, 5, 6])
    assert gather_ptr(ptr, np.array([0, 2])).tolist() == [0, 1, 2, 3, 4]
    assert gather_ptr(ptr, np.array([1])).tolist() == []
    assert gather_ptr(ptr, np.array([3, 0])).tolist() == [5, 0, 1]


def test_static_counts_take_top_scores_without_batch_update(index):
    strat = SceneGraphStrategy(index, "soft", counts="static")
    strat.commit(np.arange(0, 100))
    cand = np.arange(100, index.n_images)
    res = strat.select(cand, 50, np.random.default_rng(4))
    elig = cand[index.eligible[cand]]                      # referência: escores com n_R, desempate pela mesma ordem
    ranks = np.empty(elig.size, dtype=np.int64)
    ranks[np.random.default_rng(4).permutation(elig.size)] = np.arange(elig.size)
    sc, _ = strat._scores_for(elig, strat.counts)
    order = sorted(range(elig.size), key=lambda i: (-round(float(sc[i]), 12), ranks[i]))[:50]
    assert res.indices[:res.n_scored].tolist() == elig[order].tolist()
    s1, s2, s3 = (1, 1, 2), (3, 2, 4), (5, 3, 6)
    graphs = [mk_graph([(*s2, 0.9), (*s3, 0.9)]),                           # base: massa 0,5 em s2
              mk_graph([(*s1, 0.9)]), mk_graph([(*s1, 0.9)]), mk_graph([(*s2, 0.9)])]
    ix = build_subgraph_index(mk_store(graphs))
    picks = {}
    for mode in ("incremental", "static"):
        st = SceneGraphStrategy(ix, "soft", counts=mode)
        st.commit(np.array([0]))
        picks[mode] = set(st.select(np.array([1, 2, 3]), 2, np.random.default_rng(0)).indices.tolist())
    assert picks["static"] == {1, 2}                       # escores 1, 1 e 0,75: repete s1 no lote
    assert picks["incremental"] in ({1, 3}, {2, 3})        # após a 1ª, a outra com s1 cai para 0,5
    with pytest.raises(ValueError):
        SceneGraphStrategy(index, "soft", counts="nope")
