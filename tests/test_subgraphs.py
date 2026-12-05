import numpy as np
import pytest

from helpers import mk_graph, mk_store
from sgal.graphs import SceneGraph
from sgal.subgraphs import ROLE_MINUS, ROLE_PLUS, SubgraphConfig, build_subgraph_index
from sgal.testing import make_synthetic_store
from sgal.vocab import VG150_OBJECTS, VG150_PREDICATES


def one(edges, **cfg):
    store = mk_store([mk_graph(edges)])
    idx = build_subgraph_index(store, SubgraphConfig(**cfg))
    ids, w = idx.sigs_of(0)
    roles = idx.sig_role[idx.sig_ptr[0]:idx.sig_ptr[1]]
    return idx, ids, w, roles


def test_single_edge_rules():
    idx, ids, w, roles = one([(1, 2, 3, 0.95)])
    assert idx.has_plus[0] and not idx.has_minus[0] and ids.size == 1 and w[0] == 1.0
    idx, *_ = one([(1, 2, 3, 0.65)])          # dentro da faixa de g-: vira g+
    assert idx.has_plus[0] and not idx.has_minus[0]
    idx, *_ = one([(1, 2, 3, 0.55)])          # abaixo do limite inferior: descartada
    assert not idx.eligible[0]
    idx, *_ = one([(1, 2, 3, 0.60)])          # limite inferior inclusivo
    assert idx.has_plus[0]


def test_multi_edge_weighted_mean():
    edges = [(1, 1, 2, 0.95), (3, 2, 4, 0.91), (5, 3, 6, 0.68), (7, 4, 8, 0.55)]
    idx, ids, w, roles = one(edges)                          # weighted_mean (padrão)
    assert idx.has_plus[0] and idx.has_minus[0] and ids.size == 3
    plus = [(i, x) for i, x, r in zip(ids, w, roles) if r & ROLE_PLUS]
    assert len(plus) == 2 and abs(sum(x for _, x in plus) - 1.0) < 1e-12
    wmap = {idx.vocab[i][2]: x for i, x in plus}              # chave: predicado
    assert abs(wmap[1] - 0.95 / (0.95 + 0.91)) < 1e-6 and abs(wmap[2] - 0.91 / (0.95 + 0.91)) < 1e-6
    minus = [(idx.vocab[i], x) for i, x, r in zip(ids, w, roles) if r & ROLE_MINUS]
    assert minus == [((0, 5, 3, 6), 1.0)]


def test_no_gplus_only_gminus_lowest_in_band():
    idx, ids, w, roles = one([(1, 1, 2, 0.70), (3, 2, 4, 0.65), (5, 3, 6, 0.30)])
    assert not idx.has_plus[0] and idx.has_minus[0]
    assert [idx.vocab[i][2] for i in ids] == [2]              # a de menor confiança na faixa (0,65)
    idx, *_ = one([(1, 1, 2, 0.5), (3, 2, 4, 0.3)])
    assert not idx.eligible[0]


def test_gminus_is_lowest_in_band_and_excludes_gplus():
    idx, ids, w, roles = one([(1, 1, 2, 0.9), (3, 2, 4, 0.75), (5, 3, 6, 0.62), (7, 4, 8, 0.2)])
    minus = [idx.vocab[i][2] for i, r in zip(ids, roles) if r & ROLE_MINUS]
    assert minus == [3]


def test_gminus_tie_is_a_fixed_draw_per_image():
    store = mk_store([mk_graph([(1, 1, 2, 0.7), (3, 2, 4, 0.7)])] * 40)
    pick = lambda seed: [int(x) for x in build_subgraph_index(store, SubgraphConfig(tie_seed=seed)).sig_ids]
    assert pick(42) == pick(42) and len(set(pick(42))) == 2     # fixo por semente, e as duas arestas aparecem
    assert pick(42) != pick(43)


def test_tau_low_is_exact_and_masses_are_bounded():
    assert SubgraphConfig().tau_low == 0.6
    ix = build_subgraph_index(make_synthetic_store(300, seed=1))
    assert (ix.sig_w > 0).all() and (ix.sig_w <= 1).all()


def test_same_signature_in_both_roles_counts_once():
    idx, ids, w, roles = one([(1, 5, 2, 0.9), (1, 5, 2, 0.7)])
    assert ids.size == 1 and roles[0] == (ROLE_PLUS | ROLE_MINUS) and w[0] == 1.0


def test_invalid_and_empty_graphs_are_ineligible():
    store = mk_store([mk_graph([]), SceneGraph.empty(valid=False), mk_graph([(1, 1, 2, 0.9)])])
    idx = build_subgraph_index(store)
    assert idx.eligible.tolist() == [False, False, True]


def test_confidence_is_the_triplet_product():
    g = mk_graph([(1, 1, 2, 0.9)])
    g.rel_s_score[:] = 0.8; g.rel_o_score[:] = 0.8              # 0,9 no predicado, 0,576 na tripla
    assert not build_subgraph_index(mk_store([g])).eligible[0]


def test_free_gminus_band():
    edges = [(1, 1, 2, 0.9), (3, 2, 4, 0.7), (5, 3, 6, 0.4), (7, 4, 8, 0.3), (9, 5, 10, 0.2)]
    def minus(**cfg):
        idx, ids, _, roles = one(edges, **cfg)
        return [idx.vocab[i][2] for i, r in zip(ids, roles) if r & ROLE_MINUS]
    assert minus() == [2]                                                 # faixa colada em g+: [0,6; 0,8)
    assert minus(gminus_min=0.3, gminus_max=0.5) == [4]                   # inferior inclusivo
    assert minus(gminus_min=0.2, gminus_max=0.3) == [5]                   # superior exclusivo
    assert minus(gminus_min=0.5, gminus_max=0.65) == []
    assert minus(band_width=0.8) == [5]                                   # sem faixa: a de menor confiança
    for c in (0.95, 0.45, 0.01):                                          # aresta única: sem limiar, sempre g+
        idx = one([(1, 1, 2, c)], gminus_min=0.2, gminus_max=0.5)[0]
        assert idx.has_plus[0] and not idx.has_minus[0]
    store = make_synthetic_store(300, seed=1)                             # as duas formas de g- sem faixa coincidem
    a, b = (build_subgraph_index(store, SubgraphConfig(signature="triple_nbr", **cfg))
            for cfg in (dict(band_width=0.8), dict(gminus_min=0.0)))
    assert a.vocab == b.vocab and all(np.array_equal(getattr(a, k), getattr(b, k))
                                      for k in ("sig_ptr", "sig_ids", "sig_w", "sig_role"))
    for bad in (dict(gminus_min=0.5, gminus_max=0.5), dict(gminus_max=0.9), dict(gminus_min=-0.1)):
        with pytest.raises(ValueError):
            SubgraphConfig(**bad).validate()


def test_neighborhood_signature():
    def graph(extra_pred):
        # nós: 0=person 1=horse 2=hat. aresta 0: person riding horse (0.9). vizinha: person wearing hat
        labels = [VG150_OBJECTS.index("person"), VG150_OBJECTS.index("horse"), VG150_OBJECTS.index("hat")]
        g = SceneGraph(np.asarray(labels, np.int16), np.ones(3, np.float32),
                       np.asarray([0, 0], np.int16), np.asarray([1, 2], np.int16),
                       np.asarray([VG150_PREDICATES.index("riding"), extra_pred], np.int16),
                       np.ones(2, np.float32), np.asarray([0.9, 0.7], np.float32), np.ones(2, np.float32))
        g.validate()
        return g
    store = mk_store([graph(VG150_PREDICATES.index("wearing")), graph(VG150_PREDICATES.index("has"))])
    t = build_subgraph_index(store, SubgraphConfig(signature="triple"))
    n = build_subgraph_index(store, SubgraphConfig(signature="triple_nbr"))
    # g+ idêntico sob a tripla, distinto sob a vizinhança
    plus_t = [t.sigs_of(i)[0][t.sig_role[t.sig_ptr[i]:t.sig_ptr[i + 1]] & ROLE_PLUS > 0][0] for i in (0, 1)]
    plus_n = [n.sigs_of(i)[0][n.sig_role[n.sig_ptr[i]:n.sig_ptr[i + 1]] & ROLE_PLUS > 0][0] for i in (0, 1)]
    assert plus_t[0] == plus_t[1] and plus_n[0] != plus_n[1]
    assert "person riding horse" in n.decode(plus_n[0]) and "wearing" in n.decode(plus_n[0])
    # a vizinhança segue os limiares escolhidos: a aresta de 0,7 só é vizinha se a faixa de g- a contém
    for band, is_neighbor in (((0.6, 0.75), True), ((0.0, 0.1), False)):
        free = build_subgraph_index(store, SubgraphConfig(signature="triple_nbr", gminus_min=band[0],
                                                          gminus_max=band[1]))
        plus = free.sig_ids[free.sig_ptr[0]:free.sig_ptr[1]][free.sig_role[free.sig_ptr[0]:free.sig_ptr[1]] & ROLE_PLUS > 0]
        assert ("wearing" in free.decode(plus[0])) == is_neighbor


def test_config_validation():
    for bad in (dict(tau_plus=0), dict(band_width=-1), dict(signature="x"), dict(signature="triple_cat")):
        with pytest.raises(ValueError):
            SubgraphConfig(**bad).validate()
