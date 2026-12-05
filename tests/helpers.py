import numpy as np

from sgal.graphs import SceneGraph, SceneGraphStore
from sgal.vocab import VG150_OBJECTS, VG150_PREDICATES


def mk_graph(edges, valid=True):
    """edges: lista de (rotulo_sujeito, predicado, rotulo_objeto, confianca). Cada aresta usa nós próprios,
    exceto quando os rótulos coincidem com 'share=True' (não usado aqui). Confiança vai no escore do predicado."""
    if not edges:
        return SceneGraph.empty(valid)
    n = len(edges)
    labels, s_idx, o_idx = [], [], []
    for i, (ls, p, lo, c) in enumerate(edges):
        labels += [ls, lo]
        s_idx.append(2 * i)
        o_idx.append(2 * i + 1)
    g = SceneGraph(
        obj_labels=np.asarray(labels, dtype=np.int16), obj_scores=np.ones(2 * n, dtype=np.float32),
        rel_subj=np.asarray(s_idx, dtype=np.int16), rel_obj=np.asarray(o_idx, dtype=np.int16),
        rel_pred=np.asarray([e[1] for e in edges], dtype=np.int16),
        rel_s_score=np.ones(n, dtype=np.float32), rel_p_score=np.asarray([e[3] for e in edges], dtype=np.float32),
        rel_o_score=np.ones(n, dtype=np.float32), valid=valid)
    g.validate()
    return g


def mk_store(graphs, name="t"):
    meta = {"sgg": "fake", "dataset": name, "object_names": VG150_OBJECTS, "predicate_names": VG150_PREDICATES}
    n = len(graphs)
    return SceneGraphStore.from_graphs(graphs, [str(i) for i in range(n)], np.arange(n), meta)
