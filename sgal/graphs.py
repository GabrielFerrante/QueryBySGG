"""Estruturas de dados para grafos de cena pré-computados.

Um grafo de cena é armazenado como arrays NumPy. O conjunto de grafos de uma base
é guardado em formato CSR (``SceneGraphStore``), o que permite carregar centenas
de milhares de grafos sem objetos Python por imagem e persistir em shards ``.npz``
(sem pickle, ``allow_pickle=False``).

Confiança de uma aresta. Cada aresta guarda três componentes: o escore do sujeito,
o escore do predicado e o escore do objeto. A confiança é o produto dos três (o
escore de ranqueamento do RelTR e do EGTR), calculado no momento do uso.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

def edge_confidence(s_score, p_score, o_score) -> np.ndarray:
    """Confiança de arestas: produto dos escores de sujeito, predicado e objeto."""
    s = np.asarray(s_score, dtype=np.float64)
    p = np.asarray(p_score, dtype=np.float64)
    o = np.asarray(o_score, dtype=np.float64)
    return s * p * o


def _quantile_grid() -> np.ndarray:
    """Probabilidades dos nós do mapeamento de quantis, com resolução extra nas duas caudas."""
    tail = np.logspace(-6, -1, 120)
    return np.unique(np.clip(np.concatenate([np.linspace(0.0, 1.0, 2001), tail, 1.0 - tail]), 0.0, 1.0))


def rank_within_image(owner: np.ndarray, rel_ptr: np.ndarray, conf: np.ndarray) -> np.ndarray:
    """Posição (0 = maior confiança) de cada aresta dentro da sua imagem. ``owner`` é ``store.rel_owner()``."""
    order = np.lexsort((-conf, owner))
    rank = np.empty(conf.shape[0], dtype=np.int64)
    rank[order] = np.arange(conf.shape[0]) - rel_ptr[owner[order]]
    return rank


class QuantileAligner:
    """Mapeamento monótono que leva a distribuição de confianças de um gerador à de um gerador de referência.

    Dois SGG produzem escores em escalas diferentes (por exemplo, o escore de predicado do EGTR é muito menor que o do
    RelTR), e limiares fixos como ``tau_plus`` deixam de ser comparáveis. O alinhamento troca cada confiança ``c`` do
    gerador de origem pelo valor de mesma posição (quantil) na distribuição da referência. A ordem das arestas é
    preservada, e apenas a escala muda. Um nó por quantil da grade é guardado, e a transformação
    interpola linearmente entre eles. Não altera os shards e só vale onde for aplicada (``store.conf_transform``).

    Os quantis são estimados com as ``top_per_image`` arestas de maior confiança de cada imagem, nos dois geradores.
    Sem isso, o gerador que mantém mais arestas por imagem (o EGTR guarda 100 e o RelTR cerca de 75) tem uma cauda de
    baixa confiança maior, o que desloca a posição das arestas de alta confiança no quantil e infla g+. No VG, ajustar
    com todas as arestas dá g+ de 6,9% no EGTR contra 5,2% no RelTR, e com as 50 melhores por imagem dá 5,3%.

    Limites. Não é uma calibração de probabilidade. Depois do alinhamento as distribuições das arestas ficam iguais por
    construção. Na faixa de confiança alta (acima de 0,4 na escala do RelTR) a precisão das arestas é semelhante nos
    dois geradores, mas na faixa baixa o EGTR é bem mais plano, então só limiares na faixa alta têm o mesmo significado.
    """

    def __init__(self, source_knots: np.ndarray, reference_knots: np.ndarray,
                 reference_name: Optional[str] = None, top_per_image: Optional[int] = None):
        self.source_knots, self.reference_knots = source_knots, reference_knots
        self.reference_name, self.top_per_image = reference_name, top_per_image

    @staticmethod
    def _population(store: "SceneGraphStore", top_per_image: Optional[int]) -> np.ndarray:
        a = store.a
        conf = edge_confidence(a["rel_s_score"], a["rel_p_score"], a["rel_o_score"])
        if top_per_image:
            conf = conf[rank_within_image(store.rel_owner(), store.rel_ptr, conf) < int(top_per_image)]
        return conf

    @classmethod
    def fit(cls, source: "SceneGraphStore", reference: "SceneGraphStore", reference_name: Optional[str] = None,
            top_per_image: Optional[int] = 50) -> "QuantileAligner":
        p = _quantile_grid()
        return cls(np.quantile(cls._population(source, top_per_image), p),
                   np.quantile(cls._population(reference, top_per_image), p),
                   reference_name or str(reference.meta.get("sgg")), top_per_image)

    def __call__(self, conf: np.ndarray) -> np.ndarray:
        return np.interp(conf, self.source_knots, self.reference_knots)


REFERENCE_SGG = "reltr"                       # escala de confiança comum a todos os geradores


def align_to_reference(store: "SceneGraphStore", reference: Optional["SceneGraphStore"] = None) -> "SceneGraphStore":
    """Leva as confianças de ``store`` à escala do RelTR do mesmo dataset. Os grafos do próprio RelTR não mudam."""
    if store.meta.get("sgg") == REFERENCE_SGG:
        return store
    found = None if reference is None else (reference.meta.get("sgg"), reference.meta.get("dataset"))
    if found != (REFERENCE_SGG, store.meta.get("dataset")):
        raise ValueError(f"grafos de {store.meta.get('sgg')!r} exigem os do {REFERENCE_SGG} do dataset "
                         f"{store.meta.get('dataset')!r} como referência (recebido: {found})")
    store.conf_transform = QuantileAligner.fit(store, reference, reference_name=REFERENCE_SGG)
    return store


@dataclass
class SceneGraph:
    """Grafo de cena de uma imagem (arrays alinhados por objeto e por aresta)."""

    obj_labels: np.ndarray       # (n_obj,) int16, índice no vocabulário de objetos
    obj_scores: np.ndarray       # (n_obj,) float32
    rel_subj: np.ndarray         # (n_rel,) int16, índice local do objeto sujeito
    rel_obj: np.ndarray          # (n_rel,) int16, índice local do objeto alvo
    rel_pred: np.ndarray         # (n_rel,) int16, índice no vocabulário de predicados
    rel_s_score: np.ndarray      # (n_rel,) float32
    rel_p_score: np.ndarray      # (n_rel,) float32
    rel_o_score: np.ndarray      # (n_rel,) float32
    valid: bool = True           # False quando a imagem não pôde ser lida

    @property
    def n_obj(self) -> int:
        return int(self.obj_labels.shape[0])

    @property
    def n_rel(self) -> int:
        return int(self.rel_pred.shape[0])

    def confidence(self) -> np.ndarray:
        return edge_confidence(self.rel_s_score, self.rel_p_score, self.rel_o_score)

    @staticmethod
    def empty(valid: bool = True) -> "SceneGraph":
        z16 = np.zeros(0, dtype=np.int16)
        z32 = np.zeros(0, dtype=np.float32)
        return SceneGraph(z16, z32, z16, z16, z16, z32, z32, z32, valid)

    def validate(self) -> None:
        n_o, n_r = self.n_obj, self.n_rel
        assert self.obj_scores.shape == (n_o,)
        for a in (self.rel_subj, self.rel_obj, self.rel_p_score, self.rel_s_score, self.rel_o_score):
            assert a.shape == (n_r,)
        if n_r:
            assert self.rel_subj.min() >= 0 and self.rel_subj.max() < n_o
            assert self.rel_obj.min() >= 0 and self.rel_obj.max() < n_o


_OBJ_FIELDS = ("obj_labels", "obj_scores")
_REL_FIELDS = ("rel_subj", "rel_obj", "rel_pred", "rel_s_score", "rel_p_score", "rel_o_score")
_DTYPES = {
    "obj_labels": np.int16, "obj_scores": np.float32,
    "rel_subj": np.int16, "rel_obj": np.int16, "rel_pred": np.int16,
    "rel_s_score": np.float32, "rel_p_score": np.float32, "rel_o_score": np.float32,
}


class SceneGraphStore:
    """Conjunto de grafos de cena em formato CSR.

    ``len(store)`` é o número de imagens (linhas). ``dataset_index[r]`` informa a
    posição da linha ``r`` no dataset de origem e ``image_keys[r]`` a chave textual
    da imagem. Os identificadores usados no ciclo de aprendizado ativo são as
    próprias linhas do store (``0 .. len(store)-1``).
    """

    def __init__(self, arrays: Dict[str, np.ndarray], meta: Optional[dict] = None):
        self.a = arrays
        self.meta = dict(meta or {})
        self.obj_ptr = arrays["obj_ptr"]
        self.rel_ptr = arrays["rel_ptr"]
        self.image_keys = arrays["image_keys"]
        self.dataset_index = arrays["dataset_index"]
        self.image_paths = arrays.get("image_paths")        # None em shards antigos
        self.valid = arrays["valid"]
        # Transformação opcional da confiança (ex.: QuantileAligner), aplicada em confidences(). Não é gravada em disco.
        self.conf_transform = None
        self._check()

    # ------------------------------------------------------------------ construção
    @classmethod
    def from_graphs(cls, graphs: Sequence[SceneGraph], image_keys: Sequence[str],
                    dataset_index: Sequence[int], meta: Optional[dict] = None,
                    image_paths: Optional[Sequence[str]] = None) -> "SceneGraphStore":
        m = len(graphs)
        assert len(image_keys) == m and len(dataset_index) == m
        assert image_paths is None or len(image_paths) == m
        arrays: Dict[str, np.ndarray] = {}
        arrays["obj_ptr"] = np.concatenate([[0], np.cumsum([g.n_obj for g in graphs])]).astype(np.int64)
        arrays["rel_ptr"] = np.concatenate([[0], np.cumsum([g.n_rel for g in graphs])]).astype(np.int64)
        for f in _OBJ_FIELDS + _REL_FIELDS:
            parts = [getattr(g, f) for g in graphs]
            arrays[f] = (np.concatenate(parts).astype(_DTYPES[f]) if m else np.zeros(0, _DTYPES[f]))
        arrays["image_keys"] = np.asarray(list(image_keys), dtype=np.str_)
        arrays["dataset_index"] = np.asarray(dataset_index, dtype=np.int64)
        if image_paths is not None:
            arrays["image_paths"] = np.asarray(list(image_paths), dtype=np.str_)
        arrays["valid"] = np.asarray([g.valid for g in graphs], dtype=bool)
        return cls(arrays, meta)

    @classmethod
    def concat(cls, stores: Sequence["SceneGraphStore"], meta: Optional[dict] = None) -> "SceneGraphStore":
        assert stores, "lista de stores vazia"
        arrays: Dict[str, np.ndarray] = {}
        for ptr in ("obj_ptr", "rel_ptr"):
            offs, acc = [], 0
            for s in stores:
                offs.append(s.a[ptr][:-1] + acc)
                acc += int(s.a[ptr][-1])
            arrays[ptr] = np.concatenate(offs + [np.asarray([acc], dtype=np.int64)])
        for f in _OBJ_FIELDS + _REL_FIELDS + ("image_keys", "dataset_index", "valid"):
            arrays[f] = np.concatenate([s.a[f] for s in stores])
            
        if all("image_paths" in s.a for s in stores):       # só se todos os shards tiverem os caminhos
            arrays["image_paths"] = np.concatenate([s.a["image_paths"] for s in stores])
        return cls(arrays, meta if meta is not None else stores[0].meta)

    def subset(self, rows: Sequence[int]) -> "SceneGraphStore":
        """Store só com as linhas ``rows``, na ordem dada. Mantém ``meta``, ``dataset_index`` e ``conf_transform``.

        As linhas do novo store são renumeradas a partir de 0, o que muda a chave do sorteio de empates de g-.
        """
        from .strategies import gather_ptr
        rows = np.asarray(rows, dtype=np.int64)
        arrays: Dict[str, np.ndarray] = {}
        for ptr, fields in (("obj_ptr", _OBJ_FIELDS), ("rel_ptr", _REL_FIELDS)):
            p = self.a[ptr]
            arrays[ptr] = np.concatenate([[0], np.cumsum(p[rows + 1] - p[rows])]).astype(np.int64)
            pos = gather_ptr(p, rows)
            for f in fields:
                arrays[f] = self.a[f][pos]
        for f in ("image_keys", "dataset_index", "valid", "image_paths"):
            if f in self.a:
                arrays[f] = self.a[f][rows]
        out = SceneGraphStore(arrays, self.meta)
        out.conf_transform = self.conf_transform
        return out

    # ------------------------------------------------------------------ acesso
    def __len__(self) -> int:
        return int(self.rel_ptr.shape[0] - 1)

    def graph(self, i: int) -> SceneGraph:
        o0, o1 = self.obj_ptr[i], self.obj_ptr[i + 1]
        r0, r1 = self.rel_ptr[i], self.rel_ptr[i + 1]
        a = self.a
        return SceneGraph(
            a["obj_labels"][o0:o1], a["obj_scores"][o0:o1],
            a["rel_subj"][r0:r1], a["rel_obj"][r0:r1], a["rel_pred"][r0:r1],
            a["rel_s_score"][r0:r1], a["rel_p_score"][r0:r1], a["rel_o_score"][r0:r1],
            bool(self.valid[i]),
        )

    __getitem__ = graph

    @property
    def object_names(self) -> List[str]:
        return list(self.meta.get("object_names", []))

    @property
    def predicate_names(self) -> List[str]:
        return list(self.meta.get("predicate_names", []))

    def n_rel_per_image(self) -> np.ndarray:
        return np.diff(self.rel_ptr)

    def n_obj_per_image(self) -> np.ndarray:
        return np.diff(self.obj_ptr)

    def rel_owner(self) -> np.ndarray:
        """Para cada aresta (global), a linha da imagem a que pertence."""
        return np.repeat(np.arange(len(self), dtype=np.int64), self.n_rel_per_image())

    def confidences(self) -> np.ndarray:
        """Confiança de todas as arestas do store (vetor de tamanho R).

        Se ``conf_transform`` estiver definido (por exemplo, um ``QuantileAligner``), ele é aplicado ao resultado."""
        a = self.a
        conf = edge_confidence(a["rel_s_score"], a["rel_p_score"], a["rel_o_score"])
        return conf if self.conf_transform is None else self.conf_transform(conf)

    # ------------------------------------------------------------------ persistência
    def save(self, path: str) -> None:
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **self.a, __meta__=np.asarray(json.dumps(self.meta)))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "SceneGraphStore":
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "__meta__"}
            meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
        return cls(arrays, meta)

    @classmethod
    def load_dir(cls, directory: str) -> "SceneGraphStore":
        """Carrega e concatena os shards ``shards/shard_*.npz`` e o ``meta.json``."""
        files = sorted(glob.glob(os.path.join(directory, "shards", "shard_*.npz")))
        if not files:
            raise FileNotFoundError(f"nenhum shard em {directory}/shards")
        stores = [cls.load(f) for f in files]
        meta_path = os.path.join(directory, "meta.json")
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else stores[0].meta
        return cls.concat(stores, meta)

    # ------------------------------------------------------------------ verificações
    def _check(self) -> None:
        m = len(self)
        assert self.obj_ptr.shape == (m + 1,)
        assert self.image_keys.shape == (m,) and self.dataset_index.shape == (m,) and self.valid.shape == (m,)
        assert self.a["rel_pred"].shape[0] == int(self.rel_ptr[-1])
        assert self.image_paths is None or self.image_paths.shape == (m,)
        assert self.a["obj_labels"].shape[0] == int(self.obj_ptr[-1])

    def __repr__(self) -> str:
        return (f"SceneGraphStore(n_images={len(self)}, n_rel={int(self.rel_ptr[-1])}, "
                f"sgg={self.meta.get('sgg')}, dataset={self.meta.get('dataset')})")


def iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU entre uma caixa (4,) e várias (n,4), formato xyxy."""
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = max(box[2] - box[0], 0) * max(box[3] - box[1], 0)
    b = np.clip(boxes[:, 2] - boxes[:, 0], 0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0, None)
    return inter / np.maximum(a + b - inter, 1e-12)


def graph_from_triplets(sub_label, sub_score, sub_box, obj_label, obj_score, obj_box,
                        pred, pred_score, iou_thr: float = 0.7) -> SceneGraph:
    """Constrói um grafo a partir de tripletas independentes (caso do RelTR).

    O RelTR decodifica cada tripleta com consultas próprias de sujeito e objeto, de
    modo que os extremos não compartilham identidade. Os extremos de mesma classe
    cujas caixas têm IoU >= ``iou_thr`` são fundidos em um único nó (processados em
    ordem decrescente de escore). Autolaços são descartados e tripletas repetidas
    (mesmo sujeito, objeto e predicado) mantêm apenas a de maior escore de predicado.
    """
    k = len(pred)
    if k == 0:
        return SceneGraph.empty()
    labels = np.concatenate([sub_label, obj_label]).astype(np.int64)
    scores = np.concatenate([sub_score, obj_score]).astype(np.float64)
    boxes = np.concatenate([sub_box, obj_box]).astype(np.float64)
    node_of = np.full(2 * k, -1, dtype=np.int64)
    node_label, node_score, node_box = [], [], []
    for e in np.argsort(-scores, kind="stable"):
        match = -1
        if node_label:
            cand = np.flatnonzero(np.asarray(node_label) == labels[e])
            if cand.size:
                ious = iou_xyxy(boxes[e], np.asarray(node_box)[cand])
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    match = int(cand[j])
        if match < 0:
            match = len(node_label)
            node_label.append(int(labels[e])); node_score.append(float(scores[e])); node_box.append(boxes[e])
        node_of[e] = match
    s_node, o_node = node_of[:k], node_of[k:]
    keep = s_node != o_node
    best: Dict[tuple, int] = {}
    for r in np.flatnonzero(keep):
        key = (int(s_node[r]), int(o_node[r]), int(pred[r]))
        if key not in best or pred_score[r] > pred_score[best[key]]:
            best[key] = int(r)
    rows = np.asarray(sorted(best.values()), dtype=np.int64)
    if rows.size == 0:
        return SceneGraph.empty()
    return SceneGraph(
        obj_labels=np.asarray(node_label, dtype=np.int16),
        obj_scores=np.asarray(node_score, dtype=np.float32),
        rel_subj=s_node[rows].astype(np.int16), rel_obj=o_node[rows].astype(np.int16),
        rel_pred=np.asarray(pred)[rows].astype(np.int16),
        rel_s_score=np.asarray(sub_score)[rows].astype(np.float32),
        rel_p_score=np.asarray(pred_score)[rows].astype(np.float32),
        rel_o_score=np.asarray(obj_score)[rows].astype(np.float32),
    )
