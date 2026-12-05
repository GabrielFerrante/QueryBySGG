"""Decomposição do grafo de cena em subgrafos g+ e g-, e assinaturas canônicas.

Regras implementadas (decisões do projeto de tese):

* ``g+`` : todas as arestas com confiança >= ``tau_plus`` (padrão 0,80), com pesos proporcionais à confiança.
* ``g-`` : a aresta de menor confiança dentro da faixa de g-. Por padrão a faixa é colada em g+,
  ``[tau_plus - band_width, tau_plus)`` (padrão [0,60, 0,80)). Na ablação de faixa livre, ``gminus_min`` (inclusivo)
  e ``gminus_max`` (exclusivo, no máximo ``tau_plus``) substituem esses limites.
* Grafo com uma única aresta: se a confiança é >= ``tau_plus - band_width``, a aresta é tratada como g+ (mesmo
  dentro da faixa de g-). Abaixo desse limite a imagem é descartada. Na ablação de faixa livre, a única aresta é
  sempre g+, sem depender de limiar.
* Uma imagem é elegível quando possui ao menos um subgrafo.
* Empate na menor confiança de g-: sorteio fixo por imagem, com ``tie_seed``, para que o conjunto de
  assinaturas seja o mesmo em todos os ciclos, estratégias e sementes de execução.
* Massa de uma assinatura na imagem: soma dos pesos das arestas com essa assinatura, limitada a 1.

Assinatura (``signature``), que define quando duas relações são "a mesma":

* ``triple``     : (rótulo do sujeito, predicado, rótulo do objeto). Versão base.
* ``triple_nbr`` : tripla mais a vizinhança de 1 salto dos dois extremos (ablação). Não há limiar próprio: são
  vizinhas as arestas na região de g+ (>= ``tau_plus``) ou na faixa de g- escolhida.

Os índices são calculados uma única vez, antes dos ciclos, porque o gerador de
grafos é congelado e a assinatura não depende de rótulos nem do modelo alvo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .graphs import SceneGraphStore

ROLE_PLUS = 1
ROLE_MINUS = 2
SIGNATURES = ("triple", "triple_nbr")


@dataclass
class SubgraphConfig:
    tau_plus: float = 0.80
    band_width: float = 0.20
    signature: str = "triple"
    gminus_min: Optional[float] = None            # ablação de faixa livre: limite inferior, inclusivo
    gminus_max: Optional[float] = None            # ablação de faixa livre: limite superior, exclusivo
    tie_seed: int = 42                            # sorteio fixo por imagem nos empates de g-

    @property
    def tau_low(self) -> float:
        """Limite inferior da faixa colada em g+."""
        return round(self.tau_plus - self.band_width, 12)     # 0.8 - 0.2 vale 0.6, e não 0.6000000000000001

    @property
    def single_edge_min(self) -> float:
        """Confiança mínima da aresta de um grafo de uma única aresta. Na faixa livre não há limiar."""
        return self.tau_low if self.gminus_min is None and self.gminus_max is None else 0.0

    @property
    def gminus_range(self) -> Tuple[float, float]:
        """Faixa ``[inferior, superior)`` em que a aresta de g- é procurada."""
        return (self.tau_low if self.gminus_min is None else self.gminus_min,
                self.tau_plus if self.gminus_max is None else self.gminus_max)

    def validate(self) -> None:
        if not (0.0 < self.tau_plus <= 1.0):
            raise ValueError("tau_plus deve estar em (0, 1]")
        if not (0.0 <= self.band_width <= self.tau_plus):
            raise ValueError("band_width deve estar em [0, tau_plus]")
        if self.gminus_min is not None or self.gminus_max is not None:
            lo, hi = self.gminus_range
            if not (0.0 <= lo < hi <= self.tau_plus):
                raise ValueError(f"faixa livre de g- inválida [{lo:g}, {hi:g}): exige 0 <= inferior < superior "
                                 f"<= tau_plus ({self.tau_plus:g})")
        if self.signature not in SIGNATURES:
            raise ValueError(f"signature inválida: {self.signature}")


@dataclass
class SubgraphIndex:
    """Subgrafos e assinaturas de todas as imagens de um store (formato CSR)."""

    cfg: SubgraphConfig
    sig_ptr: np.ndarray        # (M+1,)
    sig_ids: np.ndarray        # (S,) assinaturas distintas por imagem
    sig_w: np.ndarray          # (S,) massa da assinatura na imagem, em (0, 1]
    sig_role: np.ndarray       # (S,) máscara de bits: 1 = g+, 2 = g-
    has_plus: np.ndarray       # (M,) bool
    has_minus: np.ndarray      # (M,) bool
    vocab: List[tuple]         # id -> chave canônica
    object_names: List[str] = field(default_factory=list)
    predicate_names: List[str] = field(default_factory=list)
    n_edges_no_conf: int = 0

    def __post_init__(self):
        self.eligible = self.has_plus | self.has_minus
        self.owner = np.repeat(np.arange(len(self.sig_ptr) - 1, dtype=np.int64), np.diff(self.sig_ptr))

    @property
    def n_images(self) -> int:
        return int(self.sig_ptr.shape[0] - 1)

    @property
    def n_signatures(self) -> int:
        return len(self.vocab)

    def sigs_of(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        a, b = self.sig_ptr[i], self.sig_ptr[i + 1]
        return self.sig_ids[a:b], self.sig_w[a:b]

    def decode(self, sig_id: int) -> str:
        """Representação legível de uma assinatura."""
        key = self.vocab[sig_id]
        kind = key[0]
        o, p = self.object_names, self.predicate_names
        nm = lambda names, k: names[k] if names and k < len(names) else str(k)
        base = f"{nm(o, key[1])} {nm(p, key[2])} {nm(o, key[3])}"
        if kind == 1 and key[4]:
            nb = "; ".join(f"{'S' if s == 0 else 'O'}{'>' if d == 0 else '<'}{nm(p, pp)}:{nm(o, ll)}"
                           for s, d, pp, ll in key[4])
            return f"{base} | {nb}"
        return base

    def summary(self) -> Dict[str, float]:
        m = max(self.n_images, 1)
        both = self.has_plus & self.has_minus
        return {
            "n_images": self.n_images,
            "with_gplus": int(self.has_plus.sum()),
            "with_gminus": int(self.has_minus.sum()),
            "with_both": int(both.sum()),
            "eligible": int(self.eligible.sum()),
            "eligible_frac": float(self.eligible.sum()) / m,
            "n_signatures": self.n_signatures,
        }


def _split_edges(conf: np.ndarray, cfg: SubgraphConfig, tie_key: Tuple[int, int]):
    """Separa as arestas de uma imagem em g+ (índices e pesos) e g- (índice ou -1)."""
    empty = np.zeros(0, dtype=np.int64)
    if conf.shape[0] == 1:
        if conf[0] >= cfg.single_edge_min:
            return np.asarray([0]), np.asarray([1.0]), -1
        return empty, np.zeros(0), -1
    plus = np.flatnonzero(conf >= cfg.tau_plus)
    w = conf[plus] / conf[plus].sum() if plus.size else np.zeros(0)
    lo, hi = cfg.gminus_range
    band = np.flatnonzero((conf >= lo) & (conf < hi))
    if not band.size:
        return plus, w, -1
    low = band[conf[band] == conf[band].min()]
    pick = int(np.random.default_rng(list(tie_key)).integers(low.size)) if low.size > 1 else 0
    return plus, w, int(low[pick])


def _neighbor_items(e: int, nbr_idx: np.ndarray, s, o, p, labels) -> tuple:
    """Vizinhança de 1 salto da aresta ``e`` (arestas incidentes aos dois extremos)."""
    u, v = s[e], o[e]
    idx = nbr_idx[nbr_idx != e]
    a, b, pp = s[idx], o[idx], p[idx]
    items = []
    for side, node in ((0, u), (1, v)):
        m = a == node
        items += [(side, 0, int(x), int(labels[y])) for x, y in zip(pp[m], b[m])]
        m = b == node
        items += [(side, 1, int(x), int(labels[y])) for x, y in zip(pp[m], a[m])]
    return tuple(sorted(items))


def build_subgraph_index(store: SceneGraphStore, cfg: Optional[SubgraphConfig] = None) -> SubgraphIndex:
    """Extrai g+ e g- de todos os grafos do store e indexa suas assinaturas."""
    cfg = cfg or SubgraphConfig()
    cfg.validate()
    m = len(store)
    conf_all = store.confidences()
    a = store.a
    vocab: Dict[tuple, int] = {}
    keys: List[tuple] = []
    ptr, ids, ws, roles = [0], [], [], []
    has_plus = np.zeros(m, dtype=bool)
    has_minus = np.zeros(m, dtype=bool)

    def sig_id(key: tuple) -> int:
        k = vocab.get(key)
        if k is None:
            k = vocab[key] = len(keys)
            keys.append(key)
        return k

    for i in range(m):
        r0, r1 = int(store.rel_ptr[i]), int(store.rel_ptr[i + 1])
        if (not store.valid[i]) or r1 == r0:
            ptr.append(len(ids))
            continue
        conf = conf_all[r0:r1]
        plus, plus_w, minus = _split_edges(conf, cfg, (cfg.tie_seed, i))
        if plus.size == 0 and minus < 0:
            ptr.append(len(ids))
            continue
        o0, o1 = int(store.obj_ptr[i]), int(store.obj_ptr[i + 1])
        labels = a["obj_labels"][o0:o1].astype(np.int64)
        s = a["rel_subj"][r0:r1].astype(np.int64)
        o = a["rel_obj"][r0:r1].astype(np.int64)
        p = a["rel_pred"][r0:r1].astype(np.int64)
        nbr_idx = None
        if cfg.signature == "triple_nbr":
            lo, hi = cfg.gminus_range
            nbr_idx = np.flatnonzero((conf >= cfg.tau_plus) | ((conf >= lo) & (conf < hi)))

        def key_of(e: int) -> tuple:
            ls, lo, pe = int(labels[s[e]]), int(labels[o[e]]), int(p[e])
            if cfg.signature == "triple":
                return (0, ls, pe, lo)
            return (1, ls, pe, lo, _neighbor_items(e, nbr_idx, s, o, p, labels))

        w_img: Dict[int, float] = {}
        r_img: Dict[int, int] = {}
        for e, w in zip(plus, plus_w):
            k = sig_id(key_of(int(e)))
            w_img[k] = w_img.get(k, 0.0) + float(w)
            r_img[k] = r_img.get(k, 0) | ROLE_PLUS
        if plus.size:
            has_plus[i] = True
        if minus >= 0:
            k = sig_id(key_of(minus))
            w_img[k] = max(w_img.get(k, 0.0), 1.0)
            r_img[k] = r_img.get(k, 0) | ROLE_MINUS
            has_minus[i] = True
        for k in sorted(w_img):
            ids.append(k); ws.append(min(1.0, w_img[k])); roles.append(r_img[k])
        ptr.append(len(ids))

    return SubgraphIndex(
        cfg=cfg,
        sig_ptr=np.asarray(ptr, dtype=np.int64),
        sig_ids=np.asarray(ids, dtype=np.int64),
        sig_w=np.asarray(ws, dtype=np.float64),
        sig_role=np.asarray(roles, dtype=np.uint8),
        has_plus=has_plus, has_minus=has_minus, vocab=keys,
        object_names=store.object_names, predicate_names=store.predicate_names,
    )
