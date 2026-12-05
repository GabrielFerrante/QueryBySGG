"""Métricas de seleção que dispensam treinamento de modelo.

Como o experimento apenas seleciona imagens, a qualidade de uma estratégia é medida
pela cobertura de relações do conjunto rotulado. Todas as métricas usam uma
assinatura de referência fixa (a tripla), de modo que estratégias com assinaturas
internas diferentes sejam comparadas na mesma régua.

Definições (``ref`` é o ``SubgraphIndex`` de referência, calculado sobre todo o pool):

* ``cov_all``   : fração das assinaturas do pool já presentes em alguma imagem rotulada
* ``cov_plus``  : idem, restrita às assinaturas que aparecem como g+ em alguma imagem do pool
* ``cov_minus`` : idem para g-
* ``n_new_sigs``: assinaturas cobertas pela primeira vez no lote
* ``redundancy``: 1 - n_new_sigs / (número de ocorrências imagem-assinatura no lote)
* ``eligible_frac_batch``: fração do lote com ao menos um subgrafo
* ``tail_share_batch``: fração das ocorrências do lote cujo predicado pertence à cauda
  (predicados fora do conjunto mínimo que concentra ``1 - tail_mass`` das ocorrências do pool)
* ``pred_entropy``: entropia normalizada (0 a 1) dos predicados nas ocorrências rotuladas
* ``F_coverage``: cobertura de relações ``F`` do conjunto rotulado, soma de ``H`` das massas acumuladas
* ``n_covered_sigs``: número de assinaturas distintas cobertas
* ``repeat_rate``: fração das assinaturas distintas do lote que já existiam na base rotulada
* ``intra_repeat_rate``: fração das assinaturas distintas do lote presentes em mais de uma imagem escolhida
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .strategies import gather_ptr, harmonic
from .subgraphs import ROLE_MINUS, ROLE_PLUS, SubgraphIndex


class CoverageMetrics:
    def __init__(self, ref: SubgraphIndex, tail_mass: float = 0.2):
        if ref.cfg.signature != "triple":
            raise ValueError("a assinatura de referência deve ser a tripla (signature='triple')")
        self.ref = ref
        s = ref.n_signatures
        self.covered = np.zeros(s, dtype=bool)
        self.mass = np.zeros(s, dtype=np.float64)
        self.cov_plus_flag = np.zeros(s, dtype=bool)
        self.cov_minus_flag = np.zeros(s, dtype=bool)
        present = np.zeros(s, dtype=bool); present[ref.sig_ids] = True
        pl = np.zeros(s, dtype=bool); pl[ref.sig_ids[(ref.sig_role & ROLE_PLUS) > 0]] = True
        mi = np.zeros(s, dtype=bool); mi[ref.sig_ids[(ref.sig_role & ROLE_MINUS) > 0]] = True
        self.total, self.total_plus, self.total_minus = int(present.sum()), int(pl.sum()), int(mi.sum())
        self.sig_pred = np.asarray([k[2] for k in ref.vocab], dtype=np.int64) if s else np.zeros(0, np.int64)
        n_pred = int(self.sig_pred.max()) + 1 if s else 0
        self.n_pred = n_pred
        pool_counts = np.bincount(self.sig_pred[ref.sig_ids], minlength=n_pred) if n_pred else np.zeros(0)
        order = np.argsort(-pool_counts)
        cum = np.cumsum(pool_counts[order]) / max(pool_counts.sum(), 1)
        n_head = int(np.searchsorted(cum, 1.0 - tail_mass) + 1)
        tail_preds = np.zeros(n_pred, dtype=bool); tail_preds[order[n_head:]] = True
        self.is_tail_sig = tail_preds[self.sig_pred] if s else np.zeros(0, dtype=bool)
        self.pred_counts = np.zeros(n_pred, dtype=np.int64)
        self.n_pred_present = int((pool_counts > 0).sum())

    def update(self, accepted: np.ndarray) -> Dict[str, float]:
        """Atualiza a cobertura com as imagens aceitas e devolve as métricas acumuladas."""
        ref = self.ref
        acc = np.asarray(accepted, dtype=np.int64)
        pos = gather_ptr(ref.sig_ptr, acc)
        ids, roles = ref.sig_ids[pos], ref.sig_role[pos]
        n_inc = int(ids.size)
        batch_sigs, n_imgs = np.unique(ids, return_counts=True)
        seen = self.covered[batch_sigs]
        n_new = int((~seen).sum())
        self.covered[ids] = True
        self.mass += np.bincount(ids, weights=ref.sig_w[pos], minlength=self.mass.size)
        self.cov_plus_flag[ids[(roles & ROLE_PLUS) > 0]] = True
        self.cov_minus_flag[ids[(roles & ROLE_MINUS) > 0]] = True
        if n_inc:
            self.pred_counts += np.bincount(self.sig_pred[ids], minlength=self.n_pred)
        tot = self.pred_counts.sum()
        if tot and self.n_pred_present > 1:
            p = self.pred_counts[self.pred_counts > 0] / tot
            ent = float(-(p * np.log(p)).sum() / np.log(self.n_pred_present))
        else:
            ent = float("nan")
        return {
            "cov_all": self.covered.sum() / max(self.total, 1),
            "cov_plus": self.cov_plus_flag.sum() / max(self.total_plus, 1),
            "cov_minus": self.cov_minus_flag.sum() / max(self.total_minus, 1),
            "n_new_sigs": float(n_new),
            "redundancy": (1.0 - n_new / n_inc) if n_inc else float("nan"),
            "eligible_frac_batch": float(ref.eligible[acc].mean()) if acc.size else float("nan"),
            "tail_share_batch": float(self.is_tail_sig[ids].mean()) if n_inc else float("nan"),
            "pred_entropy": ent,
            "F_coverage": float(harmonic(self.mass).sum()),
            "n_covered_sigs": float(self.covered.sum()),
            "repeat_rate": float(seen.mean()) if n_inc else float("nan"),
            "intra_repeat_rate": float((n_imgs > 1).mean()) if n_inc else float("nan"),
        }
