"""Rastreio das imagens rotuladas e do lote de cada ciclo.

``LabelLedger`` é o registro único de verdade do experimento. Cada imagem do pool
(identificada pela linha do ``SceneGraphStore``) está em exatamente um estado:

* ``cycle_of[i] == -1`` : não rotulada
* ``cycle_of[i] == 0``  : pertence à base inicial
* ``cycle_of[i] == k``  : foi aceita e rotulada no ciclo ``k`` (``k >= 1``)

Para cada ciclo são guardados o lote selecionado, o lote aceito (após a etapa
opcional de balanceamento), as imagens rejeitadas, os escores e as métricas. As
verificações de consistência impedem rotular duas vezes a mesma imagem, estourar o
orçamento por ciclo ou aceitar imagens que não foram selecionadas.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class LabelRecord:
    """Rótulo verdadeiro revelado pelo oráculo para uma imagem."""

    pool_index: int
    dataset_index: int
    image_key: str
    captions: List[str]
    extra: Dict = field(default_factory=dict)


@dataclass
class CycleRecord:
    cycle: int
    selected: np.ndarray
    accepted: np.ndarray
    scores: np.ndarray
    n_scored: int = 0
    n_random_fill: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def rejected(self) -> np.ndarray:
        keep = np.isin(self.selected, self.accepted)
        return self.selected[~keep]


class LabelLedger:
    def __init__(self, n_pool: int, budget: Optional[int] = None):
        self.n_pool = int(n_pool)
        self.budget = budget
        self.cycle_of = np.full(self.n_pool, -1, dtype=np.int32)
        self.initial = np.zeros(0, dtype=np.int64)
        self.initial_metrics: Dict[str, float] = {}
        self.records: Dict[int, CycleRecord] = {}
        self.labels: Dict[int, LabelRecord] = {}

    # ------------------------------------------------------------------ registro
    def _check_indices(self, idx: np.ndarray, what: str) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_pool):
            raise IndexError(f"{what}: índice fora do pool [0, {self.n_pool})")
        if np.unique(idx).size != idx.size:
            raise ValueError(f"{what}: há imagens repetidas")
        return idx

    def register_initial(self, indices, labels: Optional[List[LabelRecord]] = None,
                         metrics: Optional[Dict[str, float]] = None) -> None:
        if self.initial.size or self.records:
            raise RuntimeError("base inicial já registrada")
        idx = self._check_indices(indices, "base inicial")
        self.cycle_of[idx] = 0
        self.initial = idx
        self.initial_metrics = dict(metrics or {})
        for r in labels or []:
            self.labels[r.pool_index] = r

    def register_cycle(self, cycle: int, selected, accepted, scores=None, n_scored: int = 0,
                       n_random_fill: int = 0, labels: Optional[List[LabelRecord]] = None,
                       metrics: Optional[Dict[str, float]] = None) -> CycleRecord:
        expected = len(self.records) + 1
        if cycle != expected:
            raise ValueError(f"ciclo fora de ordem: esperado {expected}, recebido {cycle}")
        sel = self._check_indices(selected, f"ciclo {cycle} (selecionadas)")
        acc = self._check_indices(accepted, f"ciclo {cycle} (aceitas)")
        if self.budget is not None and sel.size > self.budget:
            raise ValueError(f"ciclo {cycle}: {sel.size} selecionadas excedem o orçamento {self.budget}")
        if not np.isin(acc, sel).all():
            raise ValueError(f"ciclo {cycle}: há imagens aceitas que não foram selecionadas")
        if (self.cycle_of[sel] >= 0).any():
            raise ValueError(f"ciclo {cycle}: há imagens selecionadas que já estavam rotuladas")
        self.cycle_of[acc] = cycle
        sc = np.zeros(sel.size) if scores is None else np.asarray(scores, dtype=np.float64)
        rec = CycleRecord(cycle, sel, acc, sc, int(n_scored), int(n_random_fill), dict(metrics or {}))
        self.records[cycle] = rec
        for r in labels or []:
            self.labels[r.pool_index] = r
        return rec

    # ------------------------------------------------------------------ consultas
    @property
    def n_cycles(self) -> int:
        return len(self.records)

    @property
    def labeled_mask(self) -> np.ndarray:
        return self.cycle_of >= 0

    def labeled_indices(self, upto_cycle: Optional[int] = None) -> np.ndarray:
        """Imagens rotuladas, na ordem de aquisição (base inicial, depois ciclo a ciclo)."""
        last = self.n_cycles if upto_cycle is None else int(upto_cycle)
        parts = [self.initial] + [self.records[k].accepted for k in range(1, last + 1)]
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def unlabeled_indices(self) -> np.ndarray:
        return np.flatnonzero(self.cycle_of < 0)

    def batch_of_cycle(self, cycle: int, kind: str = "accepted") -> np.ndarray:
        """Lote de um ciclo. ``kind``: ``accepted``, ``selected`` ou ``rejected``. Ciclo 0 é a base inicial."""
        if cycle == 0:
            return self.initial.copy()
        rec = self.records[cycle]
        if kind not in ("accepted", "selected", "rejected"):
            raise ValueError("kind deve ser 'accepted', 'selected' ou 'rejected'")
        return getattr(rec, kind).copy()

    def cycle_of_image(self, pool_index: int) -> int:
        return int(self.cycle_of[pool_index])

    def sizes(self) -> List[int]:
        """Tamanho acumulado da base rotulada após o ciclo 0, 1, 2, ..."""
        out, acc = [int(self.initial.size)], int(self.initial.size)
        for k in range(1, self.n_cycles + 1):
            acc += int(self.records[k].accepted.size)
            out.append(acc)
        return out

    def assert_consistent(self) -> None:
        """Verifica as invariantes do registro. Lança AssertionError em caso de violação."""
        seen = self.labeled_indices()
        assert np.unique(seen).size == seen.size, "imagem rotulada mais de uma vez"
        assert int(self.labeled_mask.sum()) == seen.size, "máscara de rotulados difere do histórico"
        assert (self.cycle_of[self.initial] == 0).all()
        for k, rec in self.records.items():
            assert (self.cycle_of[rec.accepted] == k).all(), f"ciclo {k}: rótulo de ciclo inconsistente"
            assert np.isin(rec.accepted, rec.selected).all()
            assert np.unique(rec.selected).size == rec.selected.size
            if self.budget is not None:
                assert rec.selected.size <= self.budget
        assert self.unlabeled_indices().size + seen.size == self.n_pool

    # ------------------------------------------------------------------ persistência
    def state_dict(self, include_labels: bool = False) -> dict:
        d = {
            "n_pool": self.n_pool, "budget": self.budget,
            "initial": self.initial.tolist(), "initial_metrics": self.initial_metrics,
            "cycles": [{
                "cycle": k, "selected": r.selected.tolist(), "accepted": r.accepted.tolist(),
                "scores": r.scores.tolist(), "n_scored": r.n_scored, "n_random_fill": r.n_random_fill,
                "metrics": r.metrics,
            } for k, r in sorted(self.records.items())],
        }
        if include_labels:
            d["labels"] = [vars(v) for v in self.labels.values()]
        return d

    @classmethod
    def from_state_dict(cls, d: dict) -> "LabelLedger":
        led = cls(d["n_pool"], d.get("budget"))
        led.register_initial(np.asarray(d["initial"], dtype=np.int64), metrics=d.get("initial_metrics"))
        for c in d["cycles"]:
            led.register_cycle(c["cycle"], c["selected"], c["accepted"], c["scores"], c["n_scored"],
                               c["n_random_fill"], metrics=c["metrics"])
        for v in d.get("labels", []):
            led.labels[v["pool_index"]] = LabelRecord(**v)
        return led

    def save(self, path: str, include_labels: bool = False) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.state_dict(include_labels), f)

    @classmethod
    def load(cls, path: str) -> "LabelLedger":
        with open(path) as f:
            return cls.from_state_dict(json.load(f))


# Funções de conveniência com os nomes usados nos experimentos -----------------------
def labeled_images(ledger: LabelLedger, upto_cycle: Optional[int] = None) -> np.ndarray:
    """Imagens já rotuladas (até o ciclo ``upto_cycle``, inclusive)."""
    return ledger.labeled_indices(upto_cycle)


def cycle_batch(ledger: LabelLedger, cycle: int, kind: str = "accepted") -> np.ndarray:
    """Lote de imagens de um ciclo."""
    return ledger.batch_of_cycle(cycle, kind)
