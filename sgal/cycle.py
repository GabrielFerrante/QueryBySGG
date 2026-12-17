"""Estrutura do ciclo de aprendizado ativo (somente seleção, sem modelo treinado).

Cada execução parte de uma base inicial aleatória, que depende apenas de
``(seed, n_pool, init_size)`` e, portanto, é idêntica para todas as estratégias
comparadas com a mesma semente. Com ``strata`` (classe de cada imagem do pool), a base inicial
é balanceada entre as classes por ``balanced_sample``, com a mesma garantia. Em cada ciclo ``k = 1..K``:

1. A estratégia escolhe até ``budget`` imagens do conjunto não rotulado.
2. Uma etapa opcional de balanceamento (``balancer``) pode remover imagens do lote.
   As removidas permanecem no conjunto não rotulado.
3. O oráculo revela o rótulo verdadeiro das imagens aceitas, que passam a integrar a
   única base de incremento.
4. O registro (``LabelLedger``) e a estratégia são atualizados.

Não há treinamento de modelo, e o modelo alvo não participa da seleção.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

import numpy as np

from .metrics import CoverageMetrics
from .strategies import SelectionStrategy
from .tracking import CycleRecord, LabelLedger, LabelRecord


def balanced_sample(strata: Sequence[int], size: int, rng: np.random.Generator) -> np.ndarray:
    """Sorteia ``size`` posições distribuídas igualmente entre as classes de ``strata``.

    As classes recebem uma imagem por rodada, em ordem sorteada, até completar ``size``. Cada classe fica com o piso
    ou o teto de ``size / n_classes``, e a sobra das classes com poucas imagens passa às demais.
    """
    strata = np.asarray(strata)
    if size > strata.size:
        raise ValueError(f"base inicial de {size} imagens excede o pool de {strata.size}")
    order = rng.permutation(strata.size)
    _, inv = np.unique(strata[order], return_inverse=True)
    counts = np.bincount(inv)
    by_class = np.argsort(inv, kind="stable")
    rank = np.empty(strata.size, dtype=np.int64)          # posição da imagem dentro da classe, na ordem sorteada
    rank[by_class] = np.arange(strata.size) - np.repeat(np.cumsum(counts) - counts, counts)
    class_prio = rng.permutation(counts.size)[inv]
    take = np.lexsort((class_prio, rank))[:size]
    return np.sort(order[take]).astype(np.int64)


@dataclass
class CycleConfig:
    n_cycles: int = 10
    budget: int = 100          # orçamento B por ciclo (número de imagens)
    init_size: int = 100       # tamanho da base inicial rotulada
    seed: int = 0


class Oracle:
    """Revela o rótulo verdadeiro (legendas e, quando existir, o grafo de referência).

    ``dataset_index[r]`` converte o identificador do pool (linha do store) na posição
    do dataset. Quando omitido, assume-se a identidade.
    """

    def __init__(self, dataset, dataset_index: Optional[Sequence[int]] = None):
        self.dataset = dataset
        self.dataset_index = None if dataset_index is None else np.asarray(dataset_index, dtype=np.int64)
        self.n_queries = 0

    def query(self, pool_indices: Sequence[int]) -> List[LabelRecord]:
        out = []
        for p in np.asarray(pool_indices, dtype=np.int64):
            d = int(p if self.dataset_index is None else self.dataset_index[p])
            extra = {}
            ref = getattr(self.dataset, "reference_triples", None)
            if ref is not None:
                triples = ref(d)
                if triples is not None:
                    extra["reference_triples"] = triples
            out.append(LabelRecord(int(p), d, self.dataset.image_key(d), list(self.dataset.captions(d)), extra))
        self.n_queries += len(out)
        return out


class ActiveLearningLoop:
    def __init__(self, strategy: SelectionStrategy, n_pool: int, cfg: CycleConfig,
                 oracle: Optional[Oracle] = None,
                 balancer: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 metrics: Optional[CoverageMetrics] = None, strata: Optional[Sequence[int]] = None):
        if cfg.init_size + cfg.budget > n_pool:
            raise ValueError("init_size + budget excede o tamanho do pool")
        self.strategy, self.n_pool, self.cfg = strategy, int(n_pool), cfg
        self.oracle, self.balancer, self.metrics = oracle, balancer, metrics
        if strata is not None and len(strata) != self.n_pool:
            raise ValueError("strata deve ter uma classe por imagem do pool")
        self.strata = strata
        self.ledger = LabelLedger(self.n_pool, budget=cfg.budget)

    # ------------------------------------------------------------------
    def initialize(self) -> LabelLedger:
        cfg = self.cfg
        rng = np.random.default_rng([cfg.seed, 0])
        if self.strata is None:
            init = np.sort(rng.choice(self.n_pool, size=cfg.init_size, replace=False)).astype(np.int64)
        else:
            init = balanced_sample(self.strata, cfg.init_size, rng)
        labels = self.oracle.query(init) if self.oracle else None
        m = self.metrics.update(init) if self.metrics else {}
        self.strategy.reset()
        self.strategy.commit(init)
        self.ledger.register_initial(init, labels, m)
        return self.ledger

    def step(self) -> CycleRecord:
        k = self.ledger.n_cycles + 1
        cand = self.ledger.unlabeled_indices()
        budget = min(self.cfg.budget, cand.size)
        rng = np.random.default_rng([self.cfg.seed, 1, k])
        t0 = time.perf_counter()
        res = self.strategy.select(cand, budget, rng)
        seconds = time.perf_counter() - t0
        sel = np.asarray(res.indices, dtype=np.int64)
        if sel.size > budget:
            raise RuntimeError(f"{self.strategy.name}: selecionou {sel.size} > orçamento {budget}")
        if not np.isin(sel, cand).all():
            raise RuntimeError(f"{self.strategy.name}: selecionou imagens já rotuladas")
        acc = sel if self.balancer is None else np.asarray(self.balancer(sel), dtype=np.int64)
        labels = self.oracle.query(acc) if self.oracle else None
        m = self.metrics.update(acc) if self.metrics else {}
        m.update({"n_selected": float(sel.size), "n_accepted": float(acc.size),
                  "n_scored": float(res.n_scored), "n_random_fill": float(res.n_random_fill),
                  "mean_score": float(res.scores[:res.n_scored].mean()) if res.n_scored else float("nan"),
                  "fill_frac": res.n_random_fill / sel.size if sel.size else float("nan"),
                  "select_seconds": seconds})
        if self.metrics:                                   # pool não rotulado antes da seleção
            m["ineligible_frac_pool"] = float(1.0 - self.metrics.ref.eligible[cand].mean())
        m.update(res.info)
        rec = self.ledger.register_cycle(k, sel, acc, res.scores, res.n_scored, res.n_random_fill, labels, m)
        self.strategy.commit(acc)
        return rec

    def run(self) -> LabelLedger:
        self.initialize()
        for _ in range(self.cfg.n_cycles):
            if self.ledger.unlabeled_indices().size == 0:
                break
            self.step()
        self.ledger.assert_consistent()
        return self.ledger
