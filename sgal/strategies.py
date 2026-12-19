"""Estratégias de seleção de amostras por ciclo.

``SceneGraphStrategy`` implementa o método descrito em ``.claude/docs/pseudo-algoritmo.md``. A contagem ``n(s)`` de
uma assinatura é a soma das massas ``m_I(s)`` das imagens da base rotulada aceita mais o lote em construção. O ganho
de uma imagem em ``s`` é ``H(n(s) + m_I(s)) - H(n(s))``, em que ``H`` é o número harmônico com interpolação linear.
Com massa 1 e contagem inteira, o ganho vale ``1 / (1 + n(s))``.

Opções:

* ``penalty``: ``soft`` (padrão) e ``hard`` (ablação: só é pontuada a imagem em que ``n(s) = 0`` para todo ``s``).
* ``score_mode``: ``sum`` (padrão, ganho marginal da cobertura) e ``mean`` (ablação: média sobre as assinaturas).
* ``counts``: ``incremental`` (padrão) e ``static`` (ablação: o escore é calculado uma única vez com as contagens da
  base, e o lote é formado pelas candidatas de maior escore, sem atualização a cada imagem escolhida).

As contagens acompanham o conjunto rotulado, que cresce a cada ciclo, e o lote em construção.

A montagem do lote é gulosa: a cada passo entra a imagem de maior escore, as massas dela são somadas às contagens e
os escores são reavaliados. Como as contagens só crescem e ``H`` é côncava, o escore de uma imagem nunca aumenta, o
que permite o guloso preguiçoso (``lazy greedy``) com fila de prioridade, equivalente à versão simples. Empates são
resolvidos por uma ordem aleatória com semente, sorteada a cada ciclo.

Se o lote não puder ser completado, as vagas restantes são preenchidas por sorteio entre as imagens inelegíveis. As
imagens rejeitadas pela regra dura não entram no preenchimento, e o lote pode ficar menor que o orçamento.

As contagens da base só mudam em ``commit``, que recebe as imagens aceitas após a etapa opcional de balanceamento.
Imagens removidas pelo balanceamento continuam no conjunto não rotulado e podem ser selecionadas em ciclos
posteriores.
"""
from __future__ import annotations

import heapq
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from .subgraphs import SubgraphIndex

PENALTIES = ("soft", "hard")
SCORE_MODES = ("sum", "mean")
COUNT_MODES = ("incremental", "static")

_HK = np.zeros(1)                       # tabela H_0, H_1, ..., ampliada sob demanda


def harmonic(x) -> np.ndarray:
    """Número harmônico com interpolação linear, ``H(x) = H_k + (x - k) / (k + 1)`` com ``k = piso(x)``, ``x >= 0``."""
    global _HK
    x = np.asarray(x, dtype=np.float64)
    k = np.floor(x).astype(np.int64)
    top = int(k.max()) if k.size else 0
    if top >= _HK.size:
        _HK = np.concatenate([[0.0], np.cumsum(1.0 / np.arange(1, 2 * top + 2))])
    return _HK[k] + (x - k) / (k + 1)


@dataclass
class SelectionResult:
    indices: np.ndarray                 # na ordem de seleção
    scores: np.ndarray                  # escore no momento da seleção (0 no preenchimento)
    n_scored: int                       # selecionadas pelo critério
    n_random_fill: int                  # preenchidas por sorteio
    info: Dict[str, float] = field(default_factory=dict)


def gather_ptr(ptr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Posições planas (formato CSR) de todas as linhas ``rows``."""
    rows = np.asarray(rows, dtype=np.int64)
    if rows.size == 0:
        return np.zeros(0, dtype=np.int64)
    starts = ptr[rows]
    lens = ptr[rows + 1] - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return offs + np.arange(total, dtype=np.int64)


class SelectionStrategy(ABC):
    name: str = "base"

    def reset(self) -> None:
        """Zera o estado interno (início de uma execução)."""

    @abstractmethod
    def select(self, candidates: np.ndarray, budget: int, rng: np.random.Generator) -> SelectionResult:
        """Escolhe até ``budget`` imagens entre ``candidates`` (identificadores do pool)."""

    @abstractmethod
    def commit(self, accepted: np.ndarray) -> None:
        """Informa as imagens que passaram a integrar a base rotulada."""


class RandomStrategy(SelectionStrategy):
    """Seleção aleatória uniforme (controle)."""

    def __init__(self, name: str = "random"):
        self.name = name

    def select(self, candidates, budget, rng):
        cand = np.asarray(candidates, dtype=np.int64)
        k = min(int(budget), cand.size)
        pick = rng.choice(cand, size=k, replace=False) if k else np.zeros(0, dtype=np.int64)
        return SelectionResult(pick, np.zeros(k), 0, k)

    def commit(self, accepted):
        pass


class SceneGraphStrategy(SelectionStrategy):
    """Seleção por cobertura de relações principais (subgrafos g+ e g-)."""

    def __init__(self, index: SubgraphIndex, penalty: str = "soft", name: Optional[str] = None,
                 score_mode: str = "sum", counts: str = "incremental"):
        for what, value, options in (("penalty", penalty, PENALTIES), ("score_mode", score_mode, SCORE_MODES),
                                     ("counts", counts, COUNT_MODES)):
            if value not in options:
                raise ValueError(f"{what} inválida: {value!r}. Opções: {options}")
        self.index = index
        self.penalty, self.score_mode, self.count_mode = penalty, score_mode, counts
        self.name = name or f"sg_{penalty}_{index.cfg.signature}"
        self.counts = np.zeros(index.n_signatures, dtype=np.float64)        # n_R: soma das massas da base

    # ------------------------------------------------------------------ estado
    def reset(self) -> None:
        self.counts[:] = 0

    def commit(self, accepted) -> None:
        acc = np.asarray(accepted, dtype=np.int64)
        pos = gather_ptr(self.index.sig_ptr, acc)
        if pos.size:
            self.counts += np.bincount(self.index.sig_ids[pos], weights=self.index.sig_w[pos],
                                       minlength=self.counts.size)

    # ------------------------------------------------------------------ escores
    def _scores_for(self, rows: np.ndarray, counts: np.ndarray):
        """Escores iniciais vetorizados. Retorna (escore, valido)."""
        ix = self.index
        n = rows.size
        pos = gather_ptr(ix.sig_ptr, rows)
        lens = ix.sig_ptr[rows + 1] - ix.sig_ptr[rows]
        owner = np.repeat(np.arange(n), lens)
        c = counts[ix.sig_ids[pos]]
        gain = harmonic(c + ix.sig_w[pos]) - harmonic(c)
        score = np.bincount(owner, weights=gain, minlength=n)
        if self.score_mode == "mean":
            score = score / np.maximum(lens, 1)
        if self.penalty == "hard":
            return score, np.bincount(owner, weights=(c > 0).astype(np.float64), minlength=n) == 0
        return score, np.ones(n, dtype=bool)

    def _score_one(self, img: int, counts: np.ndarray) -> Optional[float]:
        ix = self.index
        a, b = ix.sig_ptr[img], ix.sig_ptr[img + 1]
        c = counts[ix.sig_ids[a:b]]
        if self.penalty == "hard" and c.any():
            return None
        gain = harmonic(c + ix.sig_w[a:b]) - harmonic(c)
        return round(float(gain.mean() if self.score_mode == "mean" else gain.sum()), 12)

    # ------------------------------------------------------------------ seleção
    def select(self, candidates, budget, rng):
        ix = self.index
        cand = np.asarray(candidates, dtype=np.int64)
        budget = min(int(budget), cand.size)
        elig_mask = ix.eligible[cand]
        elig, inel = cand[elig_mask], cand[~elig_mask]

        work = self.counts.copy()                         # base aceita + lote em construção
        ranks = np.empty(elig.size, dtype=np.int64)       # ordem aleatória para empates
        ranks[rng.permutation(elig.size)] = np.arange(elig.size)
        sc0, ok0 = self._scores_for(elig, work)
        heap = [(-round(float(s), 12), int(r), int(i)) for s, r, i, ok in zip(sc0, ranks, elig, ok0) if ok]
        rejected = [int(i) for i, ok in zip(elig, ok0) if not ok]
        heapq.heapify(heap)

        sel, sel_sc = [], []
        if self.count_mode == "static":                   # escores fixos em n_R: as maiores entram, sem atualização
            top = heapq.nsmallest(budget, heap)
            sel, sel_sc, heap = [i for _, _, i in top], [-neg for neg, _, _ in top], []
        while heap and len(sel) < budget:
            neg, rk, img = heapq.heappop(heap)
            cur = self._score_one(img, work)
            if cur is None:                               # regra dura: já não é inédita
                rejected.append(img)
                continue
            if cur >= -neg - 1e-12:                        # escore não mudou: é o melhor
                sel.append(img); sel_sc.append(cur)
                a, b = ix.sig_ptr[img], ix.sig_ptr[img + 1]
                work[ix.sig_ids[a:b]] += ix.sig_w[a:b]
            else:
                heapq.heappush(heap, (-cur, rk, img))

        n_scored = len(sel)
        fill = np.zeros(0, dtype=np.int64)
        if n_scored < budget:
            k = min(budget - n_scored, inel.size)
            if k:
                fill = rng.choice(inel, size=k, replace=False)
        out = np.concatenate([np.asarray(sel, dtype=np.int64), fill.astype(np.int64)])
        scores = np.concatenate([np.asarray(sel_sc, dtype=np.float64), np.zeros(fill.size)])
        info = {"n_eligible_candidates": float(elig.size), "n_ineligible_candidates": float(inel.size),
                "n_rejected_hard": float(len(rejected))}
        return SelectionResult(out, scores, n_scored, int(fill.size), info)
