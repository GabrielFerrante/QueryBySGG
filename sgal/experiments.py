"""Montagem das variantes (padrão e ablações) e execução de vários experimentos.

Variantes construídas por ``build_variants`` (a faixa livre de g- é uma ablação configurada em ``base_cfg``,
por ``gminus_min`` e ``gminus_max``, e vale para todas as variantes da execução):

=================  ===============================================================
nome               descrição
=================  ===============================================================
random             controle, seleção aleatória
sg_soft_triple     caso padrão: penalização suave, assinatura tripla
sg_hard_triple     ablação de penalidade: regra dura
sg_soft_mean       ablação de escore: média sobre as assinaturas (score_mode = mean)
sg_soft_nbr        ablação de assinatura: tripla + vizinhança de 1 salto
sg_soft_static     ablação de contagens: estáticas, só da base rotulada (counts = static)
=================  ===============================================================
"""
from __future__ import annotations

import copy
import csv
import json
import os
from dataclasses import replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from .cycle import ActiveLearningLoop, CycleConfig, Oracle
from .graphs import SceneGraphStore
from .metrics import CoverageMetrics
from .strategies import RandomStrategy, SceneGraphStrategy, SelectionStrategy
from .subgraphs import SubgraphConfig, SubgraphIndex, build_subgraph_index
from .tracking import LabelLedger


def build_variants(store: SceneGraphStore, base_cfg: Optional[SubgraphConfig] = None,
                   include: Optional[Sequence[str]] = None) -> Dict[str, SelectionStrategy]:
    """Cria as estratégias. Cada chamada devolve objetos novos, com estado zerado."""
    base = base_cfg or SubgraphConfig()
    base = replace(base, signature="triple")
    idx_triple = build_subgraph_index(store, base)
    variants: Dict[str, SelectionStrategy] = {
        "random": RandomStrategy(),
        "sg_soft_triple": SceneGraphStrategy(idx_triple, "soft", "sg_soft_triple"),
        "sg_hard_triple": SceneGraphStrategy(idx_triple, "hard", "sg_hard_triple"),
        "sg_soft_mean": SceneGraphStrategy(idx_triple, "soft", "sg_soft_mean", score_mode="mean"),
        "sg_soft_nbr": SceneGraphStrategy(
            build_subgraph_index(store, replace(base, signature="triple_nbr")), "soft", "sg_soft_nbr"),
        "sg_soft_static": SceneGraphStrategy(idx_triple, "soft", "sg_soft_static", counts="static"),
    }
    if include is not None:
        missing = [n for n in include if n not in variants]
        if missing:
            raise KeyError(f"variantes inexistentes: {missing}. Disponíveis: {list(variants)}")
        variants = {n: variants[n] for n in include}
    return variants


def run_dir_name(store: SceneGraphStore, cycle_cfg: CycleConfig, base_cfg: Optional[SubgraphConfig] = None) -> str:
    """Nome da pasta de uma execução: dataset e gerador dos grafos, limiares e ciclos.

    Exemplo: ``coco_egtr_tau0.8_bw0.2_c10_b500_i500``. Sementes e ``--include`` não entram no nome.
    """
    from .analysis import analysis_dir_name
    return (f"{store.meta.get('dataset')}_{store.meta.get('sgg')}_{analysis_dir_name(base_cfg or SubgraphConfig())}"
            f"_c{cycle_cfg.n_cycles}_b{cycle_cfg.budget}_i{cycle_cfg.init_size}")


def run_experiments(store: SceneGraphStore, cycle_cfg: CycleConfig, seeds: Sequence[int] = (0,),
                    base_cfg: Optional[SubgraphConfig] = None, dataset=None,
                    include: Optional[Sequence[str]] = None,
                    out_dir: Optional[str] = None, balancer=None,
                    save_labels: bool = False, strata=None) -> Dict[str, Dict[int, LabelLedger]]:
    """Executa todas as variantes para cada semente. Devolve ``{variante: {semente: ledger}}``.

    Com ``out_dir``, grava ``ledger_<variante>_seed<s>.json`` e ``metrics.csv`` (uma linha
    por variante, semente e ciclo). Com ``save_labels=True``, os rótulos revelados pelo oráculo
    também são gravados no ledger. Com ``strata`` (classe de cada linha do store), a base inicial é balanceada.
    """
    ref_index = build_subgraph_index(store, replace(base_cfg or SubgraphConfig(), signature="triple"))
    oracle = Oracle(dataset, store.dataset_index) if dataset is not None else None
    results: Dict[str, Dict[int, LabelLedger]] = {}
    rows: List[dict] = []
    for seed in seeds:
        variants = build_variants(store, base_cfg, include=include)
        for name, strat in variants.items():
            cfg = replace(cycle_cfg, seed=int(seed))
            loop = ActiveLearningLoop(strat, len(store), cfg, oracle, balancer, CoverageMetrics(ref_index), strata)
            ledger = loop.run()
            results.setdefault(name, {})[int(seed)] = ledger
            sizes = ledger.sizes()
            rows.append({"variant": name, "seed": seed, "cycle": 0, "n_labeled": sizes[0], **ledger.initial_metrics})
            for k in range(1, ledger.n_cycles + 1):
                rows.append({"variant": name, "seed": seed, "cycle": k, "n_labeled": sizes[k],
                             **ledger.records[k].metrics})
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
                ledger.save(os.path.join(out_dir, f"ledger_{name}_seed{seed}.json"), include_labels=save_labels)
    if out_dir and rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader(); w.writerows(rows)
        align = store.conf_transform
        graphs = {"sgg": store.meta.get("sgg"), "dataset": store.meta.get("dataset"),
                  "aligned_to": getattr(align, "reference_name", None),
                  "align_topk": getattr(align, "top_per_image", None)}
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({"graphs": graphs, "cycle": vars(cycle_cfg), "seeds": list(map(int, seeds)),
                       "subgraph": vars(base_cfg or SubgraphConfig()),
                       "variants": list(results)}, f, indent=2)
    return results
