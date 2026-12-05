"""Executa os ciclos de seleção (caso padrão e ablações de penalidade e de assinatura).

Exemplo::

    python scripts/run_experiment.py --graphs graphs/coco_reltr --out runs/coco_reltr \
        --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 \
        --dataset coco --root /data/coco --save-labels

A seleção usa as confianças na escala do RelTR. Grafos de outro gerador exigem em ``--align-ref`` os do RelTR do
mesmo dataset, e o alinhamento é o mesmo da análise de distribuições (50 melhores arestas por imagem)::

    python scripts/run_experiment.py --graphs F:/GRAFOS/coco_egtr --align-ref F:/GRAFOS/coco_reltr --out runs/coco_egtr

Sem ``--dataset``, o oráculo não é consultado (o registro guarda apenas os índices). Com ele, o rótulo
verdadeiro (legendas e, no VG, o grafo de referência) é revelado após cada seleção.
Saídas: ``metrics.csv`` (uma linha por variante, semente e ciclo), ``ledger_<variante>_seed<s>.json``
e ``config.json``.
"""
import argparse

import _common as C
from sgal.cycle import CycleConfig
from sgal.experiments import run_experiments
from sgal.graphs import SceneGraphStore, align_to_reference


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--align-ref", default=None, metavar="PASTA",
                   help="grafos do RelTR do mesmo dataset, obrigatórios quando --graphs vem de outro gerador")
    p.add_argument("--cycles", type=int, default=10)
    p.add_argument("--budget", type=int, default=500, help="orçamento por ciclo (imagens)")
    p.add_argument("--init-size", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="sementes mestras (padrão: 42 43 44)")
    p.add_argument("--include", nargs="*", default=None, help="subconjunto de variantes")
    p.add_argument("--save-labels", action="store_true", help="grava os rótulos revelados no ledger")
    C.add_subgraph_args(p)
    C.add_dataset_args(p, required=False)
    C.add_sgg_assets_args(p)
    a = p.parse_args()
    C.ensure_sgg_assets(a)                                   # clona/baixa RelTR e EGTR se a pasta estiver ausente

    store = SceneGraphStore.load_dir(a.graphs)
    try:
        align_to_reference(store, SceneGraphStore.load_dir(a.align_ref) if a.align_ref else None)
    except ValueError as e:
        p.error(f"--align-ref: {e}")
    ds =C.dataset_from_args(a) if a.dataset else None
    res = run_experiments(store, CycleConfig(a.cycles, a.budget, a.init_size), seeds=a.seeds,
                          base_cfg=C.subgraph_cfg_from_args(a), dataset=ds,
                          include=a.include, out_dir=a.out, save_labels=a.save_labels)
    print(f"{'variante':18s} cobertura final (média das sementes)")
    for name, per_seed in res.items():
        cov = sum(L.records[L.n_cycles].metrics["cov_all"] for L in per_seed.values()) / len(per_seed)
        print(f"{name:18s} {cov:.3f}")


if __name__ == "__main__":
    main()
