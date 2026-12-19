"""Executa os ciclos de seleção (caso padrão e ablações de penalidade, de escore, de assinatura e de contagens).

Exemplos para os grafos gerados em ``F:/GRAFOS`` (ambiente ``sg``)::

    python scripts/run_experiment.py --graphs F:/GRAFOS/coco_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset coco --root G:/BASES/COCO --save-labels --no-sgg-check

    python scripts/run_experiment.py --graphs F:/GRAFOS/coco_egtr --align-ref F:/GRAFOS/coco_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset coco --root G:/BASES/COCO --save-labels --no-sgg-check

    python scripts/run_experiment.py --graphs F:/GRAFOS/vg_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset vg --root G:/BASES/vg --vg-relationships scene_graphs.json --save-labels --no-sgg-check

    python scripts/run_experiment.py --graphs F:/GRAFOS/vg_egtr --align-ref F:/GRAFOS/vg_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset vg --root G:/BASES/vg --vg-relationships scene_graphs.json --save-labels --no-sgg-check

    python scripts/run_experiment.py --graphs F:/GRAFOS/vg_pix2grp --align-ref F:/GRAFOS/vg_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset vg --root G:/BASES/vg --vg-relationships scene_graphs.json --save-labels --no-sgg-check

    python scripts/run_experiment.py --graphs F:/GRAFOS/gqa_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset gqa --root G:/BASES/GQA --no-sgg-check

    python scripts/run_experiment.py --graphs F:/GRAFOS/gqa_egtr --align-ref F:/GRAFOS/gqa_reltr --out runs --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 --dataset gqa --root G:/BASES/GQA --no-sgg-check

O GQA não tem legendas, então ``--save-labels`` gravaria listas vazias e é omitido. No VG, ``--vg-relationships``
revela também o grafo de referência de cada imagem escolhida. ``--no-sgg-check`` evita verificar RelTR e EGTR, que
este script não usa.

A seleção usa as confianças na escala do RelTR. Grafos de outro gerador exigem em ``--align-ref`` os do RelTR do
mesmo dataset, e o alinhamento é o mesmo da análise de distribuições (50 melhores arestas por imagem)::

    python scripts/run_experiment.py --graphs F:/GRAFOS/coco_egtr --align-ref F:/GRAFOS/coco_reltr --out runs

Cada execução grava numa subpasta de ``--out`` com o dataset e o gerador dos grafos, os limiares e os ciclos, por
exemplo ``runs/coco_egtr_tau0.8_bw0.2_c10_b500_i500``. Repetir a mesma combinação sobrescreve a subpasta. Sementes e
``--include`` não entram no nome.

Sem ``--dataset``, o oráculo não é consultado (o registro guarda apenas os índices). Com ele, o rótulo
verdadeiro (legendas e, no VG, o grafo de referência) é revelado após cada seleção.
Saídas na subpasta: ``metrics.csv`` (uma linha por variante, semente e ciclo), ``ledger_<variante>_seed<s>.json``,
``config.json`` e, em ``figuras/``, os gráficos de cobertura (``cobertura.png`` com as curvas por imagens rotuladas e
``cobertura_final.png`` com o último ciclo e ``cobertura_ultimos_ciclos.png`` com a metade final dos ciclos), com os
números em ``cobertura_curvas.csv``, ``cobertura_final.csv`` e ``cobertura_ultimos_ciclos.csv``, e
``comparacao_pareada.csv``, com a proposta contra cada alternativa, semente a semente, na AULC e no último ciclo.
Os demais gráficos continuam em ``plot_results.py``.
"""
import argparse
import os

import _common as C
from sgal.cycle import CycleConfig
from sgal.experiments import run_dir_name, run_experiments
from sgal.graphs import SceneGraphStore, align_to_reference
from sgal.plots import load_metrics_csv, plot_coverage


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
    ds = C.dataset_from_args(a) if a.dataset else None
    cycle_cfg, sub_cfg = CycleConfig(a.cycles, a.budget, a.init_size), C.subgraph_cfg_from_args(a)
    out = os.path.join(a.out, run_dir_name(store, cycle_cfg, sub_cfg))
    print(f"saída: {out}")
    res = run_experiments(store, cycle_cfg, seeds=a.seeds, base_cfg=sub_cfg, dataset=ds,
                          include=a.include, out_dir=out, save_labels=a.save_labels)
    title = f"{store.meta.get('dataset')}, {store.meta.get('sgg')}"
    for f in plot_coverage(load_metrics_csv(os.path.join(out, "metrics.csv")), os.path.join(out, "figuras"), title):
        print(f)
    print(f"{'variante':18s} cobertura final (média das sementes)")
    for name, per_seed in res.items():
        cov = sum(L.records[L.n_cycles].metrics["cov_all"] for L in per_seed.values()) / len(per_seed)
        print(f"{name:18s} {cov:.3f}")


if __name__ == "__main__":
    main()
