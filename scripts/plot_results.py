"""Gera os gráficos dos ciclos a partir de uma pasta de ``run_experiment.py``.

Exemplo::

    python scripts/plot_results.py --runs runs/coco_reltr_tau0.8_bw0.2_c10_b500_i500 --out figs/coco_reltr \
        --title "COCO, RelTR" --formats png pdf

Saídas: uma figura por métrica, ``panel`` (todas as métricas), ``gain_cov_all`` (diferença para o aleatório),
``overlap_jaccard`` (sobreposição entre variantes) e as tabelas CSV usadas nas figuras.
Use ``--x n_labeled`` para o eixo horizontal em imagens rotuladas.
"""
import argparse

import _common as C
from sgal.plots import DEFAULT_METRICS, plot_all  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="pasta com metrics.csv e ledgers")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default="")
    p.add_argument("--x", choices=["cycle", "n_labeled"], default="cycle")
    p.add_argument("--formats", nargs="+", default=["png"], help="png, pdf, svg")
    p.add_argument("--metrics", nargs="+", default=list(DEFAULT_METRICS))
    C.add_sgg_assets_args(p)
    a = p.parse_args()
    C.ensure_sgg_assets(a)                                   # clona/baixa RelTR e EGTR se a pasta estiver ausente
    for f in plot_all(a.runs, a.out, a.title, a.x, a.formats, a.metrics):
        print(f)


if __name__ == "__main__":
    main()
