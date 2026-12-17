"""Gráficos comparativos entre datasets, modelos e geradores a partir das pastas de ``train_active_learning.py``.

Exemplo::

    python scripts/plot_training.py --runs runs_treino --out figs/treino --formats png pdf

``--runs`` aceita pastas de execução ou pastas que as contenham (os ``results.csv`` são procurados em toda a árvore).
Saídas: ``curvas_desempenho`` (por ciclo), ``comparativo_desempenho``, ``comparativo_cobertura``, ``ganho_sobre_aleatorio`` (quando o aleatório foi
treinado) e as tabelas ``comparativo.csv`` e ``ganho_sobre_aleatorio.csv``.
"""
import argparse
import glob
import os

import _common  # noqa: F401  (coloca o projeto no sys.path)
from sgal.plots import load_training_results, plot_training_comparison


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--formats", nargs="+", default=["png"], help="png, pdf, svg")
    a = p.parse_args()
    files = sorted({f for r in a.runs for f in glob.glob(os.path.join(r, "**", "results.csv"), recursive=True)})
    if not files:
        p.error(f"nenhum results.csv em {a.runs}")
    for f in plot_training_comparison(load_training_results(files), a.out, a.formats):
        print(f)


if __name__ == "__main__":
    main()
