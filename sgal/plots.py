"""Gráficos dos ciclos de seleção, a partir de ``metrics.csv`` e dos ledgers gravados por ``run_experiments``.

Uso típico::

    from sgal.plots import plot_all
    plot_all("runs/coco_reltr", "figs/coco_reltr", title="COCO, RelTR", formats=("png", "pdf"))

Cada gráfico mostra a média entre sementes e uma faixa de um desvio padrão. Variantes são
identificadas por cor, marcador e estilo de linha (a cor não é o único canal). Os dados agregados
usados em cada figura são gravados em CSV (``curves_<métrica>.csv`` e ``final_summary.csv``),
de modo que as figuras possam ser refeitas ou reformatadas depois.
"""
from __future__ import annotations

import csv
import glob
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Cores categóricas em ordem fixa, uma por variante (paleta validada: separação adjacente e piso de visão normal).
VARIANT_STYLE: Dict[str, dict] = {
    "sg_soft_triple": dict(color="#2a78d6", marker="o", ls="-", label="grafos de cena (padrão: penalização suave)", lw=2.2),
    "sg_hard_triple": dict(color="#eb6834", marker="s", ls="--", label="ablação: penalização dura", lw=1.8),
    "sg_soft_nbr": dict(color="#e87ba4", marker="D", ls=":", label="ablação: assinatura com vizinhança", lw=1.8),
    "sg_soft_mean": dict(color="#eda100", marker="P", ls="--", label="ablação: escore por média", lw=1.8),
    "random": dict(color="#6b6a66", marker="x", ls="-", label="aleatório (controle)", lw=1.6),
}
_FALLBACK = ["#e34948"]

METRIC_LABELS: Dict[str, str] = {
    "cov_all": "cobertura de assinaturas (todas)",
    "cov_plus": "cobertura de assinaturas de g+",
    "cov_minus": "cobertura de assinaturas de g-",
    "n_new_sigs": "assinaturas novas no lote",
    "redundancy": "redundância do lote",
    "eligible_frac_batch": "fração elegível do lote",
    "tail_share_batch": "fração de cauda no lote",
    "pred_entropy": "entropia de predicados do lote",
    "n_random_fill": "imagens do lote por preenchimento aleatório",
    "n_rejected_hard": "imagens rejeitadas pela regra dura",
    "F_coverage": "cobertura de relações F",
    "n_covered_sigs": "assinaturas distintas cobertas",
    "repeat_rate": "assinaturas do lote já presentes na base",
    "intra_repeat_rate": "repetição dentro do lote",
    "fill_frac": "fração do lote por preenchimento",
    "ineligible_frac_pool": "fração inelegível do pool",
    "select_seconds": "tempo de seleção (s)",
}
DEFAULT_METRICS = ("F_coverage", "cov_all", "cov_plus", "cov_minus", "n_new_sigs", "redundancy", "repeat_rate",
                   "intra_repeat_rate", "pred_entropy")
_INK, _MUTED, _GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ----------------------------------------------------------------------------- leitura e agregação
def load_metrics_csv(path: str) -> List[dict]:
    """Lê ``metrics.csv`` (sem pandas). Campos vazios viram NaN. ``variant`` permanece texto."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out = {}
            for k, v in r.items():
                if k == "variant":
                    out[k] = v
                else:
                    try:
                        out[k] = float(v) if v not in ("", None) else float("nan")
                    except ValueError:
                        out[k] = float("nan")
            rows.append(out)
    if not rows:
        raise ValueError(f"{path} está vazio")
    return rows


def aggregate(rows: Sequence[dict], metric: str) -> Dict[str, dict]:
    """``{variante: {cycle, n_labeled, mean, std, n_seeds}}`` (média e desvio entre sementes, ignorando NaN)."""
    out: Dict[str, dict] = {}
    for v in dict.fromkeys(r["variant"] for r in rows):
        rv = [r for r in rows if r["variant"] == v]
        cycles = sorted({int(r["cycle"]) for r in rv})
        mean, std, nl, ns = [], [], [], []
        for c in cycles:
            vals = np.array([r[metric] for r in rv if int(r["cycle"]) == c and metric in r], dtype=float)
            ok = vals[~np.isnan(vals)]
            mean.append(ok.mean() if ok.size else np.nan)
            std.append(ok.std() if ok.size else np.nan)
            ns.append(ok.size)
            nl.append(np.nanmean([r["n_labeled"] for r in rv if int(r["cycle"]) == c]))
        out[v] = dict(cycle=np.array(cycles), n_labeled=np.array(nl), mean=np.array(mean), std=np.array(std),
                      n_seeds=np.array(ns))
    return out


def _style(variant: str, k: int) -> dict:
    if variant in VARIANT_STYLE:
        return VARIANT_STYLE[variant]
    return dict(color=_FALLBACK[k % len(_FALLBACK)], marker="P", ls="-", label=variant, lw=1.8)


def _order(variants: Iterable[str]) -> List[str]:
    known = [v for v in VARIANT_STYLE if v in variants]
    return known + [v for v in variants if v not in VARIANT_STYLE]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": _MUTED, "axes.labelcolor": _INK, "text.color": _INK,
        "xtick.color": _MUTED, "ytick.color": _MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": _GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "figure.dpi": 100,
    })
    return plt


def _save(fig, out_base: str, formats: Sequence[str]) -> List[str]:
    paths = []
    for fmt in formats:
        p = f"{out_base}.{fmt}"
        fig.savefig(p, dpi=200 if fmt == "png" else None, bbox_inches="tight")
        paths.append(p)
    return paths


def _draw(ax, agg: Dict[str, dict], x: str, band: bool = True):
    for k, v in enumerate(_order(agg)):
        a, s = agg[v], _style(v, k)
        xs = a[x]
        ax.plot(xs, a["mean"], color=s["color"], marker=s["marker"], ls=s["ls"], lw=s["lw"], ms=5.5,
                markeredgecolor="#fcfcfb", markeredgewidth=0.8, label=s["label"], zorder=3)
        if band and np.nanmax(a["n_seeds"]) > 1:
            ax.fill_between(xs, a["mean"] - a["std"], a["mean"] + a["std"], color=s["color"], alpha=0.14, lw=0, zorder=2)


def _xlabel(x: str) -> str:
    return "ciclo de aprendizado ativo" if x == "cycle" else "imagens rotuladas"


def _write_curves_csv(agg: Dict[str, dict], path: str):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "cycle", "n_labeled", "mean", "std", "n_seeds"])
        for v, a in agg.items():
            for i in range(a["cycle"].size):
                w.writerow([v, int(a["cycle"][i]), a["n_labeled"][i], a["mean"][i], a["std"][i], int(a["n_seeds"][i])])


# ----------------------------------------------------------------------------- figuras
def plot_cycle_metrics(rows: Sequence[dict], out_dir: str, metrics: Sequence[str] = DEFAULT_METRICS,
                       x: str = "cycle", title: str = "", formats: Sequence[str] = ("png",)) -> List[str]:
    """Uma figura por métrica (``<métrica>.<fmt>``) e um painel com todas (``panel.<fmt>``)."""
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    metrics = [m for m in metrics if m in rows[0]]
    paths: List[str] = []
    aggs = {m: aggregate(rows, m) for m in metrics}
    for m, agg in aggs.items():
        _write_curves_csv(agg, os.path.join(out_dir, f"curves_{m}.csv"))
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        _draw(ax, agg, x)
        ax.set_xlabel(_xlabel(x)); ax.set_ylabel(METRIC_LABELS.get(m, m))
        if m.startswith("cov") or m.endswith("_frac_batch") or m.endswith("share_batch"):
            ax.set_ylim(bottom=0)
        if title:
            ax.set_title(title, fontsize=10, color=_MUTED, loc="left")
        ax.legend(fontsize=8, loc="best")
        paths += _save(fig, os.path.join(out_dir, m), formats)
        plt.close(fig)
    if len(metrics) > 1:
        n = len(metrics); nc = 3 if n > 4 else 2; nr = int(np.ceil(n / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 3.3 * nr), squeeze=False)
        for ax, m in zip(axes.flat, metrics):
            _draw(ax, aggs[m], x)
            ax.set_xlabel(_xlabel(x), fontsize=9); ax.set_title(METRIC_LABELS.get(m, m), fontsize=10)
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=min(len(l), 3), fontsize=9, bbox_to_anchor=(0.5, -0.02))
        if title:
            fig.suptitle(title, fontsize=11, x=0.01, ha="left", color=_MUTED)
        fig.tight_layout(rect=(0, 0.06 if nr > 1 else 0.1, 1, 1))
        paths += _save(fig, os.path.join(out_dir, "panel"), formats)
        plt.close(fig)
    return paths


def _paired_diff(rows: Sequence[dict], metric: str) -> List[dict]:
    """Linhas das variantes com ``metric`` trocada pela diferença para o aleatório da mesma semente e ciclo."""
    base = {(int(r["seed"]), int(r["cycle"])): r[metric] for r in rows if r["variant"] == "random"}
    diff = []
    for r in rows:
        if r["variant"] == "random" or (int(r["seed"]), int(r["cycle"])) not in base:
            continue
        d = dict(r); d[metric] = r[metric] - base[(int(r["seed"]), int(r["cycle"]))]
        diff.append(d)
    return diff


def plot_gain_over_random(rows: Sequence[dict], out_dir: str, metric: str = "cov_all", x: str = "cycle",
                          title: str = "", formats: Sequence[str] = ("png",)) -> List[str]:
    """Diferença de uma métrica em relação ao controle aleatório, por semente (pareada), com média e faixa."""
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    if "random" not in {r["variant"] for r in rows}:
        return []
    agg = aggregate(_paired_diff(rows, metric), metric)
    _write_curves_csv(agg, os.path.join(out_dir, f"gain_{metric}.csv"))
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    ax.axhline(0, color=_MUTED, lw=1.0, zorder=1)
    _draw(ax, agg, x)
    ax.set_xlabel(_xlabel(x)); ax.set_ylabel(f"{METRIC_LABELS.get(metric, metric)}\n(diferença para o aleatório)")
    if title:
        ax.set_title(title, fontsize=10, color=_MUTED, loc="left")
    ax.legend(fontsize=8, loc="best")
    paths = _save(fig, os.path.join(out_dir, f"gain_{metric}"), formats)
    plt.close(fig)
    return paths


def _read_ledgers(runs_dir: str):
    from .tracking import LabelLedger
    out: Dict[str, Dict[int, "LabelLedger"]] = {}
    for p in sorted(glob.glob(os.path.join(runs_dir, "ledger_*_seed*.json"))):
        m = re.match(r"ledger_(.+)_seed(\d+)\.json$", os.path.basename(p))
        if m:
            out.setdefault(m.group(1), {})[int(m.group(2))] = LabelLedger.load(p)
    return out


def plot_selection_overlap(runs_dir: str, out_dir: str, title: str = "", formats: Sequence[str] = ("png",)
                           ) -> List[str]:
    """Matriz de Jaccard entre as imagens selecionadas (sem a base inicial, comum a todas) por cada
    par de variantes, ao final dos ciclos. Média entre sementes."""
    ledgers = _read_ledgers(runs_dir)
    if len(ledgers) < 2:
        return []
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    os.makedirs(out_dir, exist_ok=True)
    names = _order(ledgers)
    seeds = sorted(set.intersection(*[set(v) for v in ledgers.values()]))
    M = np.zeros((len(names), len(names)))
    for s in seeds:
        sets = {n: set(ledgers[n][s].labeled_indices().tolist()) - set(ledgers[n][s].initial.tolist()) for n in names}
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                u = len(sets[a] | sets[b])
                M[i, j] += (len(sets[a] & sets[b]) / u) if u else 1.0
    M /= max(len(seeds), 1)
    with open(os.path.join(out_dir, "overlap_jaccard.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow([""] + names)
        for n, row in zip(names, M):
            w.writerow([n] + [f"{v:.4f}" for v in row])
    cmap = LinearSegmentedColormap.from_list("seq_blue", ["#eef3fb", "#2a78d6", "#0b2f66"])
    fig, ax = plt.subplots(figsize=(1.1 * len(names) + 3.2, 1.0 * len(names) + 2.4))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(names))); ax.set_yticks(range(len(names)))
    short = [_style(n, k)["label"].split(" (")[0] for k, n in enumerate(names)]
    ax.set_xticklabels(short, rotation=35, ha="right", fontsize=8); ax.set_yticklabels(short, fontsize=8)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="#fcfcfb" if M[i, j] > 0.55 else _INK)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="índice de Jaccard")
    ax.set_title(title or "sobreposição das imagens selecionadas", fontsize=10, color=_MUTED, loc="left")
    paths = _save(fig, os.path.join(out_dir, "overlap_jaccard"), formats)
    plt.close(fig)
    return paths


# (chave, título em forma de pergunta, eixo y, escala, inclui o ciclo 0)
COVERAGE_PANELS = (
    ("cov_all", "Quanto das relações do pool já foi coberto?", "assinaturas do pool cobertas (%)", 100.0, True),
    ("gain_cov_all", "Quanto a mais que o aleatório?", "diferença para o aleatório (p.p.)", 100.0, True),
    ("cov_plus", "Relações de alta confiança (g+)", "assinaturas de g+ cobertas (%)", 100.0, True),
    ("cov_minus", "Relações incertas (g-)", "assinaturas de g- cobertas (%)", 100.0, True),
    ("F_coverage", "Cobertura de relações (função maximizada)", "cobertura de relações", 1.0, True),
    ("n_new_sigs", "O lote ainda traz relações novas?", "assinaturas inéditas no lote", 1.0, False),
)


def _scaled(agg: Dict[str, dict], k: float, keep_initial: bool) -> Dict[str, dict]:
    out = {}
    for v, a in agg.items():
        m = np.ones(a["cycle"].size, dtype=bool) if keep_initial else a["cycle"] > 0
        out[v] = {**{f: a[f][m] for f in ("cycle", "n_labeled", "n_seeds")}, "mean": a["mean"][m] * k, "std": a["std"][m] * k}
    return out


def plot_coverage(rows: Sequence[dict], out_dir: str, title: str = "", formats: Sequence[str] = ("png",)) -> List[str]:
    """Figuras de leitura rápida das métricas de cobertura.

    ``cobertura``: seis painéis em função das imagens rotuladas, cada um com uma pergunta no título (cobertura do pool,
    ganho pareado sobre o aleatório em pontos percentuais, cobertura de g+ e de g-, a função maximizada e assinaturas inéditas por
    lote, este sem a base inicial). ``cobertura_final``: cobertura no último ciclo por variante (todas, g+ e g-), com
    o valor escrito na barra. Média entre sementes e faixa (ou barra de erro) de um desvio padrão. Os números das
    figuras vão para ``cobertura_curvas.csv`` e ``cobertura_final.csv``.
    """
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    panels, long_rows = [], []
    for key, q, ylab, k, keep0 in COVERAGE_PANELS:
        if key == "gain_cov_all":
            if "random" not in {r["variant"] for r in rows} or "cov_all" not in rows[0]:
                continue
            agg = aggregate(_paired_diff(rows, "cov_all"), "cov_all")
        elif key in rows[0]:
            agg = aggregate(rows, key)
        else:
            continue
        agg = _scaled(agg, k, keep0)
        panels.append((key, q, ylab, agg))
        for v, a in agg.items():
            for i in range(a["cycle"].size):
                long_rows.append([key, v, int(a["cycle"][i]), a["n_labeled"][i], a["mean"][i], a["std"][i], int(a["n_seeds"][i])])
    if not panels:
        return paths
    with open(os.path.join(out_dir, "cobertura_curvas.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["metric", "variant", "cycle", "n_labeled", "mean", "std", "n_seeds"]); w.writerows(long_rows)

    nc = 3; nr = int(np.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.8 * nc, 3.5 * nr), squeeze=False)
    for ax, (key, q, ylab, agg) in zip(axes.flat, panels):
        if key == "gain_cov_all":
            ax.axhline(0, color=_MUTED, lw=1.0, zorder=1)
        _draw(ax, agg, "n_labeled")
        ax.set_title(q, fontsize=10, loc="left"); ax.set_ylabel(ylab, fontsize=9); ax.set_xlabel("imagens rotuladas", fontsize=9)
        if key.startswith("cov"):
            ax.set_ylim(0, 100)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 3), fontsize=9, bbox_to_anchor=(0.5, -0.01))
    n_seeds = len({r["seed"] for r in rows})
    fig.suptitle(f"Cobertura de relações{': ' + title if title else ''}  (média de {n_seeds} sementes, faixa de 1 desvio padrão)",
                 fontsize=11, x=0.01, ha="left", color=_MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    paths += _save(fig, os.path.join(out_dir, "cobertura"), formats)
    plt.close(fig)

    finals = [(m, lab) for m, lab in (("cov_all", "todas as relações"), ("cov_plus", "alta confiança (g+)"),
                                      ("cov_minus", "incertas (g-)")) if m in rows[0]]
    names = _order(dict.fromkeys(r["variant"] for r in rows))[::-1]          # a primeira variante fica no topo
    fig, axes = plt.subplots(1, len(finals), figsize=(4.4 * len(finals) + 1.5, 0.55 * len(names) + 1.6), squeeze=False,
                             sharey=True)
    table = []
    for ax, (m, lab) in zip(axes[0], finals):
        agg = aggregate(rows, m)
        for y, v in enumerate(names):
            s_ = _style(v, y)
            mean, sd = 100 * agg[v]["mean"][-1], 100 * agg[v]["std"][-1]
            ax.barh(y, mean, height=0.62, color=s_["color"], edgecolor="#fcfcfb", linewidth=2, zorder=3)
            if sd > 0:
                ax.errorbar(mean, y, xerr=sd, color=_INK, lw=1, capsize=3, zorder=4)
            ax.text(min(mean + sd, 100) + 1.5, y, f"{mean:.1f}%", va="center", fontsize=8, color=_INK)
            table.append([m, v, int(agg[v]["cycle"][-1]), agg[v]["n_labeled"][-1], mean, sd])
        ax.set_xlim(0, 112); ax.set_title(lab, fontsize=10, loc="left"); ax.set_xlabel("cobertas no último ciclo (%)", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(names)))
    axes[0][0].set_yticklabels([_style(v, k)["label"] for k, v in enumerate(names)], fontsize=8)
    fig.suptitle(f"Cobertura final{': ' + title if title else ''}", fontsize=11, x=0.01, ha="left", color=_MUTED)
    fig.tight_layout()
    paths += _save(fig, os.path.join(out_dir, "cobertura_final"), formats)
    plt.close(fig)
    with open(os.path.join(out_dir, "cobertura_final.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["metric", "variant", "cycle", "n_labeled", "mean_pct", "std_pct"]); w.writerows(table)
    return paths


def write_final_summary(rows: Sequence[dict], out_path: str, metrics: Sequence[str] = DEFAULT_METRICS) -> str:
    """Tabela (média e desvio entre sementes) dos valores no último ciclo, por variante."""
    metrics = [m for m in metrics if m in rows[0]]
    last = int(max(r["cycle"] for r in rows))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "cycle"] + [f"{m}_{s}" for m in metrics for s in ("mean", "std")])
        for v in _order(dict.fromkeys(r["variant"] for r in rows)):
            line = [v, last]
            for m in metrics:
                a = aggregate([r for r in rows if r["variant"] == v], m)[v]
                line += [f"{a['mean'][-1]:.4f}", f"{a['std'][-1]:.4f}"]
            w.writerow(line)
    return out_path


def plot_all(runs_dir: str, out_dir: str, title: str = "", x: str = "cycle",
             formats: Sequence[str] = ("png",), metrics: Sequence[str] = DEFAULT_METRICS) -> List[str]:
    """Gera todas as figuras e tabelas a partir de uma pasta de ``run_experiments``."""
    rows = load_metrics_csv(os.path.join(runs_dir, "metrics.csv"))
    os.makedirs(out_dir, exist_ok=True)
    paths = plot_cycle_metrics(rows, out_dir, metrics, x, title, formats)
    paths += plot_gain_over_random(rows, out_dir, "cov_all", x, title, formats)
    paths += plot_selection_overlap(runs_dir, out_dir, title, formats)
    paths.append(write_final_summary(rows, os.path.join(out_dir, "final_summary.csv"), metrics))
    return paths
