"""Gráficos dos ciclos de seleção, a partir de ``metrics.csv`` e dos ledgers gravados por ``run_experiments``.

Uso típico::

    from sgal.plots import plot_all
    plot_all("runs/coco_reltr", "figs/coco_reltr", title="COCO, RelTR", formats=("png", "pdf"))

Cada gráfico mostra a média entre sementes e uma faixa de um desvio padrão amostral (``ddof = 1``). Variantes são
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
    "sg_soft_static": dict(color="#00b894", marker="v", ls="-.", label="ablação: contagens estáticas", lw=1.8),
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


def _sd(v: np.ndarray) -> float:
    """Desvio padrão amostral (``ddof = 1``). Com uma única semente vale 0, e sem nenhuma, NaN."""
    return float(v.std(ddof=1)) if v.size > 1 else (0.0 if v.size else float("nan"))


def aggregate(rows: Sequence[dict], metric: str) -> Dict[str, dict]:
    """``{variante: {cycle, n_labeled, mean, std, n_seeds}}`` (média e desvio amostral entre sementes, ignorando NaN)."""
    out: Dict[str, dict] = {}
    for v in dict.fromkeys(r["variant"] for r in rows):
        rv = [r for r in rows if r["variant"] == v]
        cycles = sorted({int(r["cycle"]) for r in rv})
        mean, std, nl, ns = [], [], [], []
        for c in cycles:
            vals = np.array([r[metric] for r in rv if int(r["cycle"]) == c and metric in r], dtype=float)
            ok = vals[~np.isnan(vals)]
            mean.append(ok.mean() if ok.size else np.nan)
            std.append(_sd(ok))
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


# ----------------------------------------------------------------------------- comparação pareada
PROPOSAL = "sg_soft_triple"
LOWER_IS_BETTER = frozenset({"repeat_rate", "intra_repeat_rate", "fill_frac", "redundancy"})
PAIRED_METRICS = ("cov_all", "cov_plus", "cov_minus", "F_coverage", "intra_repeat_rate", "fill_frac")


def aulc(x: Sequence[float], y: Sequence[float]) -> float:
    """Área sob a curva de aprendizado pela regra do trapézio, dividida pela extensão de ``x``.

    O resultado fica na unidade da métrica (a altura média da curva), o que permite comparar curvas de extensões
    diferentes. Pontos com NaN são ignorados, e com um único ponto o valor é o próprio ponto.
    """
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if x.size == 0:
        return float("nan")
    if x.size == 1 or x[-1] == x[0]:
        return float(y.mean())
    return float(((y[1:] + y[:-1]) / 2 * np.diff(x)).sum() / (x[-1] - x[0]))


def paired_comparison(rows: Sequence[dict], metrics: Sequence[str] = PAIRED_METRICS,
                      proposal: str = PROPOSAL) -> List[dict]:
    """Proposta contra cada alternativa, semente a semente, na AULC e no valor do último ciclo.

    Para cada métrica, alternativa e estatística (``aulc`` ou ``final``): média e desvio amostral da proposta, da
    alternativa e da diferença ``proposta - alternativa`` calculada em cada semente, e ``wins``, o número de sementes em
    que a proposta é melhor (maior, ou menor nas métricas de ``LOWER_IS_BETTER``). Só entram as sementes comuns às
    duas. A curva usa as imagens rotuladas no eixo horizontal.
    """
    curves: Dict[Tuple[str, int], List[dict]] = {}
    for r in rows:
        curves.setdefault((r["variant"], int(r["seed"])), []).append(r)
    for rs in curves.values():
        rs.sort(key=lambda r: r["cycle"])

    def stats(v: str, s: int, m: str) -> Tuple[float, float]:
        rs = curves[(v, s)]
        y = np.array([r.get(m, np.nan) for r in rs], dtype=np.float64)
        last = y[~np.isnan(y)]
        return aulc([r["n_labeled"] for r in rs], y), (float(last[-1]) if last.size else float("nan"))

    variants = _order(dict.fromkeys(r["variant"] for r in rows))
    out: List[dict] = []
    if proposal not in variants:
        return out
    for m in [m for m in metrics if m in rows[0]]:
        for alt in [v for v in variants if v != proposal]:
            seeds = sorted({s for v, s in curves if v == proposal} & {s for v, s in curves if v == alt})
            if not seeds:
                continue
            pairs = [(stats(proposal, s, m), stats(alt, s, m)) for s in seeds]
            for k, name in enumerate(("aulc", "final")):
                p = np.array([a[k] for a, _ in pairs]); q = np.array([b_[k] for _, b_ in pairs])
                d = p - q
                ok = ~np.isnan(d)
                better = d[ok] < 0 if m in LOWER_IS_BETTER else d[ok] > 0
                out.append({"metric": m, "stat": name, "proposal": proposal, "alternative": alt,
                            "proposal_mean": float(np.nanmean(p)), "proposal_std": _sd(p[~np.isnan(p)]),
                            "alternative_mean": float(np.nanmean(q)), "alternative_std": _sd(q[~np.isnan(q)]),
                            "delta_mean": float(d[ok].mean()) if ok.any() else float("nan"), "delta_std": _sd(d[ok]),
                            "wins": int(better.sum()), "n_seeds": int(ok.sum())})
    return out


def write_paired_comparison(table: Sequence[dict], path: str, prefix: Optional[dict] = None) -> str:
    """Grava a tabela de ``paired_comparison`` em CSV. ``prefix`` acrescenta colunas fixas (por exemplo, o dataset)."""
    rows = [{**(prefix or {}), **r} for r in table]
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    return path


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
    ("F_coverage", "Cobertura de relações (função maximizada)", "pontuação de ganho", 1.0, True),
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
    o valor escrito na barra. ``cobertura_ultimos_ciclos``: cobertura, cobertura de g+, função maximizada e fração do
    lote por preenchimento na metade final dos ciclos. Média entre sementes e faixa (ou barra de erro) de um desvio
    padrão amostral. Os números das figuras vão para ``cobertura_curvas.csv``, ``cobertura_final.csv`` e
    ``cobertura_ultimos_ciclos.csv``. ``comparacao_pareada.csv`` traz a proposta contra cada alternativa, semente a
    semente, na AULC e no último ciclo (ver ``paired_comparison``).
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
    paths += _plot_last_cycles(rows, out_dir, title, formats)
    write_paired_comparison(paired_comparison(rows), os.path.join(out_dir, "comparacao_pareada.csv"))
    return paths


# (chave, título, eixo y, escala)
LAST_CYCLE_PANELS = (
    ("cov_all", "Cobertura do pool", "assinaturas do pool cobertas (%)", 100.0),
    ("cov_plus", "Cobertura de g+", "assinaturas de g+ cobertas (%)", 100.0),
    ("F_coverage", "Função maximizada", "pontuação de ganho", 1.0),
    ("fill_frac", "Lote por preenchimento aleatório", "fração do lote (%)", 100.0),
)


def _plot_last_cycles(rows: Sequence[dict], out_dir: str, title: str, formats: Sequence[str]) -> List[str]:
    """``cobertura_ultimos_ciclos``: os painéis de ``LAST_CYCLE_PANELS`` só na metade final dos ciclos (ciclo maior que
    a metade do total), com o eixo vertical ajustado aos dados para que as diferenças entre variantes fiquem visíveis.
    Os números vão para ``cobertura_ultimos_ciclos.csv``."""
    panels = [p for p in LAST_CYCLE_PANELS if p[0] in rows[0]]
    last = int(max(r["cycle"] for r in rows))
    if not panels or last < 2:
        return []
    plt = _plt()
    keep = [r for r in rows if r["cycle"] > last / 2]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.5), squeeze=False)
    long_rows = []
    for ax, (key, q, ylab, k) in zip(axes[0], panels):
        agg = _scaled(aggregate(keep, key), k, True)
        _draw(ax, agg, "n_labeled")
        ax.set_title(q, fontsize=10, loc="left"); ax.set_ylabel(ylab, fontsize=9); ax.set_xlabel("imagens rotuladas", fontsize=9)
        for v, a in agg.items():
            for i in range(a["cycle"].size):
                long_rows.append([key, v, int(a["cycle"][i]), a["n_labeled"][i], a["mean"][i], a["std"][i], int(a["n_seeds"][i])])
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=min(len(l), 3), fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Últimos ciclos{': ' + title if title else ''}  (ciclos {int(last // 2) + 1} a {last}, média e faixa de 1 desvio padrão)",
                 fontsize=11, x=0.01, ha="left", color=_MUTED)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    paths = _save(fig, os.path.join(out_dir, "cobertura_ultimos_ciclos"), formats)
    plt.close(fig)
    with open(os.path.join(out_dir, "cobertura_ultimos_ciclos.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["metric", "variant", "cycle", "n_labeled", "mean", "std", "n_seeds"]); w.writerows(long_rows)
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


# ----------------------------------------------------------------------------- treino ao fim dos ciclos
MAIN_METRIC = {"classification": ("accuracy", "acurácia no teste (%)"),
               "contrastive": ("mean_recall", "recall médio de recuperação (%)")}
_NAMES = {"nabirds": "NABirds", "catsdogs": "Dogs vs. Cats", "vg": "Visual Genome", "gqa": "GQA",
          "reltr": "RelTR", "egtr": "EGTR", "pix2grp": "Pix2Grp", "graphrcnn": "Graph R-CNN"}
_TEXT_COLS = ("dataset", "model", "task", "sgg", "variant")


def load_training_results(paths: Sequence[str]) -> List[dict]:
    """Lê e junta os ``results.csv`` de ``train_active_learning.py``. Colunas numéricas viram float (vazio é NaN)."""
    rows = []
    for path in paths:
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows.append({k: v if k in _TEXT_COLS else (float(v) if v not in ("", None) else float("nan"))
                             for k, v in r.items()})
    if not rows:
        raise ValueError(f"nenhum resultado em {list(paths)}")
    return rows


def _seed_stats(vals: Sequence[float]) -> Tuple[float, float, int]:
    v = np.asarray(vals, dtype=np.float64)
    v = v[~np.isnan(v)]
    return (float(v.mean()), _sd(v), int(v.size)) if v.size else (np.nan, 0.0, 0)


def _fig_legend(fig, axes) -> None:
    """Uma legenda para a figura, com as entradas de todos os painéis."""
    hl: Dict[str, object] = {}
    for ax in axes.flat:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    fig.legend(list(hl.values()), list(hl), loc="lower center", ncol=min(len(hl), 3), fontsize=9,
               bbox_to_anchor=(0.5, -0.01))


def plot_training_comparison(rows: Sequence[dict], out_dir: str, formats: Sequence[str] = ("png",)) -> List[str]:
    """Figuras comparativas entre datasets, modelos e geradores de grafos.

    ``curvas_desempenho``: um painel por dataset, modelo e gerador, com a métrica principal (acurácia ou recall médio)
    em função das imagens rotuladas, ciclo a ciclo. As demais figuras usam o último ciclo.
    ``comparativo_desempenho``: um painel por dataset e modelo, com a métrica principal por
    gerador e estratégia. ``comparativo_cobertura``: o mesmo arranjo com a cobertura de assinaturas no último ciclo.
    ``ganho_sobre_aleatorio``: diferença pareada por semente entre cada estratégia e o aleatório, em pontos
    percentuais da métrica principal, com todos os datasets no mesmo eixo. Média entre sementes e barra (ou faixa) de um
    desvio padrão amostral. Os números vão para ``curvas_desempenho.csv``, ``comparativo.csv`` e
    ``ganho_sobre_aleatorio.csv``. ``comparacao_pareada.csv`` traz, por dataset, modelo e gerador, a proposta contra
    cada alternativa na métrica principal (AULC e último ciclo, ver ``paired_comparison``).
    """
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    last: Dict[tuple, float] = {}
    for r in rows:
        k = (r["dataset"], r["model"], r["sgg"])
        last[k] = max(last.get(k, 0.0), r.get("cycle", 0.0))
    all_rows, rows = rows, [r for r in rows if r.get("cycle", 0.0) == last[(r["dataset"], r["model"], r["sgg"])]]

    curve_panels = list(dict.fromkeys((r["dataset"], r["model"], r["task"], r["sgg"]) for r in all_rows))
    nc = min(len(curve_panels), 2); nr = int(np.ceil(len(curve_panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.6 * nr), squeeze=False)
    long_rows = []
    for ax, (ds, model, task, sgg) in zip(axes.flat, curve_panels):
        metric, ylab = MAIN_METRIC[task]
        sub = [r for r in all_rows if (r["dataset"], r["model"], r["sgg"]) == (ds, model, sgg)]
        agg = _scaled(aggregate(sub, metric), 100.0, True)
        _draw(ax, agg, "n_labeled")
        ax.set_title(f"{_NAMES.get(ds, ds)} · {model} · {_NAMES.get(sgg, sgg)}", fontsize=10, loc="left")
        ax.set_ylabel(ylab, fontsize=9); ax.set_xlabel("imagens rotuladas", fontsize=9)
        for v, a_ in agg.items():
            for i in range(a_["cycle"].size):
                long_rows.append([ds, model, sgg, metric, v, int(a_["cycle"][i]), a_["n_labeled"][i], a_["mean"][i],
                                  a_["std"][i], int(a_["n_seeds"][i])])
    for ax in list(axes.flat)[len(curve_panels):]:
        ax.set_visible(False)
    _fig_legend(fig, axes)
    fig.suptitle(f"Desempenho por ciclo (média de {len({r['seed'] for r in all_rows})} sementes, faixa de 1 desvio padrão)",
                 fontsize=11, x=0.01, ha="left", color=_MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    paths += _save(fig, os.path.join(out_dir, "curvas_desempenho"), formats)
    plt.close(fig)
    with open(os.path.join(out_dir, "curvas_desempenho.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "model", "sgg", "metric", "variant", "cycle", "n_labeled", "mean_pct", "std_pct", "n_seeds"])
        w.writerows(long_rows)
    paths.append(os.path.join(out_dir, "curvas_desempenho.csv"))
    panels = list(dict.fromkeys((r["dataset"], r["model"], r["task"]) for r in rows))
    sggs = sorted({r["sgg"] for r in rows}, key=lambda s: (s != "reltr", s))
    variants = _order(dict.fromkeys(r["variant"] for r in rows))

    def group(filt) -> Dict[Tuple[str, str], List[dict]]:
        out: Dict[Tuple[str, str], List[dict]] = {}
        for r in rows:
            if filt(r):
                out.setdefault((r["sgg"], r["variant"]), []).append(r)
        return out

    table = []
    numeric = [k for k in rows[0] if k not in _TEXT_COLS and k not in ("seed", "cycle")]
    for ds, model, task in panels:
        for (sgg, v), rs in group(lambda r: (r["dataset"], r["model"]) == (ds, model)).items():
            for m in numeric:
                table.append([ds, model, sgg, v, m, *_seed_stats([r.get(m, np.nan) for r in rs])])
    with open(os.path.join(out_dir, "comparativo.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["dataset", "model", "sgg", "variant", "metric", "mean", "std", "n_seeds"]); w.writerows(table)
    paths.append(os.path.join(out_dir, "comparativo.csv"))

    width = 0.8 / max(len(variants), 1)
    for fname, title, metric_of in (
            ("comparativo_desempenho", "Desempenho no último ciclo", lambda task: MAIN_METRIC[task]),
            ("comparativo_cobertura", "Cobertura de assinaturas no último ciclo",
             lambda task: ("cov_all", "assinaturas do pool cobertas (%)"))):
        nc = min(len(panels), 2); nr = int(np.ceil(len(panels) / nc))
        fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.6 * nr), squeeze=False)
        for ax, (ds, model, task) in zip(axes.flat, panels):
            metric, ylab = metric_of(task)
            g = group(lambda r: (r["dataset"], r["model"]) == (ds, model))
            labeled = set()
            for k, v in enumerate(variants):
                s_ = _style(v, k)
                for x, sgg in enumerate(sggs):
                    if (sgg, v) not in g:
                        continue
                    mean, sd, n = _seed_stats([r.get(metric, np.nan) for r in g[(sgg, v)]])
                    xp = x - 0.4 + width * (k + 0.5)
                    ax.bar(xp, 100 * mean, width, color=s_["color"], edgecolor="#fcfcfb", linewidth=2, zorder=3,
                           label=None if v in labeled else s_["label"])
                    labeled.add(v)
                    if sd > 0:
                        ax.errorbar(xp, 100 * mean, yerr=100 * sd, color=_INK, lw=1, capsize=3, zorder=4)
                    ax.text(xp, 100 * (mean + sd) + 1, f"{100 * mean:.1f}", ha="center", va="bottom", fontsize=7, color=_INK)
            ax.set_xticks(range(len(sggs))); ax.set_xticklabels([_NAMES.get(s, s) for s in sggs])
            ax.set_ylim(0, 108); ax.set_ylabel(ylab, fontsize=9); ax.grid(axis="x", visible=False)
            ax.set_title(f"{_NAMES.get(ds, ds)} · {model}", fontsize=10, loc="left")
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        _fig_legend(fig, axes)
        n_seeds = len({r["seed"] for r in rows})
        fig.suptitle(f"{title} (média de {n_seeds} sementes, barra de 1 desvio padrão)", fontsize=11, x=0.01, ha="left",
                     color=_MUTED)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        paths += _save(fig, os.path.join(out_dir, fname), formats)
        plt.close(fig)

    paired = []
    for ds, model, task, sgg in curve_panels:
        sub_rows = [r for r in all_rows if (r["dataset"], r["model"], r["sgg"]) == (ds, model, sgg)]
        paired += [{"dataset": ds, "model": model, "sgg": sgg, **t}
                   for t in paired_comparison(sub_rows, (MAIN_METRIC[task][0],))]
    paths.append(write_paired_comparison(paired, os.path.join(out_dir, "comparacao_pareada.csv")))

    others = [v for v in variants if v != "random"]
    if "random" not in variants or not others:
        return paths
    groups, gains = [], []
    for ds, model, task in panels:
        metric = MAIN_METRIC[task][0]
        for sgg in sggs:
            base = {r["seed"]: r[metric] for r in rows if (r["dataset"], r["model"], r["sgg"], r["variant"]) == (ds, model, sgg, "random")}
            if not base:
                continue
            groups.append(f"{_NAMES.get(ds, ds)}\n{model}\n{_NAMES.get(sgg, sgg)}")
            for v in others:
                d = [100 * (r[metric] - base[r["seed"]]) for r in rows
                     if (r["dataset"], r["model"], r["sgg"], r["variant"]) == (ds, model, sgg, v) and r["seed"] in base]
                gains.append([ds, model, sgg, v, metric, *_seed_stats(d)])
    if not groups:
        return paths
    w2 = 0.8 / len(others)
    fig, ax = plt.subplots(figsize=(max(5.0, 1.5 * len(groups) + 1.5), 3.8))
    ax.axhline(0, color=_MUTED, lw=1.0, zorder=1)
    for k, v in enumerate(others):
        s_ = _style(v, k)
        pts = [g for g in gains if g[3] == v]
        for gi, g in enumerate(pts):
            xp = gi - 0.4 + w2 * (k + 0.5)
            ax.bar(xp, g[5], w2, color=s_["color"], edgecolor="#fcfcfb", linewidth=2, zorder=3,
                   label=s_["label"] if gi == 0 else None)
            if g[6] > 0:
                ax.errorbar(xp, g[5], yerr=g[6], color=_INK, lw=1, capsize=3, zorder=4)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, fontsize=8); ax.grid(axis="x", visible=False)
    ax.set_ylabel("estratégia menos aleatório (p.p.)", fontsize=9)
    ax.set_title("Ganho sobre o aleatório na métrica principal (acurácia ou recall médio), pareado por semente",
                 fontsize=10, loc="left", color=_MUTED)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    paths += _save(fig, os.path.join(out_dir, "ganho_sobre_aleatorio"), formats)
    plt.close(fig)
    with open(os.path.join(out_dir, "ganho_sobre_aleatorio.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["dataset", "model", "sgg", "variant", "metric", "mean_pp", "std_pp", "n_seeds"]); w.writerows(gains)
    return paths
