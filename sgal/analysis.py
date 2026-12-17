"""Entendimento das distribuições de cada dataset e das confianças dos grafos de cena.

Duas funções principais:

``analyze_dataset``
    Estatísticas do próprio dataset (sem grafos): tamanho, legendas por imagem, comprimento
    das legendas e dimensões das imagens (em amostra).

``analyze_graph_store``
    Estatísticas dos grafos gerados por um SGG sobre um dataset:

    * objetos e arestas por imagem;
    * distribuição das confianças das arestas e da maior confiança por imagem;
    * posição dos limiares (``tau_plus`` e faixa de g-) nessas distribuições,
      isto é, que fração das arestas e das imagens cai em cada região;
    * elegibilidade sob a regra g+/g- e varredura de ``tau_plus`` (fração do pool que
      permanece elegível), incluindo a "zona morta" das imagens com arestas, mas sem subgrafo;
    * distribuição de predicados (cauda longa) e de assinaturas (singletons, concentração);
    * potencial de pluralização: quanto das relações principais se repete entre imagens.

``compare_reports`` e ``plot_*`` organizam vários pares (dataset, SGG) lado a lado.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

import numpy as np

from .graphs import SceneGraphStore, rank_within_image
from .subgraphs import ROLE_MINUS, ROLE_PLUS, SubgraphConfig, build_subgraph_index

QUANTILES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)


# ---------------------------------------------------------------------- utilidades
def _f(x) -> float:
    return float(x)


def _quant(x: np.ndarray, qs=QUANTILES) -> Dict[str, float]:
    if x.size == 0:
        return {f"p{q * 100:g}": float("nan") for q in qs}
    v = np.quantile(x, qs)
    return {f"p{q * 100:g}": _f(a) for q, a in zip(qs, v)}


def _describe(x: np.ndarray) -> Dict[str, float]:
    if x.size == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan"),
                **_quant(x)}
    return {"n": int(x.size), "mean": _f(x.mean()), "std": _f(x.std()), "min": _f(x.min()), "max": _f(x.max()),
            **_quant(x)}


def gini(counts: np.ndarray) -> float:
    """Coeficiente de Gini de uma distribuição de contagens (0 = uniforme, 1 = concentrada)."""
    c = np.sort(np.asarray(counts, dtype=np.float64))
    c = c[c >= 0]
    n = c.size
    if n == 0 or c.sum() == 0:
        return float("nan")
    return _f((2 * np.arange(1, n + 1) - n - 1).dot(c) / (n * c.sum()))


def norm_entropy(counts: np.ndarray) -> float:
    """Entropia normalizada pelo logaritmo do número de classes presentes (0 a 1)."""
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0]
    if c.size < 2:
        return float("nan")
    p = c / c.sum()
    return _f(-(p * np.log(p)).sum() / np.log(c.size))


def head_size(counts: np.ndarray, mass: float = 0.8) -> int:
    """Menor número de classes que concentra ``mass`` das ocorrências."""
    c = np.sort(np.asarray(counts, dtype=np.float64))[::-1]
    if c.sum() == 0:
        return 0
    return int(np.searchsorted(np.cumsum(c) / c.sum(), mass) + 1)


def eligibility_fast(conf: np.ndarray, rel_ptr: np.ndarray, valid: np.ndarray, tau_plus: float, band_width: float,
                     gminus_min: Optional[float] = None, gminus_max: Optional[float] = None) -> Dict[str, float]:
    """Contagem vetorizada de imagens com g+, g- e elegíveis (mesma regra de ``subgraphs``)."""
    n_rel = np.diff(rel_ptr)
    ok = valid & (n_rel > 0)
    nz = np.flatnonzero(ok)
    tau_low = round(tau_plus - band_width, 12)                # mesmo arredondamento de SubgraphConfig.tau_low
    single_min = tau_low if gminus_min is None and gminus_max is None else 0.0     # faixa livre: sem limiar
    lo = tau_low if gminus_min is None else gminus_min
    hi = tau_plus if gminus_max is None else min(gminus_max, tau_plus)        # a varredura pode baixar tau+
    if nz.size == 0:
        z = {"with_gplus": 0, "with_gminus": 0, "with_both": 0, "eligible": 0}
        return {**z, "n_images": int(valid.size), "dead_zone": 0, "eligible_frac": 0.0}
    starts = rel_ptr[nz]
    mx = np.maximum.reduceat(conf, starts)
    n_band = np.add.reduceat(((conf >= lo) & (conf < hi)).astype(np.int64), starts)
    single = n_rel[nz] == 1
    has_plus = np.where(single, mx >= single_min, mx >= tau_plus)
    has_minus = (~single) & (n_band > 0)
    elig = has_plus | has_minus
    return {"n_images": int(valid.size), "with_gplus": int(has_plus.sum()), "with_gminus": int(has_minus.sum()),
            "with_both": int((has_plus & has_minus).sum()), "eligible": int(elig.sum()),
            "eligible_frac": _f(elig.sum() / valid.size), "dead_zone": int((~elig).sum())}


# ---------------------------------------------------------------------- relatório
@dataclass
class DistributionReport:
    dataset: str
    sgg: str
    cfg: Dict
    data: Dict
    arrays: Dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def to_dict(self) -> Dict:
        return {"dataset": self.dataset, "sgg": self.sgg, "cfg": self.cfg, **self.data}

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=lambda o: None if o != o else str(o))

    def kpis(self) -> Dict[str, float]:
        d = self.data
        c, e = d["confidence"], d["eligibility"]
        n = max(d["counts"]["n_images"], 1)
        return {
            "images": d["counts"]["n_images"], "empty_graphs_%": 100 * d["counts"]["frac_empty"],
            "rel/img": d["counts"]["relations_per_image"]["mean"], "obj/img": d["counts"]["objects_per_image"]["mean"],
            "conf_median": c["edges"]["p50"], "conf_p95": c["edges"]["p95"],
            "edges>=tau+_%": 100 * c["frac_edges_ge_tau_plus"], "edges_in_band_%": 100 * c["frac_edges_in_band"],
            "img_max>=tau+_%": 100 * c["frac_images_max_ge_tau_plus"],
            "eligible_%": 100 * e["eligible_frac"], "g+_%": 100 * e["with_gplus"] / n, "g-_%": 100 * e["with_gminus"] / n,
            "pred_entropy": d["predicates"]["norm_entropy"], "pred_gini": d["predicates"]["gini"],
            "sig_singletons_%": 100 * d["signatures"]["singleton_share"],
            "plural_potential_%": 100 * d["signatures"]["plural_potential"],
        }

    def to_text(self) -> str:
        k = self.kpis()
        lo, hi = self.cfg["gminus_range"]
        lines = [f"== {self.dataset} / {self.sgg}  (tau+={self.cfg['tau_plus']:g}, faixa g-=[{lo:g}, {hi:g}))"]
        lines += [f"  {n:22s} {v:10.3f}" if isinstance(v, float) else f"  {n:22s} {v:10d}" for n, v in k.items()]
        return "\n".join(lines)


def analysis_dir_name(cfg: SubgraphConfig) -> str:
    """Nome da subpasta de uma execução da análise, a partir dos limiares: ``tau0.8_bw0.2``.

    Na ablação de faixa livre de g- (``gminus_min`` ou ``gminus_max``), os limites efetivos da faixa entram no nome
    (``tau0.8_bw0.2_gm0.3-0.5``), para não sobrescrever a execução com a faixa padrão.
    """
    name = f"tau{cfg.tau_plus:g}_bw{cfg.band_width:g}"
    if cfg.gminus_min is not None or cfg.gminus_max is not None:
        lo, hi = cfg.gminus_range
        name += f"_gm{lo:g}-{hi:g}"
    return name


def analyze_graph_store(store: SceneGraphStore, cfg: Optional[SubgraphConfig] = None,
                        n_bins: int = 20, sweep: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95),
                        top_predicates: int = 15) -> DistributionReport:
    """Resume as distribuições dos grafos e das confianças de um ``SceneGraphStore``."""
    cfg = cfg or SubgraphConfig()
    cfg.validate()
    m = len(store)
    n_rel, n_obj = store.n_rel_per_image(), store.n_obj_per_image()
    valid = store.valid
    data: Dict = {}
    arrays: Dict[str, np.ndarray] = {}
    data["counts"] = {
        "n_images": m, "n_valid": int(valid.sum()), "n_invalid": int((~valid).sum()),
        "frac_empty": _f(((n_rel == 0) & valid).sum() / max(m, 1)),
        "objects_per_image": _describe(n_obj[valid].astype(np.float64)),
        "relations_per_image": _describe(n_rel[valid].astype(np.float64)),
    }
    arrays["rel_per_image"] = n_rel
    edges_ptr = store.rel_ptr
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    conf = store.confidences()
    (lo, hi), tp = cfg.gminus_range, cfg.tau_plus
    has = (n_rel > 0) & valid
    starts = edges_ptr[:-1][has]
    mx = np.maximum.reduceat(conf, starts) if starts.size else np.zeros(0)
    mn = np.minimum.reduceat(conf, starts) if starts.size else np.zeros(0)
    data["confidence"] = {
        "edges": _describe(conf), "image_max": _describe(mx), "image_min": _describe(mn),
        "hist_edges": np.histogram(conf, bins=bins)[0].astype(int).tolist(),
        "hist_image_max": np.histogram(mx, bins=bins)[0].astype(int).tolist(),
        "bins": bins.tolist(),
        "frac_edges_ge_tau_plus": _f((conf >= tp).mean()) if conf.size else float("nan"),
        "frac_edges_in_band": _f(((conf >= lo) & (conf < hi)).mean()) if conf.size else float("nan"),
        "frac_edges_below_band": _f((conf < lo).mean()) if conf.size else float("nan"),
        "percentile_rank_tau_plus": _f((conf < tp).mean() * 100) if conf.size else float("nan"),
        "percentile_rank_tau_low": _f((conf < lo).mean() * 100) if conf.size else float("nan"),
        "frac_images_max_ge_tau_plus": _f((mx >= tp).sum() / max(m, 1)),
        "frac_images_max_in_band": _f(((mx >= lo) & (mx < hi)).sum() / max(m, 1)),
    }
    arrays["conf"] = conf
    arrays["edge_rank"] = rank_within_image(store.rel_owner(), edges_ptr, conf).astype(np.int32)
    free = (cfg.gminus_min, cfg.gminus_max)
    data["eligibility"] = eligibility_fast(conf, edges_ptr, valid, tp, cfg.band_width, *free)
    data["eligibility_sweep"] = [
        {"tau_plus": float(t), **eligibility_fast(conf, edges_ptr, valid, t, cfg.band_width, *free)} for t in sweep]

    # predicados e objetos (arestas de todas as imagens)
    p_names = store.predicate_names
    pred = store.a["rel_pred"].astype(np.int64)
    k_pred = max(len(p_names), int(pred.max()) + 1 if pred.size else 0)
    cnt = np.bincount(pred, minlength=k_pred)
    mean_conf = np.divide(np.bincount(pred, weights=conf, minlength=k_pred), cnt,
                          out=np.full(k_pred, np.nan), where=cnt > 0)
    order = np.argsort(-cnt)[:top_predicates]
    nm = lambda i: p_names[i] if i < len(p_names) else str(i)
    data["predicates"] = {
        "n_present": int((cnt > 0).sum()), "norm_entropy": norm_entropy(cnt), "gini": gini(cnt),
        "head_size_80": head_size(cnt, 0.8), "top5_share": _f(np.sort(cnt)[::-1][:5].sum() / max(cnt.sum(), 1)),
        "top": [{"predicate": nm(int(i)), "count": int(cnt[i]), "share": _f(cnt[i] / max(cnt.sum(), 1)),
                 "mean_conf": _f(mean_conf[i])} for i in order],
    }
    arrays["pred_counts"] = cnt
    lab = store.a["obj_labels"].astype(np.int64)
    o_names = store.object_names
    cnt_o = np.bincount(lab, minlength=max(len(o_names), int(lab.max()) + 1 if lab.size else 0))
    data["objects"] = {"n_present": int((cnt_o > 0).sum()), "norm_entropy": norm_entropy(cnt_o), "gini": gini(cnt_o),
                       "head_size_80": head_size(cnt_o, 0.8)}

    # assinaturas (tripla) e potencial de pluralização
    idx = build_subgraph_index(store, replace(cfg, signature="triple"))
    ids = idx.sig_ids
    img_freq = np.bincount(ids, minlength=idx.n_signatures)           # nº de imagens por assinatura
    elig_rows = np.flatnonzero(idx.eligible)
    plural = np.zeros(m, dtype=bool)
    if ids.size:
        repeated = (img_freq[ids] >= 2).astype(np.float64)
        n_rep = np.bincount(idx.owner, weights=repeated, minlength=m)
        n_sig = np.diff(idx.sig_ptr)
        plural = (n_sig > 0) & (n_rep == n_sig)
    role_p = np.bincount(ids[(idx.sig_role & ROLE_PLUS) > 0], minlength=idx.n_signatures)
    role_m = np.bincount(ids[(idx.sig_role & ROLE_MINUS) > 0], minlength=idx.n_signatures)
    data["signatures"] = {
        "n_distinct": idx.n_signatures, "n_distinct_gplus": int((role_p > 0).sum()),
        "n_distinct_gminus": int((role_m > 0).sum()),
        "singleton_share": _f((img_freq == 1).sum() / max(idx.n_signatures, 1)),
        "images_per_signature": _describe(img_freq.astype(np.float64)),
        "gini": gini(img_freq), "top100_share": _f(np.sort(img_freq)[::-1][:100].sum() / max(img_freq.sum(), 1)),
        "plural_potential": _f(plural[elig_rows].mean()) if elig_rows.size else float("nan"),
        "plural_potential_note": "fração das imagens elegíveis cujas assinaturas aparecem todas em outra imagem",
        "summary": idx.summary(),
        "most_frequent": [{"signature": idx.decode(int(s)), "images": int(img_freq[s])}
                          for s in np.argsort(-img_freq)[:top_predicates]],
    }
    arrays["sig_img_freq"] = img_freq
    cfg_d = {**vars(cfg), "gminus_range": list(cfg.gminus_range)}
    return DistributionReport(str(store.meta.get("dataset", "dataset")), str(store.meta.get("sgg", "sgg")),
                              cfg_d, data, arrays)


# ---------------------------------------------------------------------- dataset
def analyze_dataset(dataset, max_images: Optional[int] = None, seed: int = 0) -> Dict:
    """Estatísticas do dataset (sem grafos). Por padrão (``max_images=None``) todas as imagens são lidas.
    Um inteiro limita a análise a uma amostra aleatória reprodutível, útil quando o tamanho da imagem
    precisa ser obtido abrindo cada arquivo (datasets sem ``image_size``)."""
    from PIL import Image

    n = len(dataset)
    rng = np.random.default_rng([seed, 7])
    if max_images is None or max_images >= n:
        sample = np.arange(n)
    else:
        sample = np.sort(rng.choice(n, size=int(max_images), replace=False))
    n_caps, words, w_px, h_px, bad = [], [], [], [], 0
    for i in sample:
        caps = dataset.captions(int(i))
        n_caps.append(len(caps))
        words += [len(c.split()) for c in caps]
        size = None
        if hasattr(dataset, "image_size"):
            size = dataset.image_size(int(i))
        if not size or not size[0]:
            try:
                path = dataset.image_path(int(i))
                if path:
                    with Image.open(path) as im:                        # lê só o cabeçalho
                        size = im.size
                else:
                    size = dataset.load_image(int(i)).size
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                bad += 1
                size = None
        if size:
            w_px.append(size[0]); h_px.append(size[1])
    w, h = np.asarray(w_px, dtype=np.float64), np.asarray(h_px, dtype=np.float64)
    nc = np.asarray(n_caps, dtype=np.float64)
    return {
        "dataset": getattr(dataset, "name", "dataset"), "n_images": n, "n_sampled": int(sample.size),
        "captions_per_image": _describe(nc), "frac_without_caption": _f((nc == 0).mean()) if nc.size else float("nan"),
        "caption_words": _describe(np.asarray(words, dtype=np.float64)),
        "width_px": _describe(w), "height_px": _describe(h),
        "megapixels": _describe(w * h / 1e6) if w.size else _describe(w),
        "aspect_ratio_w_over_h": _describe(w / np.maximum(h, 1)) if w.size else _describe(w),
        "frac_unreadable_in_sample": _f(bad / max(sample.size, 1)),
    }


_DATASET_ROWS = (
    ("imagens", lambda r: r["n_images"], "{:d}"),
    ("imagens analisadas", lambda r: r["n_sampled"], "{:d}"),
    ("legendas/img (média)", lambda r: r["captions_per_image"]["mean"], "{:.2f}"),
    ("legendas/img (mediana)", lambda r: r["captions_per_image"]["p50"], "{:.1f}"),
    ("sem legenda (%)", lambda r: 100 * r["frac_without_caption"], "{:.2f}"),
    ("palavras/legenda (média)", lambda r: r["caption_words"]["mean"], "{:.1f}"),
    ("palavras/legenda (mediana)", lambda r: r["caption_words"]["p50"], "{:.0f}"),
    ("palavras/legenda (p95)", lambda r: r["caption_words"]["p95"], "{:.0f}"),
    ("largura px (mediana)", lambda r: r["width_px"]["p50"], "{:.0f}"),
    ("altura px (mediana)", lambda r: r["height_px"]["p50"], "{:.0f}"),
    ("megapixels (mediana)", lambda r: r["megapixels"]["p50"], "{:.2f}"),
    ("proporção L/A (mediana)", lambda r: r["aspect_ratio_w_over_h"]["p50"], "{:.2f}"),
    ("ilegíveis (%)", lambda r: 100 * r["frac_unreadable_in_sample"], "{:.2f}"),
)


def compare_datasets(stats: Dict[str, Dict], csv_path: Optional[str] = None) -> str:
    """Tabela de texto (e, opcionalmente, CSV) com as estatísticas de vários datasets, uma coluna por rótulo."""
    if not stats:
        return ""
    labels = list(stats)
    w = max(max(len(l) for l in labels), 12) + 2
    lines = ["".ljust(28) + "".join(l.rjust(w) for l in labels)]
    table = []
    for name, fn, fmt in _DATASET_ROWS:
        vals = []
        for l in labels:
            v = fn(stats[l])
            vals.append("-" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(int(v) if "d" in fmt else v))
        table.append([name] + vals)
        lines.append(name.ljust(28) + "".join(x.rjust(w) for x in vals))
    if csv_path:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["metrica"] + labels)
            wr.writerows(table)
    return "\n".join(lines)


# ---------------------------------------------------------------------- comparação e gráficos
def compare_reports(reports: Sequence[DistributionReport]) -> str:
    """Tabela de texto com os principais indicadores de vários pares (dataset, SGG)."""
    rows = [(f"{r.dataset}/{r.sgg}", r.kpis()) for r in reports]
    if not rows:
        return ""
    keys = list(rows[0][1])
    w = max(len(n) for n, _ in rows) + 2
    out = ["".ljust(22) + "".join(n.rjust(w) for n, _ in rows)]
    for k in keys:
        out.append(k.ljust(22) + "".join((f"{v[k]:{w}.3f}" if isinstance(v[k], float) else f"{v[k]:{w}d}") for _, v in rows))
    return "\n".join(out)


def plot_report(report: DistributionReport, out_dir: str) -> List[str]:
    """Gera PNGs: histograma de confiança com limiares, maior confiança por imagem, varredura de
    elegibilidade, cauda de predicados e frequência das assinaturas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    d, tp, (lo, hi) = report.data, report.cfg["tau_plus"], report.cfg["gminus_range"]
    tag = f"{report.dataset}_{report.sgg}"
    paths = []

    def finish(fig, name):
        p = os.path.join(out_dir, f"{tag}_{name}.png")
        fig.tight_layout(); fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    c = d["confidence"]
    centers = 0.5 * (np.asarray(c["bins"][1:]) + np.asarray(c["bins"][:-1]))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, key, title in ((ax[0], "hist_edges", "confiança das arestas"), (ax[1], "hist_image_max", "maior confiança por imagem")):
        a.bar(centers, c[key], width=centers[1] - centers[0], color="#4C78A8")
        a.axvline(tp, color="#E45756", ls="--", label=f"tau+ = {tp:g}")
        a.axvline(lo, color="#F58518", ls="--", label=f"limite inferior g- = {lo:g}")
        if hi != tp:
            a.axvline(hi, color="#F58518", ls=":", label=f"limite superior g- = {hi:g}")
        a.set_yscale("log"); a.set_xlabel("confiança"); a.set_ylabel("contagem (log)"); a.set_title(title)
    ax[0].legend(fontsize=8)
    fig.suptitle(f"{report.dataset} / {report.sgg}")
    finish(fig, "conf_triplet")

    sw = d["eligibility_sweep"]
    fig, a = plt.subplots(figsize=(5.2, 3.6))
    t = [s["tau_plus"] for s in sw]
    for key, lab in (("eligible", "elegíveis"), ("with_gplus", "com g+"), ("with_gminus", "com g-")):
        a.plot(t, [100 * s[key] / max(s["n_images"], 1) for s in sw], marker="o", label=lab)
    a.axvline(tp, color="gray", ls=":"); a.set_xlabel("tau+"); a.set_ylabel("% das imagens")
    a.legend(fontsize=8); a.set_title("elegibilidade")
    finish(fig, "eligibility_triplet")

    cnt = np.sort(report.arrays["pred_counts"])[::-1]
    cnt = cnt[cnt > 0]
    fig, a = plt.subplots(1, 2, figsize=(9, 3.6))
    a.flat[0].loglog(np.arange(1, cnt.size + 1), cnt, marker=".")
    a.flat[0].set_xlabel("posto do predicado"); a.flat[0].set_ylabel("arestas"); a.flat[0].set_title("predicados (cauda longa)")
    f = np.sort(report.arrays["sig_img_freq"])[::-1]
    f = f[f > 0]
    a.flat[1].loglog(np.arange(1, f.size + 1), f)
    a.flat[1].set_xlabel("posto da assinatura (tripla)"); a.flat[1].set_ylabel("imagens"); a.flat[1].set_title("assinaturas")
    finish(fig, "tails")
    return paths


def plot_comparison(reports: Sequence[DistributionReport], out_path: str) -> str:
    """Curvas acumuladas (CDF) da confiança das arestas de vários pares (dataset, SGG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))      # esquerda: escala linear, direita: escala log (caudas)
    tp = lo = None
    for r in reports:
        x = np.sort(r.arrays["conf"])
        if x.size:
            step = max(x.size // 2000, 1)
            for a in axes:
                a.plot(x[::step], np.arange(x.size)[::step] / x.size, label=f"{r.dataset}/{r.sgg}")
        tp, lo = r.cfg["tau_plus"], r.cfg["gminus_range"][0]
    for a in axes:
        if tp is not None:
            a.axvline(tp, color="gray", ls="--"); a.axvline(lo, color="gray", ls=":")
        a.set_xlabel("confiança da aresta"); a.set_ylabel("fração acumulada")
    axes[1].set_xscale("log"); axes[1].set_xlim(1e-6, 1.0); axes[1].set_title("escala logarítmica")
    axes[0].legend(fontsize=8)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    return out_path


BOX_PERCENTILES = (1, 25, 50, 75, 99)


def confidence_box_stats(reports: Sequence[DistributionReport], top_per_image: Optional[int] = 50) -> List[dict]:
    """Percentis 1, 25, 50, 75 e 99 e média da confiança das arestas de cada par (dataset, SGG).

    Duas populações por par: todas as arestas e as ``top_per_image`` de maior confiança de cada imagem, que é a
    população usada no ajuste do alinhamento por quantis. Com o alinhamento, os percentis da segunda população coincidem
    com os do gerador de referência do mesmo dataset (a menos da interpolação entre os nós da grade).
    """
    rows = []
    for r in reports:
        conf = r.arrays["conf"]
        pops = [("todas", conf)]
        if top_per_image:
            pops.append((f"top{int(top_per_image)}", conf[r.arrays["edge_rank"] < int(top_per_image)]))
        for name, x in pops:
            q = np.percentile(x, BOX_PERCENTILES) if x.size else np.full(len(BOX_PERCENTILES), np.nan)
            rows.append({"dataset": r.dataset, "sgg": r.sgg, "aligned_to": r.cfg.get("aligned_to"), "population": name,
                         "n": int(x.size), "mean": _f(x.mean()) if x.size else float("nan"),
                         **{f"p{p}": _f(v) for p, v in zip(BOX_PERCENTILES, q)}})
    return rows


def plot_confidence_boxplot(reports: Sequence[DistributionReport], out_path: str, top_per_image: Optional[int] = 50,
                            csv_path: Optional[str] = None) -> str:
    """Box plot da confiança das arestas por par (dataset, SGG), em escala logarítmica.

    Caixa do percentil 25 ao 75, traço na mediana, losango na média e bigodes nos percentis 1 e 99 (sem pontos
    isolados, que seriam milhões). Um painel por população (ver ``confidence_box_stats``). Valores abaixo de 1e-6 são
    desenhados em 1e-6, só na figura. Com ``csv_path``, grava os números da figura.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = confidence_box_stats(reports, top_per_image)
    pops = list(dict.fromkeys(r["population"] for r in rows))
    fig, axes = plt.subplots(1, len(pops), figsize=(1.1 * len(reports) * len(pops) + 3, 4.5), squeeze=False)
    floor = 1e-6
    for ax, pop in zip(axes[0], pops):
        sel = [r for r in rows if r["population"] == pop]
        stats = [{"label": f"{r['dataset']}/{r['sgg']}", "whislo": max(r["p1"], floor), "q1": max(r["p25"], floor),
                  "med": max(r["p50"], floor), "q3": max(r["p75"], floor), "whishi": max(r["p99"], floor),
                  "mean": max(r["mean"], floor), "fliers": []} for r in sel]
        ax.bxp(stats, showmeans=True, showfliers=False)
        ax.set_yscale("log"); ax.set_ylim(floor, 1.0)
        tp, lo = reports[0].cfg["tau_plus"], reports[0].cfg["gminus_range"][0]
        ax.axhline(tp, color="gray", ls="--", lw=1); ax.axhline(lo, color="gray", ls=":", lw=1)
        ax.set_title("todas as arestas" if pop == "todas" else f"{pop[3:]} melhores arestas por imagem")
        ax.set_ylabel("confiança da aresta"); ax.tick_params(axis="x", labelrotation=30)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.tight_layout(); fig.savefig(out_path, dpi=140); plt.close(fig)
    if csv_path:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    return out_path


# ---------------------------------------------------------------------- diferença para os rótulos
LABEL_KS = (20, 50, 100)
LABEL_REGIONS = (("g_plus", "g+"), ("g_minus_band", "faixa de g-"), ("other", "fora dos subgrafos"))
_ARTICLES = {"a", "an", "the"}


def _vocab_lookup(names: Sequence[str]):
    """Leva um nome livre do rótulo (VG ou GQA) ao índice do vocabulário do gerador, ou -1.

    Normalização mínima: minúsculas, espaços simples, sem artigos nas pontas (``wearing a`` vira ``wearing``) e, se o
    nome não existir, a forma sem o ``s`` final (``pants`` vira ``pant``). Sinônimos não são resolvidos.
    """
    idx = {n: i for i, n in enumerate(names)}
    cache: Dict[str, int] = {}

    def look(name: str) -> int:
        r = cache.get(name)
        if r is None:
            words = str(name).lower().split()
            while words and words[0] in _ARTICLES:
                words = words[1:]
            while words and words[-1] in _ARTICLES:
                words = words[:-1]
            n = " ".join(words)
            r = idx.get(n, idx.get(n[:-1], -1) if n.endswith("s") else -1)
            cache[name] = r
        return r
    return look


def _js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Divergência de Jensen-Shannon em bits (0 = distribuições iguais, 1 = disjuntas)."""
    p, q = p / max(p.sum(), 1e-12), q / max(q.sum(), 1e-12)
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(a[a > 0] * np.log2(a[a > 0] / b[a > 0])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def compare_with_labels(store: SceneGraphStore, dataset, cfg: Optional[SubgraphConfig] = None,
                        max_images: Optional[int] = None, seed: int = 0) -> Dict:
    """Mede o quanto os grafos gerados diferem dos rótulos (``dataset.reference_triples``), por classe e sem caixas.

    Só as tripletas de referência expressíveis no vocabulário do gerador entram na comparação, e só as imagens com
    pelo menos uma delas. Para cada imagem as arestas geradas são ordenadas pela confiança.

    * ``frac_gt_expressible``: fração das tripletas de referência que o vocabulário do gerador consegue expressar.
    * ``recall@K``: fração das tripletas distintas de referência presentes nas K arestas de maior confiança (média por
      imagem). ``recall_control@K`` usa as arestas de outra imagem, o que dá o acerto esperado ao acaso.
    * ``precision``: fração das arestas geradas cuja tripla está na referência, por região de confiança (g+, faixa de
      g- e o restante), com o controle de outra imagem.
    * ``predicate_js``: divergência de Jensen-Shannon entre os predicados das 20 melhores arestas e os da referência.

    O acerto por classe não exige a mesma instância nem a mesma caixa, então é uma aproximação otimista.
    """
    cfg = cfg or SubgraphConfig()
    obj_of, pred_of = _vocab_lookup(store.object_names), _vocab_lookup(store.predicate_names)
    n_pred = len(store.predicate_names)
    conf_all, a = store.confidences(), store.a
    rows = np.arange(len(store))
    if max_images is not None and max_images < rows.size:
        rows = np.sort(np.random.default_rng(seed).choice(rows.size, size=max_images, replace=False))
    gts, preds = [], []
    n_ref = n_expr = n_with_ref = 0
    gt_pred_counts = np.zeros(n_pred)
    for r in rows:
        ref = dataset.reference_triples(int(store.dataset_index[r])) if store.valid[r] else None
        if not ref:
            continue
        mapped = [(obj_of(s), pred_of(p), obj_of(o)) for s, p, o in ref]
        mapped = [t for t in mapped if min(t) >= 0]
        n_ref += len(ref); n_expr += len(mapped); n_with_ref += 1
        r0, r1 = int(store.rel_ptr[r]), int(store.rel_ptr[r + 1])
        if not mapped or r1 == r0:
            continue
        gt = set(mapped)
        for t in gt:
            gt_pred_counts[t[1]] += 1
        labels = a["obj_labels"][int(store.obj_ptr[r]):int(store.obj_ptr[r + 1])].astype(np.int64)
        c = conf_all[r0:r1]
        order = np.argsort(-c, kind="stable")
        s = labels[a["rel_subj"][r0:r1][order].astype(np.int64)]
        o = labels[a["rel_obj"][r0:r1][order].astype(np.int64)]
        p = a["rel_pred"][r0:r1][order].astype(np.int64)
        gts.append(gt)
        preds.append((list(zip(s.tolist(), p.tolist(), o.tolist())), c[order]))
    n = len(gts)
    out: Dict = {"dataset": store.meta.get("dataset"), "sgg": store.meta.get("sgg"), "n_images_sampled": int(rows.size),
                 "n_images_compared": n, "ref_triples_per_image": _f(n_ref / max(n_with_ref, 1)),
                 "frac_gt_expressible": _f(n_expr / n_ref) if n_ref else float("nan"),
                 "cfg": {"tau_plus": cfg.tau_plus, "gminus_range": list(cfg.gminus_range)}}
    if n == 0:
        return out
    nan = float("nan")
    for k in LABEL_KS:                                     # o controle exige ao menos duas imagens
        out[f"recall@{k}"] = _f(np.mean([len(g & set(t[:k])) / len(g) for g, (t, _) in zip(gts, preds)]))
        out[f"recall_control@{k}"] = _f(np.mean([len(gts[i] & set(preds[(i + 1) % n][0][:k])) / len(gts[i])
                                                 for i in range(n)])) if n > 1 else nan
    conf = np.concatenate([c for _, c in preds])
    hit = np.concatenate([[t in g for t in tr] for g, (tr, _) in zip(gts, preds)]).astype(bool)
    hit_ctrl = np.concatenate([[t in gts[i] for t in preds[(i + 1) % n][0]] for i in range(n)]).astype(bool)
    conf_ctrl = np.concatenate([preds[(i + 1) % n][1] for i in range(n)])
    lo, hi = cfg.gminus_range

    def regions(c):
        plus, band = c >= cfg.tau_plus, (c >= lo) & (c < hi)
        return {"g_plus": plus, "g_minus_band": band, "other": ~plus & ~band}
    reg, reg_ctrl = regions(conf), regions(conf_ctrl)
    out["precision"] = {name: {"n_edges": int(reg[name].sum()),
                               "precision": _f(hit[reg[name]].mean()) if reg[name].any() else float("nan"),
                               "precision_control": _f(hit_ctrl[reg_ctrl[name]].mean()) if n > 1 and reg_ctrl[name].any() else nan}
                        for name, _ in LABEL_REGIONS}
    pred_counts = np.bincount(np.concatenate([np.asarray([x[1] for x in t[:20]], dtype=np.int64) for t, _ in preds]),
                              minlength=n_pred).astype(np.float64)
    out["predicate_js"] = _js_divergence(pred_counts, gt_pred_counts)
    names = store.predicate_names
    for key, cnt in (("top_predicates_generated", pred_counts), ("top_predicates_reference", gt_pred_counts)):
        top = np.argsort(-cnt)[:10]
        out[key] = [[names[i], _f(cnt[i] / max(cnt.sum(), 1))] for i in top if cnt[i] > 0]
    return out


def _label_rows():
    rows = [("imagens comparadas", lambda r: r["n_images_compared"], "{:d}"),
            ("triplas ref./imagem", lambda r: r["ref_triples_per_image"], "{:.1f}"),
            ("ref. expressíveis (%)", lambda r: 100 * r["frac_gt_expressible"], "{:.1f}")]
    for key, lab in (("recall", ""), ("recall_control", " controle")):
        rows += [(f"R@{k}{lab} (%)", lambda r, m=f"{key}@{k}": 100 * r.get(m, np.nan), "{:.1f}") for k in LABEL_KS]
    for key, lab in (("precision", ""), ("precision_control", " ctrl")):
        rows += [(f"precisão {name}{lab} (%)", lambda r, n=n, m=key: 100 * r.get("precision", {}).get(n, {}).get(m, np.nan),
                  "{:.1f}") for n, name in LABEL_REGIONS]
    return rows + [("JS dos predicados", lambda r: r.get("predicate_js", np.nan), "{:.3f}")]


def compare_label_reports(reports: Sequence[Dict], csv_path: Optional[str] = None) -> str:
    """Tabela de texto (e, opcionalmente, CSV) de ``compare_with_labels``, uma coluna por par (dataset, SGG)."""
    stats = {f"{r['dataset']}/{r['sgg']}": r for r in reports}
    if not stats:
        return ""
    labels = list(stats)
    w = max(max(len(l) for l in labels), 12) + 2
    lines = ["".ljust(30) + "".join(l.rjust(w) for l in labels)]
    table = []
    for name, fn, fmt in _label_rows():
        vals = []
        for l in labels:
            v = fn(stats[l])
            vals.append("-" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(int(v) if "d" in fmt else v))
        table.append([name] + vals)
        lines.append(name.ljust(30) + "".join(x.rjust(w) for x in vals))
    if csv_path:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["metrica"] + labels)
            wr.writerows(table)
    return "\n".join(lines)


def plot_label_comparison(reports: Sequence[Dict], out_path: str) -> str:
    """Um painel por dataset em duas linhas: recall de triplas por K e precisão das arestas por região de confiança.

    Cada gerador é uma barra, e o traço preto sobre a barra é o controle com as arestas de outra imagem.
    """
    from .plots import VARIANT_STYLE, _INK, _MUTED, _plt
    plt = _plt()
    colors = [VARIANT_STYLE[v]["color"] for v in ("sg_soft_triple", "sg_hard_triple", "sg_soft_nbr", "sg_soft_mean")]
    reports = [r for r in reports if r.get("n_images_compared")]
    datasets = list(dict.fromkeys(r["dataset"] for r in reports))
    sggs = sorted({r["sgg"] for r in reports}, key=lambda s: (s != "reltr", s))
    fig, axes = plt.subplots(2, max(len(datasets), 1), figsize=(4.6 * max(len(datasets), 1), 6.8), squeeze=False)
    width = 0.8 / max(len(sggs), 1)
    for col, ds in enumerate(datasets):
        for row, (cats, ylab) in enumerate((([(f"R@{k}", f"recall@{k}", f"recall_control@{k}") for k in LABEL_KS],
                                             "tripletas de referência recuperadas (%)"),
                                            ([(lab, n, n) for n, lab in LABEL_REGIONS], "arestas geradas corretas (%)"))):
            ax = axes[row][col]
            for j, sgg in enumerate(sggs):
                r = next((x for x in reports if (x["dataset"], x["sgg"]) == (ds, sgg)), None)
                if r is None:
                    continue
                for i, (cat, key, ckey) in enumerate(cats):
                    if row == 0:
                        v, cv = r[key], r[ckey]
                    else:
                        v, cv = r["precision"][key]["precision"], r["precision"][key]["precision_control"]
                    xp = i - 0.4 + width * (j + 0.5)
                    ax.bar(xp, 100 * v, width, color=colors[j % len(colors)], edgecolor="#fcfcfb", linewidth=2, zorder=3,
                           label={"reltr": "RelTR", "egtr": "EGTR", "pix2grp": "Pix2Grp", "graphrcnn": "Graph R-CNN"}.get(sgg, sgg)
                           if i == 0 else None)
                    ax.hlines(100 * cv, xp - width / 2, xp + width / 2, color=_INK, lw=2, zorder=4,
                              label="controle (arestas de outra imagem)" if i == 0 and j == 0 else None)
            ax.set_xticks(range(len(cats))); ax.set_xticklabels([c[0] for c in cats], fontsize=8)
            ax.set_ylim(0, 100); ax.set_ylabel(ylab, fontsize=9); ax.grid(axis="x", visible=False)
            if row == 0:
                ax.set_title(ds, fontsize=10, loc="left")
    hl: Dict[str, object] = {}
    for ax in axes.flat:
        for h_, l_ in zip(*ax.get_legend_handles_labels()):
            hl.setdefault(l_, h_)
    fig.legend(list(hl.values()), list(hl), loc="lower center", ncol=min(len(hl), 5), fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Grafos gerados contra os rótulos (acerto por classe, sem caixas)", fontsize=11, x=0.01, ha="left", color=_MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight"); plt.close(fig)
    return out_path
