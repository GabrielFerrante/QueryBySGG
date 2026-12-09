"""Entende as distribuições dos datasets e das confianças dos grafos de cena gerados.

Exemplo::

    python scripts/analyze_distributions.py --graphs F:/GRAFOS/coco_reltr F:/GRAFOS/coco_egtr F:/GRAFOS/vg_reltr F:/GRAFOS/vg_egtr F:/GRAFOS/gqa_reltr F:/GRAFOS/gqa_egtr --out analysis --tau-plus 0.8 --band-width 0.2 --no-sgg-check --dataset-stats coco=coco,G:/BASES/COCO,split=train2017 vg=vg,G:/BASES/vg gqa=gqa,G:/BASES/GQA

Por padrão (``--align-to reltr``), as confianças dos demais geradores são levadas à escala do RelTR do mesmo dataset por
mapeamento de quantis, e ``--tau-plus`` e ``--band-width`` passam a valer nessa escala para todos. A ordem das arestas
não muda, e os grafos do próprio RelTR não são alterados. Cada dataset em ``--graphs`` precisa ter o conjunto do RelTR.
Com ``--align-to ""``, cada gerador é analisado nos seus escores originais, e os limiares fixos não são comparáveis (o
escore do predicado do EGTR é muito menor que o do RelTR). Os relatórios registram ``aligned_to`` em ``cfg``, que fica
nulo nos conjuntos não transformados.

``--graphs`` recebe as pastas criadas por ``generate_graphs.py`` (as com ``shards/`` e ``meta.json``). Este script
só lê os grafos e os datasets e não usa RelTR nem EGTR, então ``--no-sgg-check`` evita clonar os repositórios e baixar
os pesos. O VG exige ``VG_100K/``, ``VG_100K_2/`` e ``region_descriptions.json`` em ``G:/BASES/vg``. Para LAION, acrescentar
``laion=laion,<raiz>,manifest=<arquivo>`` com o caminho real do manifesto.

Cada item de ``--dataset-stats`` tem a forma ``rótulo=tipo,raiz[,chave=valor,...]``. O rótulo nomeia os arquivos de
saída e permite repetir o mesmo tipo com opções diferentes. A forma curta ``tipo=raiz`` ainda é aceita.

Cada execução grava numa subpasta de ``--out`` com o nome dos limiares, por exemplo ``analysis/tau0.8_bw0.2``
(com a faixa livre de g-, ``analysis/tau0.8_bw0.2_gm0.3-0.5``). Execuções com limiares diferentes ficam em pastas
separadas, e repetir os mesmos limiares sobrescreve a subpasta correspondente.

Saídas na subpasta: um JSON e PNGs por par (dataset, SGG), ``comparison.txt``, ``confidence_cdf.png``,
``confidence_boxplot.png`` (números em ``confidence_boxplot.csv``) e, com
``--dataset-stats``, um JSON por dataset mais ``datasets_comparison.txt`` e ``datasets_comparison.csv``.
"""
import argparse
import json
import os

import _common as C
from sgal.analysis import (analysis_dir_name, analyze_dataset, analyze_graph_store, compare_datasets, compare_reports, plot_comparison,
                           plot_confidence_boxplot, plot_report)
from sgal.datasets import build_dataset_from_spec
from sgal.graphs import QuantileAligner, SceneGraphStore


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs", nargs="+", required=True, help="pastas criadas por generate_graphs.py")
    p.add_argument("--out", required=True)
    C.add_subgraph_args(p)
    p.add_argument("--dataset-stats", nargs="*", default=[], metavar="RÓTULO=TIPO,RAIZ[,CHAVE=VALOR]",
                   help="datasets a analisar, ex.: coco_train=coco,G:/BASES/COCO,split=train2017 (ver docstring)")
    p.add_argument("--coco-split", default="train2017")
    p.add_argument("--coco-ann-file", default=None)
    p.add_argument("--coco-image-dir", default=None)
    p.add_argument("--laion-manifest", default=None)
    p.add_argument("--max-images", type=int, default=None, help="limita a análise a uma amostra (padrão: dataset inteiro)")
    p.add_argument("--align-to", default='reltr', metavar="SGG",
                   help="alinha a escala das confianças de cada gerador à do gerador indicado (ex.: reltr), por dataset, "
                        "com mapeamento de quantis. Torna distribuições e limiares comparáveis entre SGG. "
                        "Padrão: reltr. Use \"\" para desligar")
    p.add_argument("--align-topk", type=int, default=50, metavar="K",
                   help="com --align-to, usa só as K arestas de maior confiança de cada imagem para ajustar o mapeamento "
                        "(padrão 50). Evita que o gerador com mais arestas por imagem fique com confianças infladas. "
                        "0 usa todas as arestas")
    C.add_sgg_assets_args(p)
    a = p.parse_args()
    C.ensure_sgg_assets(a)                                   # clona/baixa RelTR e EGTR se a pasta estiver ausente
    cfg = C.subgraph_cfg_from_args(a)
    a.out = os.path.join(a.out, analysis_dir_name(cfg))     # uma subpasta por combinação de limiares
    os.makedirs(a.out, exist_ok=True)
    print(f"saída: {a.out}")

    stores = [SceneGraphStore.load_dir(d) for d in a.graphs]
    if a.align_to:
        for ds in sorted({str(s.meta.get("dataset")) for s in stores}):
            group = [s for s in stores if str(s.meta.get("dataset")) == ds]
            refs = [s for s in group if s.meta.get("sgg") == a.align_to]
            if len(refs) != 1:
                p.error(f"--align-to {a.align_to}: esperado exatamente um conjunto de {a.align_to} para o dataset {ds!r} "
                        f"em --graphs, encontrados {len(refs)}")
            for s in group:
                if s is not refs[0]:
                    s.conf_transform = QuantileAligner.fit(s, refs[0], reference_name=a.align_to,
                                                           top_per_image=a.align_topk or None)

    reports = []
    for store in stores:
        rep = analyze_graph_store(store, cfg)
        rep.cfg["aligned_to"] = a.align_to if store.conf_transform is not None else None
        tag = f"{rep.dataset}_{rep.sgg}"
        rep.save_json(os.path.join(a.out, f"report_{tag}.json"))
        plot_report(rep, os.path.join(a.out, "plots"))
        print(rep.to_text(), "\n")
        reports.append(rep)
    table = compare_reports(reports)
    if a.align_to:
        base = f"{a.align_topk} melhores arestas por imagem" if a.align_topk else "todas as arestas"
        table = (f"Confianças alinhadas por quantis à distribuição de {a.align_to} (mesmo dataset, ajuste com {base}). "
                 f"Os limiares valem na escala de {a.align_to}.\n") + table
    open(os.path.join(a.out, "comparison.txt"), "w", encoding="utf-8").write(table + "\n")
    print(table)
    plot_comparison(reports, os.path.join(a.out, "confidence_cdf.png"))
    plot_confidence_boxplot(reports, os.path.join(a.out, "confidence_boxplot.png"), top_per_image=a.align_topk or 50,
                            csv_path=os.path.join(a.out, "confidence_boxplot.csv"))

    if a.dataset_stats:
        defaults = {"coco": {"split": a.coco_split, "ann_file": a.coco_ann_file, "image_dir": a.coco_image_dir},
                    "laion": {"manifest": a.laion_manifest}}
        all_stats = {}
        for spec in a.dataset_stats:
            label, ds = build_dataset_from_spec(spec, defaults)
            if label in all_stats:
                p.error(f"rótulo repetido em --dataset-stats: {label!r}")
            stats = analyze_dataset(ds, max_images=a.max_images)
            json.dump(stats, open(os.path.join(a.out, f"dataset_{label}.json"), "w"), indent=2)
            all_stats[label] = stats
        table = compare_datasets(all_stats, os.path.join(a.out, "datasets_comparison.csv"))
        open(os.path.join(a.out, "datasets_comparison.txt"), "w", encoding="utf-8").write(table + "\n")
        print("\n" + table)


if __name__ == "__main__":
    main()
