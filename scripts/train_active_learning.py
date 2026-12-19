"""Aprendizado ativo com seleção por grafos de cena e avaliação do modelo em cada ciclo.

Classificação (ResNet-50): ``nabirds`` e ``catsdogs``. Contrastivo (CLIP ViT-B/16): ``vg`` e ``gqa``. Os
hiperparâmetros de cada modelo estão em ``sgal/training.py``.

Exemplos (ambiente ``sg``, grafos em ``F:/GRAFOS/<dataset>_<sgg>``)::

    python scripts/train_active_learning.py --dataset nabirds --root G:/BASES/NABirds --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
    python scripts/train_active_learning.py --dataset catsdogs --root G:/BASES/dogs-vs-cats --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
    python scripts/train_active_learning.py --dataset vg --root G:/BASES/vg --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
    python scripts/train_active_learning.py --dataset gqa --root G:/BASES/GQA --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
    python scripts/train_active_learning.py --dataset vg --root G:/BASES/vg --graphs-root F:/GRAFOS --sgg egtr --out runs_treino --no-sgg-check

Fluxo:

1. Os grafos são lidos de ``--graphs-root/<dataset>_<sgg>``. Com outro gerador que não o RelTR, as confianças são
   levadas à escala do RelTR com os grafos de ``--graphs-root/<dataset>_reltr``, como em ``run_experiment.py``.
2. Em todos os datasets, ``--test-size`` imagens são sorteadas de todo o dataset com semente fixa (0) e saem do
   pool. O teste é o mesmo em todos os ciclos, estratégias e sementes. Imagens ilegíveis e, no contrastivo, imagens
   sem texto ficam fora do pool e do teste.
3. Os ciclos rodam como em ``run_experiment.py``. Na classificação, a base inicial é balanceada entre as classes.
4. Para cada estratégia, semente e ciclo (0 é a base inicial), o modelo é treinado do zero, a partir dos pesos
   pré-treinados, com as imagens rotuladas até aquele ciclo e avaliado no teste. A base inicial é a mesma entre as
   estratégias, então o treino do ciclo 0 é feito uma vez por semente e reaproveitado.

Texto do CLIP: no VG, as descrições de região. No GQA, os pares ``"<pergunta> <resposta>"`` dos arquivos
balanceados com resposta (train, val e testdev). Nos dois, entram as 5 primeiras se couberem em 77 tokens, senão as 4
primeiras (cortadas pelo tokenizador se ainda passarem do limite).

Saída em ``--out/<dataset>_<sgg>_tau..._c<ciclos>_b<orçamento>_i<base inicial>``: as saídas de ``run_experiment.py``
(``metrics.csv``, ledgers, ``config.json`` e ``figuras/``), ``split.json`` (teste), ``train_<variante>_seed<s>_c<ciclo>.json``
(um por treino) e ``results.csv`` (métricas clássicas e de cobertura, uma linha por estratégia, semente e ciclo). Um treino já gravado com os
mesmos hiperparâmetros e as mesmas imagens de treino e teste é reaproveitado, então uma execução interrompida pode ser
retomada. Os gráficos comparativos entre
datasets e modelos ficam em ``plot_training.py``.
"""
import argparse
import csv
import hashlib
import json
import os

import numpy as np

import _common as C
from sgal.cycle import CycleConfig
from sgal.experiments import run_dir_name, run_experiments
from sgal.graphs import SceneGraphStore, align_to_reference
from sgal.plots import load_metrics_csv, plot_coverage

TASK = {"nabirds": "classification", "catsdogs": "classification", "vg": "contrastive", "gqa": "contrastive"}
MODEL = {"classification": "ResNet-50", "contrastive": "CLIP ViT-B/16"}
VARIANTS = ["sg_soft_triple", "sg_hard_triple", "sg_soft_mean", "sg_soft_nbr", "sg_soft_static", "random"]
GQA_QUESTIONS = ["questions1.2/train_balanced_questions.json", "questions1.2/val_balanced_questions.json",
                 "questions1.2/testdev_balanced_questions.json"]
COVERAGE_KEYS = ("cov_all", "cov_plus", "cov_minus", "F_coverage", "n_covered_sigs", "pred_entropy")
SPLIT_SEED = 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graphs-root", required=True, help="pasta com os grafos em <dataset>_<sgg>")
    p.add_argument("--sgg", default="reltr", choices=["reltr", "egtr", "pix2grp", "graphrcnn"],
                   help="gerador dos grafos usados na seleção (padrão: reltr)")
    p.add_argument("--out", required=True)
    p.add_argument("--cycles", type=int, default=10)
    p.add_argument("--budget", type=int, default=500, help="orçamento por ciclo (imagens)")
    p.add_argument("--init-size", type=int, default=1000, help="base inicial (balanceada na classificação)")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--variants", nargs="+", default=["sg_soft_triple", "random"], choices=VARIANTS,
                   help="estratégias treinadas: sg_soft_triple (padrão, penalização suave), as ablações "
                        "sg_hard_triple (penalização dura), sg_soft_mean (escore por média), sg_soft_nbr "
                        "(assinatura com vizinhança), sg_soft_static (contagens estáticas) e o controle random")
    p.add_argument("--test-size", type=int, default=5000, help="imagens de teste sorteadas com semente fixa")
    p.add_argument("--epochs", type=int, default=None, help="padrão: 30 (ResNet-50) ou 10 (CLIP)")
    p.add_argument("--batch-size", type=int, default=None, help="padrão: 64")
    p.add_argument("--lr", type=float, default=None, help="padrão: 0,01 (ResNet-50) ou 1e-5 (CLIP)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    C.add_subgraph_args(p)
    C.add_dataset_args(p)
    C.add_sgg_assets_args(p)
    a = p.parse_args()
    if a.dataset not in TASK:
        p.error(f"--dataset deve ser um de {list(TASK)}")
    if a.dataset == "gqa" and not a.gqa_questions:
        a.gqa_questions = GQA_QUESTIONS
    C.ensure_sgg_assets(a)
    task = TASK[a.dataset]

    ds = C.dataset_from_args(a)
    store = SceneGraphStore.load_dir(os.path.join(a.graphs_root, f"{a.dataset}_{a.sgg}"))
    try:
        ref = None if a.sgg == "reltr" else SceneGraphStore.load_dir(os.path.join(a.graphs_root, f"{a.dataset}_reltr"))
        align_to_reference(store, ref)
    except (ValueError, FileNotFoundError) as e:
        p.error(f"alinhamento ao RelTR: {e}")
    d_idx = store.dataset_index
    if d_idx.max() >= len(ds) or any(store.image_keys[r] != ds.image_key(int(d)) for r, d in enumerate(d_idx)):
        p.error("os grafos não correspondem ao dataset (chaves de imagem diferentes). Confira --root e --graphs-root")

    usable = store.valid.copy()
    if task == "contrastive":
        usable &= np.asarray([bool(ds.captions(int(d))) for d in d_idx])
    cand = np.flatnonzero(usable)
    if a.test_size >= cand.size:
        p.error(f"--test-size {a.test_size} não deixa imagens para o pool ({cand.size} utilizáveis)")
    test = np.zeros(len(store), dtype=bool)
    test[np.random.default_rng(SPLIT_SEED).choice(cand, size=a.test_size, replace=False)] = True
    pool = store.subset(np.flatnonzero(usable & ~test))
    test_idx = d_idx[test]
    strata = ds.labels[pool.dataset_index] if task == "classification" else None
    print(f"pool: {len(pool)} imagens  teste: {test_idx.size}  descartadas: {int((~usable).sum())}")

    cycle_cfg, sub_cfg = CycleConfig(a.cycles, a.budget, a.init_size), C.subgraph_cfg_from_args(a)
    out = os.path.join(a.out, run_dir_name(pool, cycle_cfg, sub_cfg))
    print(f"saída: {out}")
    res = run_experiments(pool, cycle_cfg, seeds=a.seeds, base_cfg=sub_cfg, dataset=ds, include=a.variants,
                          out_dir=out, strata=strata)
    plot_coverage(load_metrics_csv(os.path.join(out, "metrics.csv")), os.path.join(out, "figuras"),
                  f"{a.dataset}, {a.sgg}")
    with open(os.path.join(out, "split.json"), "w") as f:
        json.dump({"split_seed": SPLIT_SEED, "test_dataset_index": test_idx.tolist(), "n_pool": len(pool)}, f)

    from sgal import training
    test_sha1 = hashlib.sha1(np.sort(test_idx).tobytes()).hexdigest()
    hp = {k: v for k, v in (("epochs", a.epochs), ("batch_size", a.batch_size), ("lr", a.lr)) if v is not None}
    rows, by_cfg = [], {}                     # by_cfg: treinos desta execução, pela configuração (ciclo 0 repetido)
    for name, per_seed in res.items():
        for seed, ledger in per_seed.items():
            for k in range(ledger.n_cycles + 1):
                train_idx = pool.dataset_index[ledger.labeled_indices(upto_cycle=k)]
                cfg = {"hp": hp, "seed": seed, "n_train": int(train_idx.size), "n_test": int(test_idx.size),
                       "device": a.device, "train_sha1": hashlib.sha1(np.sort(train_idx).tobytes()).hexdigest(),
                       "test_sha1": test_sha1}
                key = json.dumps(cfg, sort_keys=True)
                path = os.path.join(out, f"train_{name}_seed{seed}_c{k}.json")
                m = None
                if os.path.exists(path):
                    with open(path) as f:
                        done = json.load(f)
                    if done.get("config") == cfg:
                        m = done["metrics"]
                if m is None and key in by_cfg:
                    m = by_cfg[key]
                if m is None:
                    print(f"{name} semente {seed} ciclo {k}: treino com {train_idx.size} imagens")
                    common = dict(seed=seed, device=a.device, num_workers=a.num_workers, **hp)
                    if task == "classification":
                        m = training.train_resnet50(ds, train_idx, test_idx, len(ds.class_names), **common)
                    else:
                        m = training.train_clip(ds, train_idx, test_idx, **common)
                    print("  " + "  ".join(f"{n}={v:.4f}" for n, v in m.items()))
                    if a.device.startswith("cuda"):
                        import torch
                        torch.cuda.empty_cache()
                else:
                    print(f"{name} semente {seed} ciclo {k}: treino já feito, reaproveitado")
                by_cfg[key] = m
                with open(path + ".tmp", "w") as f:
                    json.dump({"config": cfg, "metrics": m}, f, indent=2)
                os.replace(path + ".tmp", path)
                cov = ledger.records[k].metrics if k else ledger.initial_metrics
                rows.append({"dataset": a.dataset, "model": MODEL[task], "task": task, "sgg": a.sgg, "variant": name,
                             "seed": seed, "cycle": k, "n_labeled": cfg["n_train"], "n_test": cfg["n_test"], **m,
                             **{c: cov.get(c, float("nan")) for c in COVERAGE_KEYS}})

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    print(os.path.join(out, "results.csv"))


if __name__ == "__main__":
    main()
