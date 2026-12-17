import json
import os

import numpy as np
import pytest
import torch

from sgal import run_experiments
from sgal.cycle import CycleConfig, balanced_sample
from sgal.datasets import build_dataset
from sgal.training import classification_metrics, clip_caption, retrieval_metrics
from sgal.testing import make_synthetic_store
from test_datasets import jpg


def test_balanced_sample_spreads_equally_and_caps_small_classes():
    strata = np.repeat([0, 1, 2], [10, 10, 2])
    pick = balanced_sample(strata, 9, np.random.default_rng(0))
    counts = np.bincount(strata[pick], minlength=3)
    assert pick.size == 9 and np.unique(pick).size == 9
    assert counts[2] == 2 and sorted(counts[:2]) == [3, 4]           # a sobra da classe pequena vai às outras
    assert np.array_equal(pick, balanced_sample(strata, 9, np.random.default_rng(0)))
    counts = np.bincount(strata[balanced_sample(strata, 6, np.random.default_rng(1))], minlength=3)
    assert counts.tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        balanced_sample(strata, 23, np.random.default_rng(0))


def test_balanced_initial_set_is_shared_by_strategies():
    store = make_synthetic_store(300, seed=1)
    strata = np.arange(300) % 7
    res = run_experiments(store, CycleConfig(2, 20, 70), seeds=[5], include=["random", "sg_soft_triple"], strata=strata)
    inits = [res[v][5].initial for v in ("random", "sg_soft_triple")]
    assert np.array_equal(inits[0], inits[1])
    assert np.bincount(strata[inits[0]]).tolist() == [10] * 7


def test_store_subset_keeps_graphs_and_transform():
    store = make_synthetic_store(50, seed=2)
    store.conf_transform = lambda c: c * 0.5
    rows = np.asarray([7, 3, 41])
    sub = store.subset(rows)
    assert len(sub) == 3 and sub.dataset_index.tolist() == store.dataset_index[rows].tolist()
    assert sub.image_keys.tolist() == store.image_keys[rows].tolist() and sub.meta == store.meta
    for j, r in enumerate(rows):
        g, h = sub.graph(j), store.graph(int(r))
        assert np.array_equal(g.rel_subj, h.rel_subj) and np.array_equal(g.obj_labels, h.obj_labels)
    r0, r1 = store.rel_ptr[3], store.rel_ptr[4]
    assert np.allclose(sub.confidences()[sub.rel_ptr[1]:sub.rel_ptr[2]], store.confidences()[r0:r1])


def test_clip_caption_uses_five_then_four():
    words = lambda s: len(s.split())
    texts = ["a b", "c d", "e f", "g h", "i j", "k l"]
    assert clip_caption(texts, words) == "a b. c d. e f. g h. i j"
    long = ["x " * 20] * 5
    assert clip_caption(long, words).count(".") == 3                # 5 descrições passam de 77, ficam 4
    assert clip_caption(["só uma"], words) == "só uma"


def test_classification_metrics():
    y = np.asarray([0, 0, 1, 2])
    logits = np.eye(3)[[0, 1, 1, 2]]
    m = classification_metrics(y, logits)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx((0.5 + 1 + 1) / 3)
    assert m["macro_precision"] == pytest.approx((1 + 0.5 + 1) / 3)
    assert np.isnan(m["top5_accuracy"])                              # só 3 classes


def test_retrieval_metrics():
    e = torch.nn.functional.normalize(torch.randn(20, 8, generator=torch.Generator().manual_seed(0)), dim=-1)
    assert retrieval_metrics(e, e)["mean_recall"] == pytest.approx(1.0)
    m = retrieval_metrics(e, e.roll(1, 0))                           # textos trocados
    assert m["i2t_R@1"] < 0.5


def test_nabirds_and_catsdogs(tmp_path):
    nb = tmp_path / "nb"
    jpg(str(nb / "images" / "0001" / "a.jpg")); jpg(str(nb / "images" / "0002" / "b.jpg")); jpg(str(nb / "images" / "0002" / "c.jpg"))
    (nb / "images.txt").write_text("id-a 0001/a.jpg\nid-b 0002/b.jpg\nid-c 0002/c.jpg\n")
    (nb / "image_class_labels.txt").write_text("id-a 295\nid-b 17\nid-c 295\n")
    (nb / "classes.txt").write_text("0 Birds\n17 Common Loon\n295 Mallard (Male)\n")
    ds = build_dataset("nabirds", str(nb))
    assert ds.image_keys == ["id-a", "id-b", "id-c"] and ds.labels.tolist() == [1, 0, 1]
    assert ds.captions(0) == ["Mallard (Male)"]
    assert ds[1]["valid"]

    cd = tmp_path / "cd"
    for n in ("cat.1.jpg", "dog.0.jpg", "cat.0.jpg"):
        jpg(str(cd / "train" / "train" / n))
    ds = build_dataset("catsdogs", str(cd))
    assert ds.image_keys == ["cat.0", "cat.1", "dog.0"] and ds.labels.tolist() == [0, 0, 1]
    assert ds.captions(2) == ["dog"] and ds[0]["valid"]


def test_gqa_questions_as_text(tmp_path):
    root = tmp_path / "gqa"
    jpg(str(root / "images" / "images" / "10.jpg")); jpg(str(root / "images" / "images" / "n2.jpg"))
    q = {"1": {"imageId": "n2", "question": "Is it red?", "answer": "yes"},
         "2": {"imageId": "n2", "question": "What is it?", "answer": "car"},
         "3": {"imageId": "10", "question": "Hidden?"}}
    os.makedirs(root / "questions1.2")
    (root / "questions1.2" / "val_balanced_questions.json").write_text(json.dumps(q))
    for _ in range(2):                                               # a segunda leitura vem do cache
        ds = build_dataset("gqa", str(root), questions_files=["questions1.2/val_balanced_questions.json"])
        assert ds.captions(1) == ["Is it red? yes", "What is it? car"] and ds.captions(0) == []
    assert build_dataset("gqa", str(root)).captions(1) == []


def test_plot_training_comparison(tmp_path):
    pytest.importorskip("matplotlib")
    from sgal.plots import load_training_results, plot_training_comparison
    rows = []
    for ds, task, metric in (("nabirds", "classification", "accuracy"), ("vg", "contrastive", "mean_recall")):
        for v, base in (("sg_soft_triple", 0.6), ("random", 0.5)):
            for seed in (42, 43):
                for cycle in (0, 1):
                    rows.append({"dataset": ds, "model": "m", "task": task, "sgg": "reltr", "variant": v, "seed": seed,
                                 "cycle": cycle, "n_labeled": 10 + 5 * cycle,
                                 metric: base + 0.1 * cycle + 0.01 * (seed - 42), "cov_all": base})
    path = tmp_path / "results.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    path.write_text(",".join(keys) + "\n" + "\n".join(",".join(str(r.get(k, "")) for k in keys) for r in rows) + "\n")
    out = plot_training_comparison(load_training_results([str(path)]), str(tmp_path / "figs"))
    names = {os.path.basename(f) for f in out}
    assert {"curvas_desempenho.png", "comparativo_desempenho.png", "comparativo_cobertura.png",
            "ganho_sobre_aleatorio.png"} <= names
    with open(tmp_path / "figs" / "ganho_sobre_aleatorio.csv", encoding="utf-8") as f:
        gains = [line.split(",") for line in f.read().splitlines()[1:]]
    assert all(float(g[5]) == pytest.approx(10.0) for g in gains)    # o ganho usa só o último ciclo
