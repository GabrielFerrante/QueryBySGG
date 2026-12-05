"""Dados e modelos sintéticos usados pelos testes (não fazem parte do fluxo com dados reais).

* ``SyntheticImageCaptionDataset`` : imagens aleatórias pequenas com legendas.
* ``FakeSGG`` : gerador de grafos de cena sintético que respeita a interface de
  ``SceneGraphGenerator``. Os predicados seguem uma lei de potência (cauda longa) e as
  confianças vêm de misturas de distribuições Beta, o que reproduz a forma típica dos
  dados reais (muitas arestas de baixa confiança e poucas de alta).
* ``make_synthetic_store`` : cria um ``SceneGraphStore`` diretamente, sem imagens.

Nada neste módulo representa resultados dos modelos reais. Serve apenas para verificar
o funcionamento do código.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
from PIL import Image

from .datasets.base import ImageCaptionDataset
from .graphs import SceneGraph, SceneGraphStore
from .sgg.base import SceneGraphGenerator
from .vocab import VG150_OBJECTS, VG150_PREDICATES


def random_scene_graph(rng: np.random.Generator, n_obj_range=(2, 12), n_rel_range=(1, 25),
                       n_obj_classes: int = 150, n_pred_classes: int = 50, zipf_a: float = 1.3,
                       conf_high_share: float = 0.12) -> SceneGraph:
    n_obj = int(rng.integers(*n_obj_range))
    n_rel = int(rng.integers(*n_rel_range))
    obj_w = 1.0 / np.arange(1, n_obj_classes + 1) ** 0.8
    pred_w = 1.0 / np.arange(1, n_pred_classes + 1) ** zipf_a
    labels = rng.choice(n_obj_classes, size=n_obj, p=obj_w / obj_w.sum())
    s = rng.integers(0, n_obj, size=n_rel)
    o = (s + rng.integers(1, max(n_obj, 2), size=n_rel)) % n_obj
    pred = rng.choice(n_pred_classes, size=n_rel, p=pred_w / pred_w.sum())
    high = rng.random(n_rel) < conf_high_share
    p_sc = np.where(high, rng.beta(12, 1.2, n_rel), rng.beta(2.0, 3.0, n_rel))
    s_sc = np.clip(rng.beta(8, 1.5, n_rel), 0, 1)
    o_sc = np.clip(rng.beta(8, 1.5, n_rel), 0, 1)
    order = np.argsort(-(s_sc * p_sc * o_sc), kind="stable")
    g = SceneGraph(
        obj_labels=labels.astype(np.int16), obj_scores=rng.beta(8, 1.5, n_obj).astype(np.float32),
        rel_subj=s[order].astype(np.int16), rel_obj=o[order].astype(np.int16), rel_pred=pred[order].astype(np.int16),
        rel_s_score=s_sc[order].astype(np.float32), rel_p_score=p_sc[order].astype(np.float32),
        rel_o_score=o_sc[order].astype(np.float32))
    g.validate()
    return g


def make_synthetic_store(n_images: int = 2000, seed: int = 0, name: str = "synthetic", **kw) -> SceneGraphStore:
    rng = np.random.default_rng(seed)
    graphs = [random_scene_graph(rng, **kw) for _ in range(n_images)]
    meta = {"sgg": "fake", "dataset": name, "object_names": VG150_OBJECTS, "predicate_names": VG150_PREDICATES}
    return SceneGraphStore.from_graphs(graphs, [str(i) for i in range(n_images)], np.arange(n_images), meta)


class SyntheticImageCaptionDataset(ImageCaptionDataset):
    name = "synthetic"

    def __init__(self, n: int = 64, size: int = 32, seed: int = 0, transform=None):
        super().__init__(transform)
        self.n, self.size, self.seed = n, size, seed

    def __len__(self):
        return self.n

    def image_key(self, i):
        return f"syn{i:06d}"

    def captions(self, i):
        return [f"synthetic caption {i} a", f"synthetic caption {i} b"]

    def load_image(self, i):
        rng = np.random.default_rng([self.seed, i])
        arr = rng.integers(0, 255, size=(self.size, self.size, 3), dtype=np.uint8)
        return Image.fromarray(arr)


class FakeSGG(SceneGraphGenerator):
    """Gerador sintético. A saída é determinística por (semente, conteúdo do pixel [0,0,0])."""

    name = "fake"
    object_names = VG150_OBJECTS
    predicate_names = VG150_PREDICATES

    def __init__(self, seed: int = 0, **kw):
        self.seed, self.kw = seed, kw

    def preprocess(self, image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)

    def predict(self, batch) -> List[SceneGraph]:
        out = []
        for arr in batch:
            h = int(arr.astype(np.int64).sum()) % (2 ** 31)
            out.append(random_scene_graph(np.random.default_rng([self.seed, h]), **self.kw))
        return out
