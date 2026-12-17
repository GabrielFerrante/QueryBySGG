"""NABirds (classificação de espécies de aves).

Estrutura esperada (download oficial do Cornell Lab)::

    <root>/images/<pasta>/<arquivo>.jpg
    <root>/images.txt                 # <image_id> <caminho relativo a images/>
    <root>/image_class_labels.txt     # <image_id> <class_id>
    <root>/classes.txt                # <class_id> <nome da classe>

Os ``class_id`` usados nas imagens (555 classes folha) são renumerados de 0 a C-1 em ordem crescente. A legenda de
uma imagem é o nome da classe. A divisão oficial de treino e teste (``train_test_split.txt``) não é usada, pois o teste
é sorteado de todo o dataset pelo script de treino.
"""
from __future__ import annotations

import os
from typing import Callable, Dict, List, Optional

import numpy as np

from .base import ImageCaptionDataset


def _read_pairs(path: str) -> Dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return dict(line.rstrip("\n").split(" ", 1) for line in f if line.strip())


class NABirds(ImageCaptionDataset):
    name = "nabirds"

    def __init__(self, root: str, max_images: Optional[int] = None, transform: Optional[Callable] = None):
        super().__init__(transform)
        paths = _read_pairs(os.path.join(root, "images.txt"))
        cls_of = _read_pairs(os.path.join(root, "image_class_labels.txt"))
        names = _read_pairs(os.path.join(root, "classes.txt"))
        ids = sorted(paths)[: max_images]
        raw = np.asarray([int(cls_of[i]) for i in ids])
        used, self.labels = np.unique(raw, return_inverse=True)
        self.class_names: List[str] = [names[str(c)] for c in used]
        self._ids = ids
        self._paths = [os.path.join(root, "images", paths[i]) for i in ids]

    def __len__(self) -> int:
        return len(self._ids)

    def image_key(self, i: int) -> str:
        return self._ids[i]

    def captions(self, i: int) -> List[str]:
        return [self.class_names[self.labels[i]]]

    def image_path(self, i: int) -> str:
        return self._paths[i]
