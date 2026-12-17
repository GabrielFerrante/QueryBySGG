"""Dogs vs. Cats do Kaggle (classificação binária).

Estrutura esperada::

    <root>/train/train/cat.0.jpg, dog.0.jpg, ...     # ou <root>/train/*.jpg

Só a pasta ``train`` tem rótulo (o prefixo do arquivo), e a pasta ``test1`` não é usada. A divisão de teste é
sorteada a partir de ``train`` pelo script de treino. Classes: 0 = cat, 1 = dog.
"""
from __future__ import annotations

import os
from typing import Callable, List, Optional

import numpy as np

from .base import ImageCaptionDataset


class CatsVsDogs(ImageCaptionDataset):
    name = "catsdogs"
    class_names = ["cat", "dog"]

    def __init__(self, root: str, max_images: Optional[int] = None, transform: Optional[Callable] = None):
        super().__init__(transform)
        nested = os.path.join(root, "train", "train")
        self.image_dir = nested if os.path.isdir(nested) else os.path.join(root, "train")
        with os.scandir(self.image_dir) as it:                  # FileNotFoundError se a pasta não existir
            files = sorted(e.name for e in it if e.name.lower().endswith(".jpg") and e.name[:4] in ("cat.", "dog."))
        if not files:
            raise FileNotFoundError(f"nenhuma imagem cat.*.jpg ou dog.*.jpg em {self.image_dir}")
        self._files = files[: max_images]
        self.labels = np.asarray([f.startswith("dog.") for f in self._files], dtype=np.int64)

    def __len__(self) -> int:
        return len(self._files)

    def image_key(self, i: int) -> str:
        return os.path.splitext(self._files[i])[0]

    def captions(self, i: int) -> List[str]:
        return [self.class_names[self.labels[i]]]

    def image_path(self, i: int) -> str:
        return os.path.join(self.image_dir, self._files[i])
