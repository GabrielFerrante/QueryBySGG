"""GQA (somente imagens).

Estrutura esperada (download oficial)::

    <root>/images/images/<image_id>.jpg      # ou <root>/images/<image_id>.jpg

O GQA não possui legendas de imagem inteira, então ``captions`` devolve lista vazia. Isso basta para a geração
dos grafos, que usa apenas as imagens. Os identificadores são textuais (por exemplo ``2405722`` ou ``n161313``).
"""
from __future__ import annotations

import os
from typing import Callable, List, Optional

from .base import ImageCaptionDataset


class GQAImages(ImageCaptionDataset):
    name = "gqa"

    def __init__(self, root: str, image_dir: Optional[str] = None, max_images: Optional[int] = None,
                 transform: Optional[Callable] = None):
        super().__init__(transform)
        if image_dir is None:
            nested = os.path.join(root, "images", "images")
            image_dir = nested if os.path.isdir(nested) else os.path.join(root, "images")
        self.image_dir = image_dir
        with os.scandir(image_dir) as it:                       # FileNotFoundError se a pasta não existir
            files = sorted(e.name for e in it if e.name.lower().endswith(".jpg"))
        if not files:
            raise FileNotFoundError(f"nenhuma imagem em {image_dir}")
        self._files = files[: int(max_images)] if max_images is not None else files

    def __len__(self) -> int:
        return len(self._files)

    def image_key(self, i: int) -> str:
        return os.path.splitext(self._files[i])[0]

    def captions(self, i: int) -> List[str]:
        return []

    def image_path(self, i: int) -> str:
        return os.path.join(self.image_dir, self._files[i])
