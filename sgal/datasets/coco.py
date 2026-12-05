"""COCO Captions (imagens e legendas).

Estrutura esperada (padrão oficial)::

    <root>/annotations/captions_train2017.json
    <root>/train2017/000000xxxxxx.jpg

Os caminhos podem ser alterados por ``ann_file`` e ``image_dir``. Cada imagem possui
em geral 5 legendas. A leitura usa apenas ``json`` (sem pycocotools).
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Callable, Dict, List, Optional

from .base import ImageCaptionDataset


class CocoCaptions(ImageCaptionDataset):
    name = "coco"

    def __init__(self, root: str, split: str = "train2017", ann_file: Optional[str] = None,
                 image_dir: Optional[str] = None, max_images: Optional[int] = None,
                 transform: Optional[Callable] = None):
        super().__init__(transform)
        ann_file = ann_file or os.path.join(root, "annotations", f"captions_{split}.json")
        self.image_dir = image_dir or os.path.join(root, split)
        with open(ann_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        caps: Dict[int, List[str]] = defaultdict(list)
        for a in data["annotations"]:
            caps[int(a["image_id"])].append(" ".join(str(a["caption"]).split()))
        images = sorted(data["images"], key=lambda im: int(im["id"]))
        if max_images is not None:
            images = images[: int(max_images)]
        self._ids = [int(im["id"]) for im in images]
        self._files = [im["file_name"] for im in images]
        self._caps = [caps.get(i, []) for i in self._ids]
        self._sizes = [(int(im.get("width", 0)), int(im.get("height", 0))) for im in images]

    def __len__(self) -> int:
        return len(self._ids)

    def image_key(self, i: int) -> str:
        return str(self._ids[i])

    def captions(self, i: int) -> List[str]:
        return list(self._caps[i])

    def image_path(self, i: int) -> str:
        return os.path.join(self.image_dir, self._files[i])

    def image_size(self, i: int):
        """(largura, altura) registrada no JSON, sem abrir o arquivo."""
        return self._sizes[i]
