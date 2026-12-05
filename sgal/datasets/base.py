"""Base comum dos datasets de imagem e legenda, collate e dataloaders.

Contrato de cada item (dict):

``index``      posição da imagem no dataset (inteiro)
``image_key``  chave textual estável da imagem (id do COCO, id do VG, nome do arquivo no LAION)
``image``      imagem PIL RGB, ou o resultado de ``transform`` quando fornecido
``captions``   lista de legendas (``list[str]``)
``valid``      False quando a imagem não pôde ser lida (substituída por um quadro preto)
``path``       caminho do arquivo da imagem

Os métodos ``captions(i)`` e ``image_key(i)`` não decodificam a imagem. É por eles
que o oráculo revela o rótulo verdadeiro após a seleção, sem custo de leitura de imagem.
"""
from __future__ import annotations

from abc import abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

_READ_ERRORS = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def open_rgb(path: str) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


class ImageCaptionDataset(Dataset):
    name = "base"

    def __init__(self, transform: Optional[Callable] = None):
        self.transform = transform

    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def image_key(self, i: int) -> str: ...

    @abstractmethod
    def captions(self, i: int) -> List[str]: ...

    def image_path(self, i: int) -> Optional[str]:
        return None

    def load_image(self, i: int) -> Image.Image:
        return open_rgb(self.image_path(i))

    def reference_triples(self, i: int) -> Optional[List[tuple]]:
        """Tripletas de referência (sujeito, predicado, objeto), quando o dataset as possui."""
        return None

    @property
    def image_keys(self) -> List[str]:
        return [self.image_key(i) for i in range(len(self))]

    def __getitem__(self, i: int) -> Dict[str, Any]:
        i = int(i)
        valid = True
        try:
            img = self.load_image(i)
        except _READ_ERRORS:
            img, valid = Image.new("RGB", (64, 64)), False
        if self.transform is not None:
            img = self.transform(img)
        return {"index": i, "image_key": self.image_key(i), "image": img, "captions": self.captions(i),
                "valid": valid, "path": self.image_path(i) or ""}


class IndexedView(Dataset):
    """Subconjunto de um dataset, com transformação opcional da imagem aplicada nos workers.

    ``position`` é a posição dentro da visão, útil para realinhar o resultado com a lista de índices.
    """

    def __init__(self, dataset: Dataset, indices: Sequence[int], image_transform: Optional[Callable] = None):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.image_transform = image_transform

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, j: int) -> Dict[str, Any]:
        item = self.dataset[int(self.indices[j])]
        if self.image_transform is not None:
            item["image"] = self.image_transform(item["image"])
        item["position"] = int(j)
        return item


def collate_image_captions(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {k: [b[k] for b in batch] for k in batch[0] if k not in ("index", "valid")}
    out["index"] = torch.tensor([b["index"] for b in batch], dtype=torch.long)
    out["valid"] = torch.tensor([b["valid"] for b in batch], dtype=torch.bool)
    imgs = out["image"]
    if all(isinstance(x, torch.Tensor) for x in imgs) and len({tuple(x.shape) for x in imgs}) == 1:
        out["image"] = torch.stack(imgs)
    return out


def make_dataloader(dataset: Dataset, indices: Optional[Sequence[int]] = None, batch_size: int = 32,
                    num_workers: int = 4, shuffle: bool = False, pin_memory: bool = False,
                    image_transform: Optional[Callable] = None, collate_fn: Optional[Callable] = None,
                    seed: Optional[int] = None, **kwargs) -> DataLoader:
    """DataLoader sobre o dataset inteiro ou sobre um subconjunto de índices.

    ``image_transform`` é aplicado a cada imagem dentro dos workers. Com ``seed``, a
    ordem de ``shuffle`` é reprodutível.
    """
    ds = dataset
    if indices is not None or image_transform is not None:
        idx = np.arange(len(dataset)) if indices is None else indices
        ds = IndexedView(dataset, idx, image_transform)
    gen = None
    if seed is not None:
        gen = torch.Generator().manual_seed(int(seed))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=pin_memory, collate_fn=collate_fn or collate_image_captions,
                      persistent_workers=False, generator=gen, **kwargs)


def make_pool_dataloader(dataset: Dataset, store, pool_indices: Sequence[int], **kwargs) -> DataLoader:
    """DataLoader das imagens do pool (linhas do store), por exemplo o conjunto rotulado atual."""
    ds_idx = store.dataset_index[np.asarray(pool_indices, dtype=np.int64)]
    return make_dataloader(dataset, ds_idx, **kwargs)
