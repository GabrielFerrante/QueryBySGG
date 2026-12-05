"""Geração dos grafos de cena antes do aprendizado ativo.

``generate_scene_graphs`` percorre um dataset com um gerador de grafos (SGG) congelado e
grava os grafos em shards ``.npz``. O processo é retomável (shards já gravados são
reaproveitados) e verifica, ao retomar, que o dataset, o SGG e a ordem das imagens são os
mesmos da execução original.

Estrutura gravada em ``out_dir``::

    meta.json                  configuração do SGG, do dataset e dos vocabulários
    shards/shard_00000.npz     grafos das posições [0, shard_size) da lista de imagens
    shards/shard_00001.npz     ...

Os grafos são calculados uma única vez. Todos os ciclos, estratégias e ablações usam o
mesmo ``SceneGraphStore`` resultante.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Optional, Sequence

import numpy as np
import torch

from .datasets.base import IndexedView
from .graphs import SceneGraph, SceneGraphStore
from .sgg.base import SceneGraphGenerator


def _collate_raw(batch):
    return {"position": [b["position"] for b in batch], "index": [b["index"] for b in batch],
            "image_key": [b["image_key"] for b in batch], "valid": [b["valid"] for b in batch],
            "image": [b["image"] for b in batch]}


def _image_base(dataset):
    """Pasta-base das imagens: image_dir (COCO) ou root (LAION e Visual Genome). None se não houver."""
    base = getattr(dataset, "image_dir", None) or getattr(dataset, "root", None)
    return os.path.abspath(base) if base else None


def _image_paths(dataset, positions, base):
    """Caminho de cada imagem relativo a base (barras normais). Vazio se o dataset não é baseado em arquivos."""
    out = []
    for i in positions:
        p = dataset.image_path(int(i))
        if not p:
            out.append("")
            continue
        try:
            out.append(os.path.relpath(p, base).replace(os.sep, "/") if base else str(p).replace(os.sep, "/"))
        except ValueError:                                   # Windows: unidade diferente da base
            out.append(str(p).replace(os.sep, "/"))
    return out

def subsample_indices(n: int, size: int, seed: int = 0) -> np.ndarray:
    """Subconjunto aleatório reprodutível (ordenado) de ``size`` posições entre ``n``."""
    rng = np.random.default_rng([seed, 99])
    return np.sort(rng.choice(n, size=min(size, n), replace=False)).astype(np.int64)


def generate_scene_graphs(dataset, sgg: SceneGraphGenerator, out_dir: str,
                          indices: Optional[Sequence[int]] = None, batch_size: int = 8,
                          num_workers: int = 4, shard_size: int = 2048, overwrite: bool = False,
                          progress_every: int = 20, verbose: bool = True) -> SceneGraphStore:
    """Gera (ou retoma) os grafos de cena de ``dataset`` com o modelo ``sgg``.

    ``indices`` seleciona um subconjunto do dataset (por exemplo, ``subsample_indices``).
    Devolve o ``SceneGraphStore`` completo, alinhado a ``indices`` (ou ao dataset inteiro).
    """
    if getattr(dataset, "transform", None) is not None:
        raise ValueError("o dataset deve ser criado com transform=None na geração de grafos: "
                         "o pré-processamento é feito por sgg.preprocess")
    pos = np.arange(len(dataset), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    os.makedirs(os.path.join(out_dir, "shards"), exist_ok=True)
    meta = {
        "sgg": sgg.name, 
        "sgg_config": sgg.describe(), 
        "dataset": getattr(dataset, "name", "dataset"),
        "n_images": int(pos.size), 
        "shard_size": int(shard_size), 
        "image_base_dir": _image_base(dataset),
        "indices_sha1": hashlib.sha1(pos.tobytes()).hexdigest(),
        "object_names": list(sgg.object_names), 
        "predicate_names": list(sgg.predicate_names),
    }
    meta_path = os.path.join(out_dir, "meta.json")
    if os.path.exists(meta_path) and not overwrite:
        old = json.load(open(meta_path))
        for k in ("sgg", "dataset", "n_images", "shard_size", "indices_sha1"):
            if old.get(k) != meta[k]:
                raise RuntimeError(f"meta.json existente difere em {k!r} ({old.get(k)!r} != {meta[k]!r}). "
                                   "Use overwrite=True ou outro out_dir.")
    elif overwrite:
        for f in os.listdir(os.path.join(out_dir, "shards")):
            os.remove(os.path.join(out_dir, "shards", f))
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    n_shards = (pos.size + shard_size - 1) // shard_size
    t0 = time.time()
    for s in range(n_shards):
        path = os.path.join(out_dir, "shards", f"shard_{s:05d}.npz")
        if os.path.exists(path):
            continue
        sl = pos[s * shard_size:(s + 1) * shard_size]
        view = IndexedView(dataset, sl, image_transform=None)
        view_tf = _PreprocessView(view, sgg.preprocess_fn())
        loader = torch.utils.data.DataLoader(view_tf, batch_size=batch_size, num_workers=num_workers,
                                             shuffle=False, collate_fn=_collate_raw)
        graphs, keys = [], []
        with torch.inference_mode():
            for bi, b in enumerate(loader):
                gs = sgg.predict(b["image"])
                if len(gs) != len(b["image"]):
                    raise RuntimeError(f"{sgg.name}.predict devolveu {len(gs)} grafos para {len(b['image'])} imagens")
                for g, ok in zip(gs, b["valid"]):
                    g.validate()
                    graphs.append(g if ok else SceneGraph.empty(valid=False))
                keys += b["image_key"]
                if verbose and progress_every and bi % progress_every == 0:
                    done = s * shard_size + len(graphs)
                    rate = done / max(time.time() - t0, 1e-9)
                    print(f"[{sgg.name}] shard {s + 1}/{n_shards}  {done}/{pos.size} imagens  ({rate:.1f} img/s)",
                          flush=True)
        SceneGraphStore.from_graphs(graphs, keys, sl, meta, image_paths=_image_paths(dataset, sl, meta["image_base_dir"])).save(path)
    return SceneGraphStore.load_dir(out_dir)


class _PreprocessView(torch.utils.data.Dataset):
    """Aplica ``sgg.preprocess`` nos workers e mantém os metadados do item."""

    def __init__(self, view: IndexedView, fn):
        self.view, self.fn = view, fn

    def __len__(self):
        return len(self.view)

    def __getitem__(self, j):
        item = self.view[j]
        return {"position": item["position"], "index": item["index"], "image_key": item["image_key"],
                "valid": item["valid"], "image": self.fn(item["image"])}
