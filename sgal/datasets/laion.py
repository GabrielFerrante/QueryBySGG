"""Subconjunto do LAION (imagens e legendas), a partir de arquivos locais.

O LAION distribui apenas URLs e legendas (parquet). As imagens precisam ser baixadas
antes, por exemplo com ``img2dataset`` em formato ``files``. Este dataset exige acesso
aleatório por índice (requisito do aprendizado ativo), de modo que shards ``webdataset``
(.tar) não são lidos diretamente. Duas formas de entrada são aceitas:

1. **Manifesto** (``manifest``): arquivo ``.csv``, ``.tsv``, ``.jsonl`` ou ``.parquet``
   com uma coluna de caminho da imagem e uma de legenda. As colunas são detectadas
   entre ``path/image_path/file/filename`` e ``caption/text/TEXT/alt_text``, ou
   informadas em ``path_col`` e ``caption_col``. Caminhos relativos são resolvidos a
   partir de ``root``. O formato parquet exige ``pandas`` e ``pyarrow``.
2. **Varredura de pasta** (sem manifesto): todas as imagens abaixo de ``root``. A
   legenda é lida de ``<nome>.txt`` ou da chave ``caption``/``TEXT``/``text`` de
   ``<nome>.json``, conforme a saída padrão do ``img2dataset``.

Imagens corrompidas ou ausentes são marcadas com ``valid=False`` pelo ``__getitem__``.
"""
from __future__ import annotations

import csv
import json
import os
from typing import Callable, Dict, List, Optional, Tuple

from .base import ImageCaptionDataset

_IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
_PATH_COLS = ("path", "image_path", "file", "filename", "file_name", "image")
_CAP_COLS = ("caption", "text", "TEXT", "alt_text", "txt")
_JSON_CAP_KEYS = ("caption", "TEXT", "text")


def _pick(cols, wanted, candidates, what):
    if wanted:
        if wanted not in cols:
            raise KeyError(f"coluna {wanted!r} ({what}) não existe. Colunas: {list(cols)}")
        return wanted
    for c in candidates:
        if c in cols:
            return c
    raise KeyError(f"não foi possível detectar a coluna de {what}. Colunas: {list(cols)}")


def _read_manifest(path: str, path_col, caption_col) -> List[Tuple[str, str]]:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".csv", ".tsv"):
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f, delimiter="\t" if ext == ".tsv" else ",")
            rows = list(rd)
            cols = rd.fieldnames or []
    elif ext in (".jsonl", ".ndjson"):
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        cols = list(rows[0]) if rows else []
    elif ext == ".parquet":
        try:
            import pandas as pd
            df = pd.read_parquet(path)
        except ImportError as e:
            raise ImportError("ler .parquet exige pandas e pyarrow (pip install pandas pyarrow)") from e
        rows, cols = df.to_dict("records"), list(df.columns)
    else:
        raise ValueError(f"formato de manifesto não suportado: {ext}")
    pc = _pick(cols, path_col, _PATH_COLS, "caminho da imagem")
    cc = _pick(cols, caption_col, _CAP_COLS, "legenda")
    return [(str(r[pc]), " ".join(str(r[cc]).split())) for r in rows]


class LaionSubset(ImageCaptionDataset):
    name = "laion"

    def __init__(self, root: str, manifest: Optional[str] = None, path_col: Optional[str] = None,
                 caption_col: Optional[str] = None, max_images: Optional[int] = None,
                 transform: Optional[Callable] = None):
        super().__init__(transform)
        self.root = root
        self._paths: List[str] = []
        self._keys: List[str] = []
        self._inline: List[Optional[str]] = []
        if manifest:
            mp = manifest if os.path.isabs(manifest) else os.path.join(root, manifest)
            for p, cap in _read_manifest(mp, path_col, caption_col):
                full = p if os.path.isabs(p) else os.path.join(root, p)
                self._paths.append(full)
                self._keys.append(os.path.splitext(p)[0].replace(os.sep, "/"))
                self._inline.append(cap)
        else:
            found: List[str] = []
            for dp, _, files in os.walk(root):
                found += [os.path.join(dp, f) for f in files if f.lower().endswith(_IMG_EXT)]
            for full in sorted(found):
                self._paths.append(full)
                self._keys.append(os.path.splitext(os.path.relpath(full, root))[0].replace(os.sep, "/"))
                self._inline.append(None)
        if not self._paths:
            raise FileNotFoundError(f"nenhuma imagem encontrada em {root!r}")
        if max_images is not None:
            n = int(max_images)
            self._paths, self._keys, self._inline = self._paths[:n], self._keys[:n], self._inline[:n]

    def __len__(self) -> int:
        return len(self._paths)

    def image_key(self, i: int) -> str:
        return self._keys[i]

    def image_path(self, i: int) -> str:
        return self._paths[i]

    def captions(self, i: int) -> List[str]:
        if self._inline[i] is not None:
            return [self._inline[i]] if self._inline[i] else []
        stem = os.path.splitext(self._paths[i])[0]
        try:
            with open(stem + ".txt", encoding="utf-8") as f:
                cap = " ".join(f.read().split())
            return [cap] if cap else []
        except OSError:
            pass
        try:
            with open(stem + ".json", encoding="utf-8") as f:
                meta: Dict = json.load(f)
            for k in _JSON_CAP_KEYS:
                if meta.get(k):
                    return [" ".join(str(meta[k]).split())]
        except (OSError, ValueError):
            pass
        return []
