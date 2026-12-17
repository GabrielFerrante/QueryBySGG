"""Visual Genome 100K (imagens e legendas).

Estrutura esperada (arquivos oficiais do Visual Genome)::

    <root>/VG_100K/<image_id>.jpg
    <root>/VG_100K_2/<image_id>.jpg
    <root>/region_descriptions.json        # legendas
    <root>/relationships.json              # opcional, grafo de referência
    <root>/scene_graphs.json               # alternativa a relationships.json (relações por subject_id/object_id)

O Visual Genome não possui legendas de imagem inteira. As legendas são as descrições
de região (``region_descriptions.json``): frases curtas, em geral dezenas por imagem.
``max_captions`` limita quantas são mantidas por imagem.

Os arquivos JSON do Visual Genome são grandes (centenas de MB). Na primeira leitura
é gerado um cache compacto em ``cache_dir`` (padrão: ``<root>/.sgal_cache``). Se o
pacote opcional ``ijson`` estiver instalado, a leitura é feita em fluxo, com muito
menos memória. Sem ``ijson``, ``json.load`` pode exigir vários GB de RAM.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .base import ImageCaptionDataset


def _iter_json_array(path: str) -> Iterator[dict]:
    try:
        import ijson  # type: ignore
    except ImportError:
        ijson = None
    if ijson is not None:
        with open(path, "rb") as f:
            yield from ijson.items(f, "item")
    else:
        with open(path, "r", encoding="utf-8") as f:
            yield from json.load(f)


def _obj_name(o: dict) -> str:
    name = o.get("name")
    if name is None:
        names = o.get("names") or [""]
        name = names[0]
    return " ".join(str(name).lower().split())


class VisualGenomeCaptions(ImageCaptionDataset):
    name = "vg100k"

    def __init__(self, root: str, parts: Sequence[str] = ("VG_100K", "VG_100K_2"),
                 regions_file: Optional[str] = "region_descriptions.json",
                 relationships_file: Optional[str] = None, cache_dir: Optional[str] = None,
                 max_captions: Optional[int] = None, max_images: Optional[int] = None,
                 transform: Optional[Callable] = None):
        super().__init__(transform)
        self.root = root
        cache_dir = cache_dir or os.path.join(root, ".sgal_cache")
        paths: Dict[int, str] = {}
        for part in parts:
            d = os.path.join(root, part)
            if not os.path.isdir(d):
                continue
            with os.scandir(d) as it:
                for e in it:
                    stem, ext = os.path.splitext(e.name)
                    if ext.lower() == ".jpg" and stem.isdigit():
                        paths.setdefault(int(stem), e.path)
        if not paths:
            raise FileNotFoundError(f"nenhuma imagem em {[os.path.join(root, p) for p in parts]}")

        self._regions: Dict[int, List[str]] = {}
        if regions_file:
            self._regions = self._load_cached(os.path.join(root, regions_file), cache_dir, "regions",
                                              self._parse_regions)
        self._rels: Optional[Dict[int, List[Tuple[str, str, str]]]] = None
        if relationships_file:
            self._rels = self._load_cached(os.path.join(root, relationships_file), cache_dir, "relationships",
                                           self._parse_relationships)

        ids = sorted(paths)
        if regions_file:
            ids = [i for i in ids if i in self._regions]
        if max_images is not None:
            ids = ids[: int(max_images)]
        self._ids = ids
        self._paths = [paths[i] for i in ids]
        self.max_captions = max_captions

    # ------------------------------------------------------------------ leitura dos JSON
    @staticmethod
    def _parse_regions(path: str) -> Dict[int, List[str]]:
        out: Dict[int, List[str]] = {}
        for item in _iter_json_array(path):
            iid = int(item.get("id", item.get("image_id")))
            seen, phrases = set(), []
            for r in item.get("regions", []):
                p = " ".join(str(r.get("phrase", "")).split())
                if p and p.lower() not in seen:
                    seen.add(p.lower()); phrases.append(p)
            out[iid] = phrases
        return out

    @staticmethod
    def _parse_relationships(path: str) -> Dict[int, List[Tuple[str, str, str]]]:
        out: Dict[int, List[Tuple[str, str, str]]] = {}
        """Lê ``relationships.json`` (sujeito e objeto aninhados) ou ``scene_graphs.json`` (por ``subject_id``).

        No ``scene_graphs.json`` a relação aponta para os objetos por identificador, e os nomes são resolvidos
        pela lista ``objects`` da mesma imagem. Relações cujo objeto não for encontrado são descartadas. Os rótulos
        são os do Visual Genome original (não restritos ao VG150), em minúsculas e sem espaços repetidos.
        """
        out: Dict[int, List[Tuple[str, str, str]]] = {}
        for item in _iter_json_array(path):
            iid = int(item.get("image_id", item.get("id")))
            names = {o["object_id"]: _obj_name(o) for o in item.get("objects", []) if "object_id" in o}
            triples = []
            for r in item.get("relationships", []):
                if "subject" in r and "object" in r:
                    s, o = _obj_name(r["subject"]), _obj_name(r["object"])
                else:
                    s, o = names.get(r.get("subject_id")), names.get(r.get("object_id"))
                    if s is None or o is None:
                        continue
                triples.append((s, " ".join(str(r["predicate"]).lower().split()), o))
            out[iid] = triples
        return out

    @staticmethod
    def _load_cached(path: str, cache_dir: str, tag: str, parser, key=int):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        stamp = f"{os.path.getsize(path)}_{int(os.path.getmtime(path))}"
        cache = os.path.join(cache_dir, f"vg_{tag}_{stamp}.json")
        if os.path.exists(cache):
            with open(cache, "r", encoding="utf-8") as f:
                return {key(k): v for k, v in json.load(f).items()}
        data = parser(path)
        try:
            os.makedirs(cache_dir, exist_ok=True)
            with open(cache + ".tmp", "w", encoding="utf-8") as f:
                json.dump({str(k): v for k, v in data.items()}, f)
            os.replace(cache + ".tmp", cache)
        except OSError:
            pass                                    # cache é opcional (diretório somente leitura)
        return data

    # ------------------------------------------------------------------ interface
    def __len__(self) -> int:
        return len(self._ids)

    def image_key(self, i: int) -> str:
        return str(self._ids[i])

    def captions(self, i: int) -> List[str]:
        caps = self._regions.get(self._ids[i], [])
        return list(caps if self.max_captions is None else caps[: self.max_captions])

    def image_path(self, i: int) -> str:
        return self._paths[i]

    def reference_triples(self, i: int):
        return None if self._rels is None else list(self._rels.get(self._ids[i], []))
