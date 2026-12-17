"""GQA (imagens e, opcionalmente, perguntas e respostas como texto e grafos de cena anotados como referência).

Estrutura esperada (download oficial)::

    <root>/images/images/<image_id>.jpg      # ou <root>/images/<image_id>.jpg
    <root>/questions1.2/*_balanced_questions.json
    <root>/sceneGraphs/*_sceneGraphs.json    # grafos anotados (train e val)

O GQA não possui legendas de imagem inteira. Sem ``questions_files``, ``captions`` devolve lista vazia, o que basta
para a geração dos grafos. Com ``questions_files``, cada texto da imagem é ``"<pergunta> <resposta>"``, na ordem do
arquivo. Só os arquivos com resposta servem (train, val e testdev). Na primeira leitura é gerado um cache por arquivo
em ``cache_dir`` (padrão: ``<root>/.sgal_cache``), lido em fluxo quando o pacote ``ijson`` existe. Os
identificadores são textuais (por exemplo ``2405722`` ou ``n161313``).

Com ``scene_graphs_dir`` (relativo a ``root``), todos os ``*_sceneGraphs.json`` da pasta são lidos, e
``reference_triples`` devolve as tripletas ``(sujeito, predicado, objeto)`` anotadas, com os nomes do GQA. As imagens
fora de train e val não têm grafo e devolvem lista vazia.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .base import ImageCaptionDataset
from .visual_genome import VisualGenomeCaptions


def _json_items(path: str):
    """Pares (chave, valor) de um JSON cujo topo é um objeto, em fluxo quando o ``ijson`` existe."""
    try:
        import ijson  # type: ignore
    except ImportError:
        ijson = None
    with open(path, "rb") as f:
        yield from (ijson.kvitems(f, "") if ijson is not None else json.load(f).items())


def _parse_questions(path: str) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for _, q in _json_items(path):
        if q.get("answer") is not None:
            out.setdefault(str(q["imageId"]), []).append(f"{q['question']} {q['answer']}")
    return out


def _parse_scene_graphs(path: str) -> Dict[str, List[Tuple[str, str, str]]]:
    out: Dict[str, List[Tuple[str, str, str]]] = {}
    for iid, g in _json_items(path):
        objs = g.get("objects", {})
        out[str(iid)] = [(o["name"], r["name"], objs[r["object"]]["name"])
                         for o in objs.values() for r in o.get("relations", []) if r["object"] in objs]
    return out


class GQAImages(ImageCaptionDataset):
    name = "gqa"

    def __init__(self, root: str, image_dir: Optional[str] = None, max_images: Optional[int] = None,
                 questions_files: Optional[Sequence[str]] = None, scene_graphs_dir: Optional[str] = None,
                 cache_dir: Optional[str] = None, transform: Optional[Callable] = None):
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
        cache_dir = cache_dir or os.path.join(root, ".sgal_cache")
        self._qa: Dict[str, List[str]] = {}
        for qf in questions_files or ():
            tag = "gqa_qa_" + os.path.splitext(os.path.basename(qf))[0]
            part = VisualGenomeCaptions._load_cached(os.path.join(root, qf), cache_dir, tag, _parse_questions, key=str)
            for k, v in part.items():
                self._qa.setdefault(k, []).extend(v)
        self._sg: Optional[Dict[str, list]] = None
        if scene_graphs_dir:
            files = sorted(glob.glob(os.path.join(root, scene_graphs_dir, "*_sceneGraphs.json")))
            if not files:
                raise FileNotFoundError(f"nenhum *_sceneGraphs.json em {os.path.join(root, scene_graphs_dir)}")
            self._sg = {}
            for sf in files:
                tag = "gqa_sg_" + os.path.splitext(os.path.basename(sf))[0]
                self._sg.update(VisualGenomeCaptions._load_cached(sf, cache_dir, tag, _parse_scene_graphs, key=str))

    def __len__(self) -> int:
        return len(self._files)

    def image_key(self, i: int) -> str:
        return os.path.splitext(self._files[i])[0]

    def captions(self, i: int) -> List[str]:
        return list(self._qa.get(self.image_key(i), []))

    def image_path(self, i: int) -> str:
        return os.path.join(self.image_dir, self._files[i])

    def reference_triples(self, i: int):
        return None if self._sg is None else [tuple(t) for t in self._sg.get(self.image_key(i), [])]
