"""Interface comum dos geradores de grafos de cena (SGG).

Um gerador converte imagens em ``SceneGraph``. A conversão é dividida em duas etapas
para que o pré-processamento (decodificação, redimensionamento, normalização) rode nos
workers do DataLoader e a inferência rode na GPU:

``preprocess(image_pil)``  executado nos workers, devolve um objeto empilhável pela
                           lista (tensor, array) que será passado a ``predict``.
``predict(batch)``         recebe uma lista de objetos de ``preprocess`` e devolve uma
                           lista de ``SceneGraph`` (um por imagem), na mesma ordem.

Os escores de sujeito, predicado e objeto de cada aresta são guardados em separado
(ver ``graphs.py``), o que permite escolher depois a definição de confiança.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Sequence

from ..graphs import SceneGraph


class SceneGraphGenerator(ABC):
    name: str = "sgg"
    object_names: Sequence[str] = ()
    predicate_names: Sequence[str] = ()

    @abstractmethod
    def preprocess(self, image) -> Any: ...

    @abstractmethod
    def predict(self, batch: List[Any]) -> List[SceneGraph]: ...

    def preprocess_fn(self):
        """Callable leve e serializável usado nos workers do DataLoader.

        Padrão: o próprio método ``preprocess``. Os modelos reais sobrescrevem para não
        serializar o modelo inteiro quando o DataLoader usa ``spawn`` (macOS, Windows).
        """
        return self.preprocess

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "class": type(self).__name__}


def model_summary(model, depth: int = 2) -> str:
    """Tabela das camadas do modelo até ``depth`` níveis: nome, classe, parâmetros e dispositivo.

    Os parâmetros de cada linha incluem os dos submódulos. Listas de módulos iguais (``ModuleList``) mostram
    apenas o primeiro elemento e a quantidade, para a tabela não ficar com centenas de linhas repetidas.
    """
    rows, skip = [], []
    for name, mod in model.named_modules():
        if not name:
            continue
        if any(name.startswith(sp + ".") for sp in skip) or name.count(".") + 1 > depth:
            continue
        parent_name, _, last = name.rpartition(".")
        parent = dict(model.named_modules()).get(parent_name) if parent_name else model
        if last.isdigit() and type(parent).__name__ in ("ModuleList", "Sequential") and last != "0":
            continue                                             # só o primeiro elemento da lista é listado
        n = sum(p.numel() for p in mod.parameters())
        dev = next((str(p.device) for p in mod.parameters()), next((str(b.device) for b in mod.buffers()), "-"))
        extra = f"  x{len(mod)}" if type(mod).__name__ == "ModuleList" else ""
        rows.append(("  " * (name.count(".")) + name, type(mod).__name__ + extra, n, dev))
    w0 = max([len(r[0]) for r in rows] + [6])
    w1 = max([len(r[1]) for r in rows] + [6])
    lines = [f"{'camada':<{w0}}  {'classe':<{w1}}  {'parâmetros':>14}  dispositivo", "-" * (w0 + w1 + 34)]
    lines += [f"{n:<{w0}}  {c:<{w1}}  {k:>14,}  {d}".replace(",", ".") for n, c, k, d in rows]
    total = sum(p.numel() for p in model.parameters())
    train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lines += ["-" * (w0 + w1 + 34), f"total: {total:,} parâmetros ({train:,} treináveis)".replace(",", ".")]
    return "\n".join(lines)


def safe_torch_load(path: str, trust_checkpoint: bool = False):
    """Carrega um checkpoint. Por padrão usa ``weights_only=True`` (sem execução de pickle).

    Checkpoints do RelTR e do EGTR são baixados do Google Drive e contêm objetos Python
    além dos tensores (argumentos, estado do otimizador, Lightning). Se o carregamento
    seguro falhar, o usuário deve verificar a origem do arquivo e repetir com
    ``trust_checkpoint=True``.
    """
    import pickle

    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except (pickle.UnpicklingError, RuntimeError, AttributeError) as e:
        if not trust_checkpoint:
            raise RuntimeError(
                f"Falha ao carregar {path!r} com weights_only=True ({e}). O arquivo contém objetos "
                "Python além de tensores. Se a origem for confiável, repita com trust_checkpoint=True."
            ) from e
        return torch.load(path, map_location="cpu", weights_only=False)


@contextlib.contextmanager
def isolated_repo_import(repo_path: str, top_level: Sequence[str]):
    """Importa módulos de um repositório externo sem colidir com outros repositórios.

    RelTR e EGTR definem pacotes de mesmo nome (``util``, ``lib``). Dentro do bloco, o
    repositório é colocado no início de ``sys.path`` e os módulos de nível superior
    listados em ``top_level`` são temporariamente removidos de ``sys.modules``. Ao sair,
    os módulos carregados do repositório são retirados e os anteriores restaurados. Os
    objetos já construídos continuam funcionando, pois mantêm referências às suas funções.
    """
    repo_path = os.path.abspath(repo_path)
    if not os.path.isdir(repo_path):
        raise FileNotFoundError(f"repositório não encontrado: {repo_path}")
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] in top_level}
    for k in saved:
        del sys.modules[k]
    sys.path.insert(0, repo_path)
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path.remove(repo_path)
        for k in [k for k in sys.modules if k.split(".")[0] in top_level]:
            del sys.modules[k]
        sys.modules.update(saved)
