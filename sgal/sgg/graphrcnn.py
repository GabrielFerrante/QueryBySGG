"""Graph R-CNN (Yang et al., ECCV 2018), variante ``sg_baseline``, treinada no VG150.

Código: https://github.com/jayden118/Graph-RCNN (derivado de ``maskrcnn-benchmark``, escrito para PyTorch 1.0).
Pesos: ``sg_baseline_ckpt.pth``, obtidos manualmente pelo usuário (não há download automático). Esse arquivo já
inclui o detector (Faster R-CNN ResNet-101 C4) e o cabeçote de relações, de modo que ``faster_rcnn_ckpt.pth`` não é
necessário. A variante ``sg_imp`` não é usada.

Uso::

    sgg = GraphRCNNGenerator(repo_path="Graph-RCNN", checkpoint="ckpt/sg_baseline_ckpt.pth", device="cuda")

O código do repositório não é alterado. Para rodar no Python e no PyTorch atuais, este módulo injeta, antes de
importá-lo, as peças que mudaram:

* ``lib.scene_parser.rcnn._C`` (extensão CUDA compilada do repositório) é substituído por ``nms``, ``roi_align`` e
  ``roi_pool`` do ``torchvision.ops``, que implementam a mesma operação (``roi_align`` sem alinhamento de meio pixel,
  como no Detectron);
* ``torch._six`` e ``_download_url_to_file``, removidos do PyTorch, recebem substitutos mínimos;
* ``numpy.float``, removido do NumPy, é restaurado só durante a construção do modelo.

Dependências além das do projeto: ``yacs`` e ``easydict`` (importadas pelo próprio repositório).

A API reproduz a avaliação do repositório:

* pré-processamento: lado menor em 800 pixels (lado maior limitado a 1024), BGR em 0-255 e subtração da média, com o
  lote completado com zeros até múltiplos de 32;
* saída: até 64 detecções por imagem (limiar 0,05 e NMS 0,5 por classe) e, para cada par ordenado de detecções, a
  distribuição softmax sobre os 50 predicados e o fundo. O predicado de cada par é o de maior probabilidade, sem
  contar o fundo, e a aresta é ordenada pelo produto dos escores de sujeito, predicado e objeto, como em
  ``SceneParser._post_processing``.

As probabilidades do Graph R-CNN não estão na escala do RelTR. A seleção e a análise usam as confianças alinhadas
(``sgal.graphs.align_to_reference``).
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
import types
from typing import List, Optional

import numpy as np
import torch

from ..graphs import SceneGraph
from ..vocab import VG150_OBJECTS, VG150_PREDICATES
from .base import SceneGraphGenerator, isolated_repo_import
from .pix2grp import graph_from_prediction

_CONFIG = os.path.join("configs", "sgg_res101_step.yaml")
_MEAN_BGR = (102.9801, 115.9465, 122.7717)
_MIN_SIZE, _MAX_SIZE, _DIVISIBLE = 800, 1024, 32
_KEY_MAP = (("roi_heads.relation.feature_extractor.", "rel_heads.rel_predictor.pred_feature_extractor."),
            ("roi_heads.relation.predictor.", "rel_heads.rel_predictor.predictor."))


def remap_state_dict(sd: dict) -> dict:
    """Ajusta os nomes do checkpoint (``DataParallel`` e cabeçote de relações) aos do modelo atual."""
    out = {}
    for k, v in sd.items():
        k = k[len("module."):] if k.startswith("module.") else k
        for old, new in _KEY_MAP:
            if k.startswith(old):
                k = new + k[len(old):]
        out[k] = v
    return out


def _resized_hw(h: int, w: int, min_size: int = _MIN_SIZE, max_size: int = _MAX_SIZE):
    """Tamanho (altura, largura) após o redimensionamento do repositório (``transforms.Resize``)."""
    size = min_size
    lo, hi = float(min(w, h)), float(max(w, h))
    if hi / lo * size > max_size:
        size = int(round(max_size * lo / hi))
    if (w <= h and w == size) or (h <= w and h == size):
        return h, w
    if w < h:
        return int(size * h / w), size
    return size, int(size * w / h)


class _Preprocess:
    """Pré-processamento serializável (vai aos workers do DataLoader sem levar o modelo junto)."""

    def __call__(self, image):
        w, h = image.size
        oh, ow = _resized_hw(h, w)
        image = image.convert("RGB").resize((ow, oh))                   # bilinear, como T.Resize do repositório
        x = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1).float()
        x = x[[2, 1, 0]]                                                # RGB -> BGR, mantendo 0-255
        return x - torch.tensor(_MEAN_BGR).view(3, 1, 1)


def pad_batch(images: List[torch.Tensor], divisible: int = _DIVISIBLE):
    """Empilha imagens de tamanhos diferentes, completando com zeros até múltiplos de ``divisible``."""
    h = max(i.shape[1] for i in images)
    w = max(i.shape[2] for i in images)
    h, w = int(math.ceil(h / divisible) * divisible), int(math.ceil(w / divisible) * divisible)
    out = images[0].new_zeros((len(images), images[0].shape[0], h, w))
    for o, i in zip(out, images):
        o[:, :i.shape[1], :i.shape[2]].copy_(i)
    return out, [tuple(i.shape[1:]) for i in images]


def rank_triplets(obj_scores, rel_pairs, pred_probs, topk: int):
    """Escolhe, por par, o predicado mais provável (sem o fundo) e ordena as ``topk`` arestas pelo produto s*p*o.

    ``pred_probs`` tem as colunas (fundo, 50 predicados). Devolve (pares, predicados 0-based, escores do predicado).
    """
    p, pred = pred_probs[:, 1:].max(1)
    score = obj_scores[rel_pairs[:, 0]] * obj_scores[rel_pairs[:, 1]] * p
    order = score.argsort(descending=True)[: int(topk)]
    return rel_pairs[order], pred[order], p[order]


def graph_from_outputs(labels, scores, rel_pairs, pred_probs, topk: int = 100) -> SceneGraph:
    """Converte a saída do Graph R-CNN para uma imagem em ``SceneGraph``.

    ``labels`` vão de 1 a 150 (0 é o fundo), e o índice no vocabulário VG150 é ``label - 1``.
    """
    if len(rel_pairs) == 0:
        return SceneGraph.empty()
    pairs, pred, p = rank_triplets(scores, rel_pairs, pred_probs, topk)
    f = lambda t: t.detach().cpu().numpy()
    return graph_from_prediction(f(labels) - 1, f(scores), f(pairs), f(pred), f(p), topk)


@contextlib.contextmanager
def _numpy_aliases():
    """``numpy.float`` (removido do NumPy) enquanto o modelo é construído."""
    added = [n for n, t in (("float", float), ("bool", bool), ("int", int)) if n not in np.__dict__]
    for n in added:
        setattr(np, n, {"float": float, "bool": bool, "int": int}[n])
    try:
        yield
    finally:
        for n in added:
            delattr(np, n)


def _install_compat():
    """Substitutos do que o PyTorch atual não tem mais e da extensão ``_C`` que seria compilada."""
    import torchvision
    import torch.hub
    import torch.utils.model_zoo
    if not hasattr(torch, "_six"):
        six = types.ModuleType("torch._six")
        six.PY3 = True
        sys.modules["torch._six"] = six
        torch._six = six
    for m in (torch.hub, torch.utils.model_zoo):
        if not hasattr(m, "_download_url_to_file"):
            m._download_url_to_file = torch.hub.download_url_to_file
    ops = types.ModuleType("lib.scene_parser.rcnn._C")
    ops.nms = lambda boxes, scores, thr: torchvision.ops.nms(boxes, scores, thr)
    ops.roi_align_forward = lambda x, rois, scale, ph, pw, ratio: torchvision.ops.roi_align(
        x, rois, (ph, pw), scale, ratio, aligned=False)
    ops.roi_pool_forward = lambda x, rois, scale, ph, pw: (torchvision.ops.roi_pool(x, rois, (ph, pw), scale), None)
    sys.modules["lib.scene_parser.rcnn._C"] = ops


def _fields_follow_boxes(*classes):
    """Campos tensoriais passam a ficar no dispositivo das caixas.

    O repositório cria ``torch.arange(...)`` na CPU e indexa com índices da GPU, o que o PyTorch antigo aceitava.
    """
    for cls in classes:
        orig = cls.add_field

        def add_field(self, field, data, _orig=orig):
            if torch.is_tensor(data) and data.device != self.bbox.device:
                data = data.to(self.bbox.device)
            _orig(self, field, data)
        cls.add_field = add_field


class GraphRCNNGenerator(SceneGraphGenerator):
    name = "graphrcnn"
    object_names = VG150_OBJECTS
    predicate_names = VG150_PREDICATES

    def __init__(self, repo_path: str, checkpoint: str, device: Optional[str] = None, topk: int = 100):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.topk, self.checkpoint = int(topk), checkpoint
        self._prep = _Preprocess()
        try:
            import yacs  # noqa: F401
            import easydict  # noqa: F401
        except ImportError as e:
            raise ImportError("o Graph R-CNN exige os pacotes 'yacs' e 'easydict'. Instale com: pip install yacs easydict") from e
        with isolated_repo_import(repo_path, top_level=("lib",)):
            _install_compat()
            from lib.config import cfg as base_cfg
            from lib.scene_parser.parser import build_scene_parser
            from lib.scene_parser.rcnn.structures.image_list import ImageList
            from lib.scene_parser.rcnn.structures.bounding_box import BoxList
            from lib.scene_parser.rcnn.structures.bounding_box_pair import BoxPairList
            _fields_follow_boxes(BoxList, BoxPairList)
            self._image_list = ImageList
            cfg = base_cfg.clone()
            cfg.merge_from_file(os.path.join(os.path.abspath(repo_path), _CONFIG))
            cfg.MODEL.ALGORITHM = "sg_baseline"
            cfg.MODEL.WEIGHT_IMG = cfg.MODEL.WEIGHT_DET = ""            # os pesos vêm só do checkpoint abaixo
            with _numpy_aliases():
                model = build_scene_parser(cfg)
        sd = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(remap_state_dict(sd), strict=True)
        self.model = model.to(self.device)
        self.model.eval()

    def preprocess(self, image):
        return self._prep(image)

    def preprocess_fn(self):
        return self._prep

    @torch.no_grad()
    def predict(self, batch: List[torch.Tensor]) -> List[SceneGraph]:
        x, sizes = pad_batch(batch)
        detections, pairs = self.model(self._image_list(x.to(self.device), sizes))
        return [graph_from_outputs(d.get_field("labels"), d.get_field("scores"), r.get_field("idx_pairs"),
                                   r.get_field("scores"), self.topk) for d, r in zip(detections, pairs)]

    def describe(self):
        return {**super().describe(), "paper": "Yang et al., Graph R-CNN for Scene Graph Generation, ECCV 2018",
                "algorithm": "sg_baseline", "checkpoint": self.checkpoint, "topk": self.topk,
                "confidence": "sub x pred x obj (probabilidades softmax, predicado sem o fundo)"}
