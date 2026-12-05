"""RelTR (Cong et al., TPAMI 2023): gerador de grafos de cena de um estágio, treinado no VG150.

Código e pesos oficiais: https://github.com/yrcong/RelTR (checkpoint ``checkpoint0149.pth``,
hospedado no Google Drive, indicado no README do repositório).

Uso::

    sgg = RelTRGenerator(repo_path="sgg_models/RelTR", checkpoint="sgg_models/RelTR/ckpt/checkpoint0149.pth", device="cuda")

O repositório do RelTR precisa estar clonado em ``repo_path`` (o código do modelo não é
reimplementado aqui). A API reproduz ``inference.py`` do repositório:

* pré-processamento: ``Resize`` pelo lado menor (800), ``ToTensor`` e normalização ImageNet;
* saída: para cada uma das 200 consultas de tripleta, as distribuições (softmax) de sujeito,
  predicado e objeto. O escore de cada componente é o máximo sobre as classes de primeiro
  plano (a classe 0 e a classe "sem objeto" são excluídas);
* tripletas ordenadas por produto sujeito x predicado x objeto, mantendo as ``topk`` melhores;
* como cada tripleta tem extremos próprios, os extremos de mesma classe com IoU >= ``merge_iou``
  são fundidos em um nó (ver ``graph_from_triplets``).
"""
from __future__ import annotations

import argparse
from typing import List, Optional

import numpy as np
import torch
import torchvision.transforms as T

from ..graphs import SceneGraph, graph_from_triplets
from ..vocab import VG150_OBJECTS, VG150_PREDICATES
from .base import SceneGraphGenerator, isolated_repo_import, safe_torch_load


def _cxcywh_to_xyxy(b: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


class RelTRGenerator(SceneGraphGenerator):
    name = "reltr"
    object_names = VG150_OBJECTS
    predicate_names = VG150_PREDICATES

    def __init__(self, repo_path: str, checkpoint: str, device: Optional[str] = None, topk: int = 100,
                 min_triplet_score: float = 0.0, short_side: int = 800, max_side: int = 1333,
                 merge_iou: float = 0.7, trust_checkpoint: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.topk, self.min_triplet_score, self.merge_iou = int(topk), float(min_triplet_score), float(merge_iou)
        self.short_side, self.max_side = int(short_side), int(max_side)
        self.checkpoint = checkpoint
        self._tf = T.Compose([T.Resize(self.short_side, max_size=self.max_side), T.ToTensor(),
                              T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        args = argparse.Namespace(
            lr_backbone=1e-5, dataset="vg", backbone="resnet50", dilation=False, position_embedding="sine",
            enc_layers=6, dec_layers=6, dim_feedforward=2048, hidden_dim=256, dropout=0.1, nheads=8,
            num_entities=100, num_triplets=200, pre_norm=False, aux_loss=False, device=str(self.device),
            set_cost_class=1, set_cost_bbox=5, set_cost_giou=2, set_iou_threshold=0.7, bbox_loss_coef=5,
            giou_loss_coef=2, rel_loss_coef=1, eos_coef=0.1, return_interm_layers=False)
        with isolated_repo_import(repo_path, ("models", "util", "datasets", "lib")):
            from models import build_model  # type: ignore
            import models.backbone as _bb  # type: ignore
            _bb.is_main_process = lambda: False   # evita baixar pesos ImageNet: o checkpoint os contém
            model, _, _ = build_model(args)
        ckpt = safe_torch_load(checkpoint, trust_checkpoint)
        model.load_state_dict(ckpt["model"])
        self.model = model.to(self.device).eval()

    def preprocess(self, image):
        return self._tf(image)

    def preprocess_fn(self):
        return self._tf

    @torch.inference_mode()
    def predict(self, batch: List[torch.Tensor]) -> List[SceneGraph]:
        out = self.model([x.to(self.device, non_blocking=True) for x in batch])
        sub = out["sub_logits"].softmax(-1)[..., 1:-1]
        obj = out["obj_logits"].softmax(-1)[..., 1:-1]
        rel = out["rel_logits"].softmax(-1)[..., 1:-1]
        ps, ls = sub.max(-1)
        po, lo = obj.max(-1)
        pr, lr = rel.max(-1)
        tri = ps * pr * po
        sb, ob = _cxcywh_to_xyxy(out["sub_boxes"]), _cxcywh_to_xyxy(out["obj_boxes"])
        graphs = []
        for b in range(tri.shape[0]):
            order = torch.argsort(tri[b], descending=True)[: self.topk]
            order = order[tri[b][order] >= self.min_triplet_score]
            g = lambda t: t[b][order].float().cpu().numpy()
            graphs.append(graph_from_triplets(
                ls[b][order].cpu().numpy(), g(ps), g(sb), lo[b][order].cpu().numpy(), g(po), g(ob),
                lr[b][order].cpu().numpy(), g(pr), iou_thr=self.merge_iou))
        return graphs

    def describe(self):
        return {**super().describe(), "paper": "Cong et al., RelTR, TPAMI 2023", "checkpoint": self.checkpoint,
                "topk": self.topk, "min_triplet_score": self.min_triplet_score, "short_side": self.short_side,
                "max_side": self.max_side, "merge_iou": self.merge_iou, "confidence": "sub x pred x obj"}
