"""Pix2Grp (Li et al., CVPR 2024): gerador de grafos de cena por geração de sequência, treinado no VG150.

Código e pesos oficiais: https://github.com/SHTUPLUS/Pix2Grp_CVPR2024 (checkpoint ``vg_sgg.pth``, hospedado no
Hugging Face, indicado no README do repositório). O repositório é um fork do LAVIS e exige ambiente próprio
(Python 3.8, PyTorch 2.0, ``transformers`` 4.29.2, ver ``requirements_pix2sgg.txt``).

Uso::

    sgg = Pix2GrpGenerator(repo_path="sgg_models/Pix2Grp_CVPR2024",
                           checkpoint="sgg_models/Pix2Grp_CVPR2024/ckpt/vg_sgg.pth", device="cuda")

A API reproduz a avaliação do repositório (``rel_det_vg_pgsg_eval.yaml``), exceto por ``max_len`` = 768 em vez de 1024
(27 segmentos de geração em vez de 36, ver ``decisoes-e-pendencias.md``):

* pré-processamento: redimensionamento para ``image_size`` x ``image_size``, ``ToTensor`` e normalização do BLIP;
* saída: ``BlipRelDetectionPGSG.generate`` devolve, por imagem, as entidades (rótulo e escore), os pares
  (sujeito, objeto) e, para cada par, o predicado e o escore dele, já ordenados pelo produto dos três escores;
* os escores são os do próprio modelo. No pós-processamento do repositório, o rótulo gerado recebe um reforço
  (``ent_ampl_scale`` = 5 nas entidades e ``rel_ampl_scale`` = 2 nos predicados), de modo que os escores não são
  probabilidades e o produto pode passar de 1. A ordem das arestas vale, e a escala deve ser alinhada à do RelTR
  (``sgal.graphs.align_to_reference``) antes de usar limiares fixos.

O checkpoint é carregado pelo próprio LAVIS (``torch.load``), sem a checagem de ``safe_torch_load``. Usar apenas o
arquivo oficial.

A geração amostra tokens (``use_nucleus_sampling``). A semente é fixada no início de cada lote, de modo que o
mesmo lote de imagens produz os mesmos grafos, mas o grafo de uma imagem depende das demais imagens do lote.
"""
from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np
import torch
import torchvision.transforms as T

from ..graphs import SceneGraph
from ..vocab import VG150_OBJECTS, VG150_PREDICATES
from .base import SceneGraphGenerator

_MEAN, _STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
_CATEGORIES = os.path.join("all_categories_dict", "vg", "vg_motif_anno", "categories_dict.json")


def graph_from_prediction(ent_labels, ent_scores, pairs, rel_labels, rel_scores, topk: int = 100) -> SceneGraph:
    """Converte a predição do Pix2Grp em ``SceneGraph``.

    ``pairs`` traz, por relação, o índice do sujeito e do objeto na lista de entidades, e a lista já vem ordenada pelo
    produto dos escores. Autolaços e relações repetidas (mesmo sujeito, objeto e predicado) são descartados, e ficam as
    ``topk`` primeiras. Só os nós que participam de relações são guardados.
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    rel_labels, rel_scores = np.asarray(rel_labels, dtype=np.int64), np.asarray(rel_scores, dtype=np.float32)
    keep = pairs[:, 0] != pairs[:, 1]
    pairs, rel_labels, rel_scores = pairs[keep], rel_labels[keep], rel_scores[keep]
    _, first = np.unique(np.column_stack([pairs, rel_labels]), axis=0, return_index=True)
    first = np.sort(first)[: int(topk)]
    if first.size == 0:
        return SceneGraph.empty()
    pairs, rel_labels, rel_scores = pairs[first], rel_labels[first], rel_scores[first]
    nodes, local = np.unique(pairs, return_inverse=True)
    local = local.reshape(-1, 2)
    ent_labels, ent_scores = np.asarray(ent_labels, dtype=np.int64), np.asarray(ent_scores, dtype=np.float32)
    g = SceneGraph(
        obj_labels=ent_labels[nodes].astype(np.int16), obj_scores=ent_scores[nodes],
        rel_subj=local[:, 0].astype(np.int16), rel_obj=local[:, 1].astype(np.int16), rel_pred=rel_labels.astype(np.int16),
        rel_s_score=ent_scores[pairs[:, 0]], rel_p_score=rel_scores, rel_o_score=ent_scores[pairs[:, 1]])
    g.validate()
    return g


_FP32_HEADS = ("ent_hs_input_proj", "position_embedding", "enc_input_proj", "pos_encoder", "pos_decoder",
               "bbox_embed", "conv_module")


def _fp32(x):
    """Converte para fp32 os tensores de ponto flutuante de listas, tuplas e dicionários aninhados."""
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, (list, tuple)):
        return type(x)(_fp32(i) for i in x)
    if isinstance(x, dict):
        return {k: _fp32(v) for k, v in x.items()}
    return x


class _Fp32Nms:
    """Mesmo módulo ``box_ops`` do repositório, com o NMS em fp32 (o kernel não existe em meia precisão)."""

    def __init__(self, ops):
        self._ops = ops

    def batched_nms(self, boxes, scores, *a, **k):
        return self._ops.batched_nms(boxes.float(), scores.float(), *a, **k)

    def __getattr__(self, name):
        return getattr(self._ops, name)


class _Preprocess:
    """Pré-processamento serializável (vai aos workers do DataLoader sem levar o modelo junto)."""

    def __init__(self, image_size: int):
        self.tf = T.Compose([T.Resize((image_size, image_size)), T.ToTensor(), T.Normalize(_MEAN, _STD)])

    def __call__(self, image):
        w, h = image.size                                  # o tamanho original acompanha o tensor
        return self.tf(image), (h, w)


class Pix2GrpGenerator(SceneGraphGenerator):
    name = "pix2grp"
    object_names = VG150_OBJECTS
    predicate_names = VG150_PREDICATES

    def __init__(self, repo_path: str, checkpoint: str, device: Optional[str] = None, topk: int = 100,
                 image_size: int = 384, max_len: int = 768, min_len: int = 768, seed: int = 0, half: bool = True):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.topk, self.image_size, self.max_len, self.min_len, self.seed = int(topk), int(image_size), int(max_len), int(min_len), int(seed)
        self.checkpoint = checkpoint
        self._prep = _Preprocess(self.image_size)
        repo = os.path.abspath(repo_path)
        if not os.path.isdir(repo):
            raise FileNotFoundError(f"repositório não encontrado: {repo}")
        if repo not in sys.path:
            sys.path.insert(0, repo)                      # o pacote ``lavis`` não colide com os de RelTR e EGTR
        from omegaconf import OmegaConf
        from lavis.common.registry import registry
        import lavis.models  # noqa: F401  registra os modelos
        cls = registry.get_model_class("blip_rel_detection_pgsg")
        cfg = OmegaConf.merge(OmegaConf.load(cls.default_config_path("base_vg")).model, OmegaConf.create({
            "finetuned": os.path.abspath(checkpoint), "cate_dict_url": os.path.join(repo, _CATEGORIES),
            "image_size": self.image_size, "max_txt_len": 512, "seg_len": 32, "num_coord_bin": 640,
            "top_k_ent_label_num": 1, "top_k_predicate_label_num": 3, "dump_pred": False,
            "sgcls_on": False, "predcls_on": False, "close_clser": False,
            "post_proc_cfg": {"ent_ampl_scale": 5.0, "rel_ampl_scale": 2.0}}))
        self.model = cls.from_config(cfg).to(self.device).eval()
        self.half = bool(half) and self.device.type == "cuda"
        if self.half:
            self._half_model()

    def _half_model(self) -> None:
        """Converte o modelo inteiro para fp16 (cerca de 40% mais rápido e 35% menos memória).

        Três pontos do repositório não aceitam meia precisão e ficam em fp32: a cabeça de regressão das caixas
        (``pos_adapter``), o NMS e o pós-processamento dos escores (amostragem com ``multinomial`` na CPU). A amostragem
        de tokens já é estocástica, então a diferença numérica não muda o método.
        """
        model = self.model.half()
        decoder = model.text_decoder
        for n in _FP32_HEADS:
            m = getattr(decoder, n, None)
            if isinstance(m, torch.nn.Module):
                m.float()
        generate, adapter, postprocess = decoder.generate_from_encoder, decoder.pos_adapter, model._postprocess

        def generate_fp32_scores(*a, **k):
            out = generate(*a, **k)
            out.scores = _fp32(out.scores)                    # os estados ocultos seguem em fp16 (voltam aos módulos fp16)
            return out

        decoder.generate_from_encoder = generate_fp32_scores
        decoder.pos_adapter = lambda *a, **k: adapter(*_fp32(a), **_fp32(k))
        model._postprocess = lambda *a, **k: postprocess(*_fp32(a), **_fp32(k))
        module = sys.modules[type(model).__module__]
        module.box_ops = _Fp32Nms(module.box_ops)

    def preprocess(self, image):
        return self._prep(image)

    def preprocess_fn(self):
        return self._prep

    @torch.no_grad()
    def predict(self, batch: List[tuple]) -> List[SceneGraph]:
        torch.manual_seed(self.seed)
        images = torch.stack([x for x, _ in batch]).to(self.device)
        if self.half:
            images = images.half()
        targets = [{"orig_size": torch.tensor(size), "image_id": i, "boxes": torch.zeros((0, 4)),
                    "det_labels": torch.zeros(0, dtype=torch.long), "rel_tripets": torch.zeros((0, 3), dtype=torch.long)}
                   for i, (_, size) in enumerate(batch)]            # o modelo exige o campo de alvos, que não é usado
        predictions, _, _ = self.model.generate({"image": images, "targets": targets}, use_nucleus_sampling=True,
                                                num_beams=1, max_length=self.max_len, min_length=self.min_len,
                                                repetition_penalty=1.5, num_captions=1)
        out = []
        for p in predictions:
            f = lambda k: p.get_field(k).cpu().numpy()
            out.append(graph_from_prediction(f("pred_labels"), f("pred_scores"), f("rel_pair_idxs"),
                                             f("pred_rel_label"), f("pred_rel_score"), self.topk))
        return out

    def describe(self):
        return {**super().describe(), "paper": "Li et al., From Pixels to Graphs, CVPR 2024", "checkpoint": self.checkpoint,
                "topk": self.topk, "image_size": self.image_size, "max_len": self.max_len, "min_len": self.min_len,
                "seed": self.seed, "half": self.half, "confidence": "sub x pred x obj (escores do modelo, com reforço do rótulo gerado)"}
