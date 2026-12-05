"""EGTR (Im et al., CVPR 2024): grafo extraído da autoatenção do decodificador do DETR.

Código e pesos oficiais: https://github.com/naver-ai/egtr (o README indica os links dos
checkpoints do Visual Genome). O diretório ``artifact_path`` deve conter ``config.json`` e
``checkpoints/epoch=*.ckpt``, como na avaliação oficial (``evaluate_egtr.py``).

Alternativamente, o modelo pode ser carregado por arquivos soltos: ``checkpoint`` (o ``.ckpt``) e
``config_path`` (o ``config.json`` do treinamento). Se ``config_path`` for omitido, é procurado
``config_egtr.json`` ou ``config.json`` na pasta do checkpoint.

Uso::

    sgg = EGTRGenerator(repo_path="sgg_models/egtr", artifact_path="sgg_models/artifacts/egtr_vg", device="cuda")
    sgg = EGTRGenerator(repo_path="egtr", checkpoint="ckpt/egtr-epoch=03-validation_loss=1.71.ckpt",
                        config_path="ckpt/config_egtr.json", device="cuda")

Dependências do repositório (não do ``sgal``): ``transformers==4.18.0`` (versão fixada por eles),
``timm``, ``pytorch-lightning`` e o kernel de atenção deformável. O extrator de características de
``SenseTime/deformable-detr`` requer acesso ao Hugging Face Hub (apenas o arquivo de configuração).

A pontuação segue ``evaluate_batch`` do repositório:

* escore do objeto: máximo do softmax sobre as 150 classes (sem a classe "sem objeto");
* escore do predicado: ``pred_rel * pred_connectivity``;
* escore da tripleta: escore(sujeito) x escore(objeto) x escore(predicado), sem autolaços.

Com ``single_pred_per_pair=True`` (padrão, como na avaliação "graph constraint"), cada par
(sujeito, objeto) mantém apenas o melhor predicado. Os nós são as consultas de objeto do
detector, de modo que o grafo já tem identidade de nós compartilhada.
"""
from __future__ import annotations

import os
from glob import glob
from typing import List, Optional, Sequence

import numpy as np
import torch

from ..graphs import SceneGraph
from ..vocab import VG150_OBJECTS, VG150_PREDICATES
from .base import SceneGraphGenerator, isolated_repo_import, safe_torch_load


def _find_config(checkpoint: str) -> str:
    """Procura o config do treinamento na pasta do checkpoint."""
    folder = os.path.dirname(os.path.abspath(checkpoint))
    for name in ("config_egtr.json", "config.json"):
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    raise FileNotFoundError(f"config do EGTR não encontrado em {folder} (esperado config_egtr.json ou config.json). "
                            f"Indique-o com config_path.")


def _use_pytorch_deformable_attention(mod) -> bool:
    """Evita o aviso repetido "it is running on cpu!" quando o kernel CUDA do repositório não está compilado.

    Sem o kernel, ``MultiScaleDeformableAttentionFunction.apply`` falha em cada camada e o repositório captura a
    exceção, imprime a mensagem e chama ``ms_deform_attn_core_pytorch``. Aqui essa mesma chamada é feita
    diretamente, com o mesmo resultado, sem a exceção e sem a mensagem. Os tensores continuam no dispositivo do
    modelo (GPU). Se o kernel existir, nada é alterado. O código do repositório não é modificado em disco.
    """
    if getattr(mod, "MultiScaleDeformableAttention", None) is not None:
        return False
    core = mod.ms_deform_attn_core_pytorch

    class _PurePytorchFunction:
        @staticmethod
        def apply(value, spatial_shapes, level_start_index, sampling_locations, attention_weights, im2col_step):
            return core(value, spatial_shapes, sampling_locations, attention_weights)

    mod.MultiScaleDeformableAttentionFunction = _PurePytorchFunction
    return True


def _build_feature_extractor(repo_path: str, architecture: str, min_size: int, max_size: int):
    with isolated_repo_import(repo_path, ("model", "util", "lib", "data")):
        from model.deformable_detr import DeformableDetrFeatureExtractor  # type: ignore
        return DeformableDetrFeatureExtractor.from_pretrained(architecture, size=min_size, max_size=max_size)


class _FeatureExtractorPre:
    """Pré-processamento serializável para os workers do DataLoader.

    O extrator de características é uma classe do repositório do EGTR, cujos módulos são removidos de
    ``sys.modules`` ao fim de ``isolated_repo_import``. Por isso o objeto não é serializado: apenas os parâmetros
    seguem para o worker (``spawn`` no Windows), que reconstrói o extrator na primeira chamada.
    """

    def __init__(self, fe, repo_path: str, architecture: str, min_size: int, max_size: int):
        self.fe = fe
        self.args = (os.path.abspath(repo_path), architecture, int(min_size), int(max_size))

    def __getstate__(self):
        return {"args": self.args}

    def __setstate__(self, state):
        self.args, self.fe = state["args"], None

    def __call__(self, image):
        if self.fe is None:
            self.fe = _build_feature_extractor(*self.args)
        return self.fe(images=image, return_tensors="pt")["pixel_values"][0]


class EGTRGenerator(SceneGraphGenerator):
    name = "egtr"

    def __init__(self, repo_path: str, artifact_path: Optional[str] = None, architecture: str = "SenseTime/deformable-detr",
                 min_size: int = 800, max_size: int = 1333, device: Optional[str] = None, topk: int = 100,
                 single_pred_per_pair: bool = True, trust_checkpoint: bool = False,
                 object_names: Optional[Sequence[str]] = None, predicate_names: Optional[Sequence[str]] = None,
                 checkpoint: Optional[str] = None, config_path: Optional[str] = None):
        if artifact_path is None and checkpoint is None:
            raise ValueError("informe artifact_path ou checkpoint (arquivo .ckpt)")
        if checkpoint is not None and not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"checkpoint do EGTR não encontrado: {checkpoint}")
        cfg_file = (config_path or _find_config(checkpoint)) if checkpoint is not None else None   # arquivos soltos têm prioridade
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.object_names = list(object_names or VG150_OBJECTS)
        self.predicate_names = list(predicate_names or VG150_PREDICATES)
        self.topk, self.single, self.artifact_path = int(topk), bool(single_pred_per_pair), artifact_path
        self.config_path = cfg_file
        self.architecture, self.min_size, self.max_size = architecture, int(min_size), int(max_size)
        with isolated_repo_import(repo_path, ("model", "util", "lib", "data")):
            from model.deformable_detr import DeformableDetrConfig, DeformableDetrFeatureExtractor  # type: ignore
            from model.egtr import DetrForSceneGraphGeneration  # type: ignore
            import model.deformable_detr as _dd  # type: ignore
            _use_pytorch_deformable_attention(_dd)
            self.fe = DeformableDetrFeatureExtractor.from_pretrained(
                architecture, size=self.min_size, max_size=self.max_size)
            self.repo_path = repo_path
            config = (DeformableDetrConfig.from_json_file(cfg_file) if cfg_file
                      else DeformableDetrConfig.from_pretrained(artifact_path))
            # Os pesos vêm integralmente do checkpoint do EGTR (carga estrita abaixo). Por isso o modelo é criado só
            # a partir do config, sem os pesos genéricos do Deformable DETR, que seriam descartados e geram um
            # relatório de camadas "MISSING" sem significado.
            config.use_pretrained_backbone = False
            model = DetrForSceneGraphGeneration(config)
        if checkpoint is not None:
            self.ckpt_path = checkpoint
        else:
            ckpts = sorted(glob(f"{artifact_path}/checkpoints/epoch=*.ckpt"),
                           key=lambda x: int(x.split("epoch=")[1].split("-")[0]))
            if not ckpts:
                raise FileNotFoundError(f"nenhum checkpoint 'epoch=*.ckpt' em {artifact_path}/checkpoints")
            self.ckpt_path = ckpts[-1]
        state = safe_torch_load(self.ckpt_path, trust_checkpoint)["state_dict"]
        state = {(k[len("model."):] if k.startswith("model.") else k): v for k, v in state.items()}
        model.load_state_dict(state)
        self.model = model.to(self.device).eval()

    def preprocess(self, image):
        return self.fe(images=image, return_tensors="pt")["pixel_values"][0]

    def preprocess_fn(self):
        return _FeatureExtractorPre(self.fe, self.repo_path, self.architecture, self.min_size, self.max_size)

    def _pad(self, batch: List[torch.Tensor]):
        """Empilha as imagens com máscara de pixels (zeros embaixo e à direita, máscara 1 nos pixels válidos).

        ``transformers`` 4.x oferece ``pad_and_create_pixel_mask``. Na 5.x esse método não existe e ``pad`` tem
        outra função, então o preenchimento é feito aqui, com o mesmo resultado.
        """
        if hasattr(self.fe, "pad_and_create_pixel_mask"):
            return self.fe.pad_and_create_pixel_mask(batch, return_tensors="pt")
        h, w = max(x.shape[-2] for x in batch), max(x.shape[-1] for x in batch)
        px = batch[0].new_zeros(len(batch), batch[0].shape[0], h, w)
        mask = torch.zeros(len(batch), h, w, dtype=torch.long)
        for i, x in enumerate(batch):
            px[i, :, :x.shape[-2], :x.shape[-1]] = x
            mask[i, :x.shape[-2], :x.shape[-1]] = 1
        return {"pixel_values": px, "pixel_mask": mask}

    @torch.inference_mode()
    def predict(self, batch: List[torch.Tensor]) -> List[SceneGraph]:
        enc = self._pad(list(batch))
        out = self.model(pixel_values=enc["pixel_values"].to(self.device),
                         pixel_mask=enc["pixel_mask"].to(self.device),
                         output_attentions=False, output_attention_states=True, output_hidden_states=True)
        n_lab = len(self.object_names)
        graphs = []
        for j in range(enc["pixel_values"].shape[0]):
            obj_sc, cls = out["logits"][j].softmax(-1)[:, :n_lab].max(-1)           # (Q,)
            q = obj_sc.shape[0]
            rel = torch.clamp(out["pred_rel"][j], 0.0, 1.0)                          # (Q,Q,P)
            if out.get("pred_connectivity", None) is not None:
                rel = rel * torch.clamp(out["pred_connectivity"][j], 0.0, 1.0)
            pair = torch.outer(obj_sc, obj_sc)
            pair[torch.arange(q), torch.arange(q)] = 0.0                              # sem autolaços
            if self.single:
                p_sc, p_id = rel.max(-1)                                              # (Q,Q)
                trip = (p_sc * pair).flatten()
                top = torch.topk(trip, min(self.topk, trip.numel())).indices
                s_q, o_q = top // q, top % q
                pred, p_score = p_id[s_q, o_q], p_sc[s_q, o_q]
            else:
                trip = (rel * pair.unsqueeze(-1)).flatten()
                top = torch.topk(trip, min(self.topk, trip.numel())).indices
                p_n = rel.shape[-1]
                s_q, o_q, pred = top // (q * p_n), (top // p_n) % q, top % p_n
                p_score = rel[s_q, o_q, pred]
            keep = trip[top] > 0
            s_q, o_q, pred, p_score = s_q[keep], o_q[keep], pred[keep], p_score[keep]
            if s_q.numel() == 0:
                graphs.append(SceneGraph.empty())
                continue
            s_np, o_np = s_q.cpu().numpy(), o_q.cpu().numpy()
            nodes, inv = np.unique(np.concatenate([s_np, o_np]), return_inverse=True)
            k = s_np.shape[0]
            graphs.append(SceneGraph(
                obj_labels=cls.cpu().numpy()[nodes].astype(np.int16),
                obj_scores=obj_sc.cpu().numpy()[nodes].astype(np.float32),
                rel_subj=inv[:k].astype(np.int16), rel_obj=inv[k:].astype(np.int16),
                rel_pred=pred.cpu().numpy().astype(np.int16),
                rel_s_score=obj_sc[s_q].cpu().numpy().astype(np.float32),
                rel_p_score=p_score.cpu().numpy().astype(np.float32),
                rel_o_score=obj_sc[o_q].cpu().numpy().astype(np.float32)))
        return graphs

    def describe(self):
        return {**super().describe(), "paper": "Im et al., EGTR, CVPR 2024", "artifact_path": self.artifact_path,
                "config_path": self.config_path, "checkpoint": self.ckpt_path, "architecture": self.architecture, "topk": self.topk,
                "single_pred_per_pair": self.single, "min_size": self.min_size, "max_size": self.max_size,
                "confidence": "obj x obj x (pred_rel * connectivity)"}
