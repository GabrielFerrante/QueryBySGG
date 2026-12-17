"""Treino e avaliação dos modelos sobre a base rotulada em cada ciclo do aprendizado ativo.

A seleção continua sem modelo. Em cada ciclo, o modelo é treinado do zero, a partir dos pesos pré-treinados, com as
imagens rotuladas até aquele ciclo, e avaliado numa divisão de teste fixa, que não entra no pool.

* Classificação (NABirds, Dogs vs. Cats): ResNet-50 pré-treinada no ImageNet (pesos ``IMAGENET1K_V1`` do
  torchvision), com a última camada trocada. Receita usual de ajuste fino: SGD com momento 0,9, taxa 0,01,
  decaimento de pesos 1e-4, lote 64, 30 épocas com decaimento cosseno, recorte aleatório redimensionado de 224 e
  espelhamento horizontal. Teste com redimensionamento para 256 e recorte central de 224.
* Contrastivo (Visual Genome, GQA): CLIP ViT-B/16 da OpenAI (``openai/clip-vit-base-patch16``, pelo
  ``transformers``), com a perda contrastiva simétrica do próprio modelo. Receita usual de ajuste fino do CLIP:
  AdamW com taxa 1e-5, betas (0,9, 0,98), eps 1e-6, decaimento de pesos 0,1 fora de vieses e normalizações, lote 64,
  10 épocas, aquecimento linear de até 500 passos (no máximo 10% do total) e decaimento cosseno, temperatura
  aprendida e limitada a 100. Treino com recorte aleatório redimensionado de 224 (escala 0,9 a 1) e teste com
  redimensionamento e recorte central de 224, ambos bicúbicos.

Os dois usam precisão mista na GPU.

Métricas clássicas: acurácia, acurácia top-5, acurácia balanceada, precisão macro e F1 macro na classificação, e
Recall@1, 5 e 10 nos dois sentidos de recuperação (imagem para texto e texto para imagem), mais a média das seis,
no contrastivo.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .datasets import make_dataloader

CLIP_NAME = "openai/clip-vit-base-patch16"
CLIP_MAX_TOKENS = 77
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- texto do CLIP
def clip_caption(texts: Sequence[str], n_tokens: Callable[[str], int], max_items: int = 5, fallback: int = 4) -> str:
    """Concatena as ``max_items`` primeiras descrições se couberem em 77 tokens, senão as ``fallback`` primeiras.

    Se nem as ``fallback`` couberem, o tokenizador corta o texto em 77 tokens.
    """
    cap = ". ".join(texts[:max_items])
    return cap if n_tokens(cap) <= CLIP_MAX_TOKENS else ". ".join(texts[:fallback])


# ----------------------------------------------------------------------------- métricas
def classification_metrics(y: np.ndarray, logits: np.ndarray) -> Dict[str, float]:
    """Métricas clássicas de classificação. As médias macro usam só as classes presentes no teste."""
    y = np.asarray(y, dtype=np.int64)
    n_cls = logits.shape[1]
    pred = logits.argmax(1)
    cm = np.bincount(y * n_cls + pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls)
    tp, support, predicted = np.diag(cm).astype(np.float64), cm.sum(1), cm.sum(0)
    present = support > 0
    recall = tp[present] / support[present]
    precision = np.divide(tp, predicted, out=np.zeros(n_cls), where=predicted > 0)[present]
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(recall.size), where=precision + recall > 0)
    top5 = float((np.argsort(-logits, 1)[:, :5] == y[:, None]).any(1).mean()) if n_cls > 5 else float("nan")
    return {"accuracy": float(tp.sum() / y.size), "top5_accuracy": top5, "balanced_accuracy": float(recall.mean()),
            "macro_precision": float(precision.mean()), "macro_f1": float(f1.mean())}


def retrieval_metrics(img: torch.Tensor, txt: torch.Tensor) -> Dict[str, float]:
    """Recall@K de recuperação com um texto por imagem (o par correto é o da mesma linha). Empates contam a favor."""
    sim = img.float() @ txt.float().T
    diag = sim.diag()
    rank_i2t = (sim > diag[:, None]).sum(1)
    rank_t2i = (sim > diag[None, :]).sum(0)
    out = {}
    for k in (1, 5, 10):
        out[f"i2t_R@{k}"] = float((rank_i2t < k).float().mean())
        out[f"t2i_R@{k}"] = float((rank_t2i < k).float().mean())
    out["mean_recall"] = float(np.mean(list(out.values())))
    return out


# ----------------------------------------------------------------------------- utilidades
def _transforms(mean, std, clip: bool):
    from torchvision import transforms as T
    bic = T.InterpolationMode.BICUBIC
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if clip:
        return (T.Compose([T.RandomResizedCrop(224, scale=(0.9, 1.0), interpolation=bic)] + norm),
                T.Compose([T.Resize(224, interpolation=bic), T.CenterCrop(224)] + norm))
    return (T.Compose([T.RandomResizedCrop(224), T.RandomHorizontalFlip()] + norm),
            T.Compose([T.Resize(256), T.CenterCrop(224)] + norm))


def _amp(device: torch.device):
    return torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda")


def _feat(o) -> torch.Tensor:
    """Embedding do CLIP: tensor no ``transformers`` 4.x e ``pooler_output`` já projetado no 5.x."""
    return o if torch.is_tensor(o) else o.pooler_output


# ----------------------------------------------------------------------------- ResNet-50
def train_resnet50(dataset, train_idx: Sequence[int], test_idx: Sequence[int], n_classes: int, seed: int,
                   device: str = "cuda", epochs: int = 30, batch_size: int = 64, lr: float = 0.01,
                   num_workers: int = 4) -> Dict[str, float]:
    """Ajusta uma ResNet-50 nas imagens ``train_idx`` (posições do dataset) e avalia em ``test_idx``."""
    from torchvision.models import ResNet50_Weights, resnet50
    dev = torch.device(device)
    torch.manual_seed(seed)
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, n_classes)
    model.to(dev)
    tf_train, tf_test = _transforms(IMAGENET_MEAN, IMAGENET_STD, clip=False)
    labels = torch.as_tensor(np.asarray(dataset.labels), dtype=torch.long)
    loader = make_dataloader(dataset, train_idx, batch_size, num_workers, shuffle=True, image_transform=tf_train,
                             seed=seed, drop_last=len(train_idx) > batch_size)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader))
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for b in loader:
            x, y = b["image"].to(dev, non_blocking=True), labels[b["index"]].to(dev)
            with _amp(dev):
                loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
        print(f"  [resnet50] época {ep + 1}/{epochs}  perda {loss.item():.4f}", flush=True)
    train_s = time.perf_counter() - t0

    model.eval()
    logits, ys = [], []
    with torch.no_grad(), _amp(dev):
        for b in make_dataloader(dataset, test_idx, batch_size, num_workers, image_transform=tf_test):
            logits.append(model(b["image"].to(dev)).float().cpu())
            ys.append(labels[b["index"]])
    out = classification_metrics(torch.cat(ys).numpy(), torch.cat(logits).numpy())
    out["train_seconds"] = train_s
    return out


# ----------------------------------------------------------------------------- CLIP ViT-B/16
def _tokenize(tok, dataset, idx: Sequence[int]):
    n_tokens = lambda s: len(tok(s)["input_ids"])
    caps = [clip_caption(dataset.captions(int(i)), n_tokens) for i in idx]
    t = tok(caps, padding="max_length", truncation=True, max_length=CLIP_MAX_TOKENS, return_tensors="pt")
    return t["input_ids"], t["attention_mask"], {int(d): j for j, d in enumerate(idx)}


def _lr_lambda(total: int):
    warm = max(1, min(500, total // 10))
    return lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))


def train_clip(dataset, train_idx: Sequence[int], test_idx: Sequence[int], seed: int, device: str = "cuda",
               epochs: int = 10, batch_size: int = 64, lr: float = 1e-5, num_workers: int = 4) -> Dict[str, float]:
    """Ajusta o CLIP ViT-B/16 nos pares (imagem, texto) de ``train_idx`` e avalia a recuperação em ``test_idx``."""
    from transformers import CLIPModel, CLIPTokenizerFast
    dev = torch.device(device)
    torch.manual_seed(seed)
    tok = CLIPTokenizerFast.from_pretrained(CLIP_NAME)
    model = CLIPModel.from_pretrained(CLIP_NAME).to(dev)
    tf_train, tf_test = _transforms(CLIP_MEAN, CLIP_STD, clip=True)
    ids, mask, pos = _tokenize(tok, dataset, train_idx)
    loader = make_dataloader(dataset, train_idx, batch_size, num_workers, shuffle=True, image_transform=tf_train,
                             seed=seed, drop_last=len(train_idx) > batch_size)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]          # vieses, normalizações e temperatura
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=lr, betas=(0.9, 0.98), eps=1e-6)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(epochs * len(loader)))
    scaler = torch.amp.GradScaler(dev.type, enabled=dev.type == "cuda")
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        for b in loader:
            rows = torch.as_tensor([pos[int(i)] for i in b["index"]])
            with _amp(dev):
                loss = model(input_ids=ids[rows].to(dev), attention_mask=mask[rows].to(dev),
                             pixel_values=b["image"].to(dev, non_blocking=True), return_loss=True).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            with torch.no_grad():
                model.logit_scale.clamp_(0, math.log(100))
        print(f"  [clip] época {ep + 1}/{epochs}  perda {loss.item():.4f}", flush=True)
    train_s = time.perf_counter() - t0

    model.eval()
    ids, mask, pos = _tokenize(tok, dataset, test_idx)
    img, txt = [], []
    with torch.no_grad(), _amp(dev):
        for b in make_dataloader(dataset, test_idx, batch_size, num_workers, image_transform=tf_test):
            rows = torch.as_tensor([pos[int(i)] for i in b["index"]])
            img.append(F.normalize(_feat(model.get_image_features(pixel_values=b["image"].to(dev))).float(), dim=-1))
            txt.append(F.normalize(_feat(model.get_text_features(input_ids=ids[rows].to(dev),
                                                                 attention_mask=mask[rows].to(dev))).float(), dim=-1))
    out = retrieval_metrics(torch.cat(img), torch.cat(txt))
    out["train_seconds"] = train_s
    return out
