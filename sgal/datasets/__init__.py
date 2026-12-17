import inspect
from typing import Dict, Optional, Tuple

from .base import (ImageCaptionDataset, IndexedView, collate_image_captions, make_dataloader,
                   make_pool_dataloader)
from .catsdogs import CatsVsDogs
from .coco import CocoCaptions
from .gqa import GQAImages
from .laion import LaionSubset
from .nabirds import NABirds
from .visual_genome import VisualGenomeCaptions

DATASETS = {"coco": CocoCaptions, "laion": LaionSubset, "vg": VisualGenomeCaptions, "gqa": GQAImages,
            "nabirds": NABirds, "catsdogs": CatsVsDogs}


def build_dataset(name: str, root: str, **kwargs) -> ImageCaptionDataset:
    """Cria um dataset pelo nome ('coco', 'laion', 'vg', 'gqa', 'nabirds' ou 'catsdogs')."""
    try:
        return DATASETS[name.lower()](root, **kwargs)
    except KeyError:
        raise ValueError(f"dataset desconhecido: {name!r}. Opções: {list(DATASETS)}") from None


_INT_OPTS = ("max_images", "max_captions")


def build_dataset_from_spec(spec: str, defaults: Optional[Dict[str, dict]] = None) -> Tuple[str, ImageCaptionDataset]:
    """Cria um dataset a partir de um texto de linha de comando e devolve ``(rótulo, dataset)``.

    Formato: ``rótulo=tipo,raiz[,chave=valor,...]``, por exemplo::

        coco_train=coco,G:/BASES/COCO,split=train2017
        coco_val=coco,G:/BASES/COCO,split=val2017
        vg=vg,G:/BASES/VG,max_captions=10
        laion=laion,G:/BASES/LAION,manifest=meta.parquet

    O rótulo identifica os arquivos de saída e permite usar o mesmo tipo mais de uma vez. As chaves são
    argumentos do construtor do dataset (``split``, ``ann_file``, ``image_dir``, ``manifest``,
    ``path_col``, ``caption_col``, ``relationships_file``, ``max_captions``, ``max_images`` etc.).
    Forma curta, ainda aceita: ``tipo=raiz``, com o rótulo igual ao tipo. ``defaults`` fornece opções por
    tipo, sobrepostas pelas do próprio texto. Vírgulas não são permitidas dentro dos caminhos.
    """
    if "=" not in spec:
        raise ValueError(f"especificação inválida {spec!r}: esperado rótulo=tipo,raiz[,chave=valor]")
    label, rest = spec.split("=", 1)
    parts = rest.split(",")
    if len(parts) >= 2 and parts[0].lower() in DATASETS:
        kind, root, opts_txt = parts[0].lower(), parts[1], parts[2:]
    else:                                                   # forma curta: tipo=raiz
        kind, root, opts_txt = label.lower(), rest, []
        if kind not in DATASETS:
            raise ValueError(f"tipo desconhecido em {spec!r}. Opções: {list(DATASETS)}")
    allowed = set(inspect.signature(DATASETS[kind].__init__).parameters) - {"self", "root", "transform"}
    opts = {k: v for k, v in (defaults or {}).get(kind, {}).items() if v is not None}
    for o in opts_txt:
        if "=" not in o:
            raise ValueError(f"opção inválida {o!r} em {spec!r}: esperado chave=valor")
        k, v = o.split("=", 1)
        if k not in allowed:
            raise ValueError(f"opção {k!r} inexistente para {kind!r}. Válidas: {sorted(allowed)}")
        opts[k] = int(v) if k in _INT_OPTS else v
    return label, build_dataset(kind, root, **opts)
