"""Argumentos e utilidades compartilhados pelos scripts."""
import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sgal.datasets import build_dataset  # noqa: E402
from sgal.subgraphs import SubgraphConfig  # noqa: E402


def add_dataset_args(p: argparse.ArgumentParser, required: bool = True):
    p.add_argument("--dataset", choices=["coco", "laion", "vg", "gqa", "nabirds", "catsdogs"], required=required)
    p.add_argument("--root", required=required, help="pasta raiz do dataset")
    p.add_argument("--coco-split", default="train2017")
    p.add_argument("--coco-ann-file", default=None, help="caminho do captions_*.json, se fora de <root>/annotations")
    p.add_argument("--coco-image-dir", default=None, help="pasta das imagens, se diferente de <root>/<split>")
    p.add_argument("--laion-manifest", default=None, help="csv/tsv/jsonl/parquet com caminho e legenda")
    p.add_argument("--laion-path-col", default=None)
    p.add_argument("--laion-caption-col", default=None)
    p.add_argument("--vg-relationships", default=None, help="ex.: relationships.json (grafo de referência)")
    p.add_argument("--vg-max-captions", type=int, default=None)
    p.add_argument("--gqa-questions", nargs="*", default=None,
                   help="arquivos de perguntas do GQA, relativos a --root, cujos pares pergunta e resposta viram o texto")


def dataset_from_args(a, transform=None):
    kw = {"transform": transform}
    if a.dataset == "coco":
        kw.update(split=a.coco_split, ann_file=a.coco_ann_file, image_dir=a.coco_image_dir)
    elif a.dataset == "laion":
        kw.update(manifest=a.laion_manifest, path_col=a.laion_path_col, caption_col=a.laion_caption_col)
    elif a.dataset == "vg":
        kw.update(relationships_file=a.vg_relationships, max_captions=a.vg_max_captions)
    elif a.dataset == "gqa":
        kw.update(questions_files=a.gqa_questions)
    return build_dataset(a.dataset, a.root, **kw)


def add_subgraph_args(p: argparse.ArgumentParser):
    p.add_argument("--tau-plus", type=float, default=0.80, help="limiar de g+ (padrão 0,80)")
    p.add_argument("--band-width", type=float, default=0.20, help="largura da faixa de g- abaixo de tau+ (padrão 0,20)")
    p.add_argument("--gminus-min", type=float, default=None,
                   help="ablação de faixa livre: limite inferior de g-, inclusivo (padrão: tau+ - largura)")
    p.add_argument("--gminus-max", type=float, default=None,
                   help="ablação de faixa livre: limite superior de g-, exclusivo, no máximo tau+ (padrão: tau+)")


def subgraph_cfg_from_args(a) -> SubgraphConfig:
    cfg = SubgraphConfig(tau_plus=a.tau_plus, band_width=a.band_width, gminus_min=a.gminus_min, gminus_max=a.gminus_max)
    cfg.validate()
    return cfg


DEFAULT_SGG_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")), "sgg_models")


def add_sgg_assets_args(p: argparse.ArgumentParser):
    p.add_argument("--sgg-dir", default=os.environ.get("SGAL_SGG_DIR", DEFAULT_SGG_DIR),
                   help="pasta dos repositórios e pesos de RelTR e EGTR (padrão: <projeto>/sgg_models)")
    p.add_argument("--no-sgg-check", action="store_true",
                   help="não verifica nem baixa os modelos de SGG (equivale a SGAL_SKIP_SGG_CHECK=1)")


def ensure_sgg_assets(a, required=(), skip=(), overrides=None, only=None):
    """Verifica a pasta dos modelos de SGG e, se faltar algo, clona o repositório e baixa os pesos.

    Com ``only``, apenas esses modelos são verificados. Modelos em ``skip`` não são verificados. ``overrides`` ({nome: {repo_path, weights_path}}) indica locais próprios, onde o que faltar é clonado ou baixado. Os modelos em ``required`` são obrigatórios e a falha interrompe o script. Os demais são verificados
    com a mesma rotina, mas uma falha vira apenas aviso (scripts que não usam SGG seguem funcionando).
    Devolve ``{nome: argumentos de load_sgg}``.
    """
    from sgal.sgg.assets import SGG_ASSETS, SGGAssetError, ensure_sgg
    if getattr(a, "no_sgg_check", False):
        os.environ["SGAL_SKIP_SGG_CHECK"] = "1"
    paths = {}
    # Sem ``only``, são verificados apenas RelTR e EGTR. Os demais modelos têm pesos de centenas de MB e só são
    # preparados por quem os usa (generate_graphs.py passa ``only``).
    for name in (SGG_ASSETS if only is not None else ("reltr", "egtr")):
        if name in skip or (only is not None and name not in only):
            continue
        try:
            paths.update(ensure_sgg([name], a.sgg_dir, overrides=overrides))
        except SGGAssetError as e:
            if name in required:
                raise SystemExit(f"erro ao preparar o modelo {name}: {e}")
            print(f"[aviso] modelo {name} indisponível ({e}). Seguindo, pois este script não o utiliza.")
    return paths
