"""Gera os grafos de cena de um dataset com RelTR, EGTR, Pix2Grp ou Graph R-CNN (etapa anterior ao aprendizado ativo).

Exemplos, um por combinação de dataset e gerador (``--device cuda`` é o padrão)::

    # COCO
    python scripts/generate_graphs.py --dataset coco --root G:/BASES/COCO --sgg reltr --repo RelTR --checkpoint ckpt/checkpoint0149.pth --out F:/GRAFOS/coco_reltr

    python scripts/generate_graphs.py --dataset coco --root G:/BASES/COCO --sgg egtr --repo egtr --checkpoint "ckpt/egtr-epoch=03-validation_loss=1.71.ckpt" --egtr-config ckpt/config_egtr.json --out F:/GRAFOS/coco_egtr --batch-size 2

    python scripts/generate_graphs.py --dataset coco --root G:/BASES/COCO --sgg pix2grp --repo Pix2Grp_CVPR2024 --checkpoint Pix2Grp_CVPR2024/ckpt/vg_sgg.pth --out F:/GRAFOS/coco_pix2grp --batch-size 6

    python scripts/generate_graphs.py --dataset coco --root G:/BASES/COCO --sgg graphrcnn --repo Graph-RCNN --checkpoint ckpt/sg_baseline_ckpt.pth --out F:/GRAFOS/coco_graphrcnn --batch-size 2

    # VG
    python scripts/generate_graphs.py --dataset vg --root G:/BASES/vg --sgg reltr --repo RelTR --checkpoint ckpt/checkpoint0149.pth --out F:/GRAFOS/vg_reltr

    python scripts/generate_graphs.py --dataset vg --root G:/BASES/vg --sgg egtr --repo egtr --checkpoint "ckpt/egtr-epoch=03-validation_loss=1.71.ckpt" --egtr-config ckpt/config_egtr.json --out F:/GRAFOS/vg_egtr --batch-size 2

    python scripts/generate_graphs.py --dataset vg --root G:/BASES/vg --sgg pix2grp --repo Pix2Grp_CVPR2024 --checkpoint Pix2Grp_CVPR2024/ckpt/vg_sgg.pth --out F:/GRAFOS/vg_pix2grp --batch-size 6

    python scripts/generate_graphs.py --dataset vg --root G:/BASES/vg --sgg graphrcnn --repo Graph-RCNN --checkpoint ckpt/sg_baseline_ckpt.pth --out F:/GRAFOS/vg_graphrcnn --batch-size 2

    # GQA
    python scripts/generate_graphs.py --dataset gqa --root G:/BASES/GQA --sgg reltr --repo RelTR --checkpoint ckpt/checkpoint0149.pth --out F:/GRAFOS/gqa_reltr

    python scripts/generate_graphs.py --dataset gqa --root G:/BASES/GQA --sgg egtr --repo egtr --checkpoint "ckpt/egtr-epoch=03-validation_loss=1.71.ckpt" --egtr-config ckpt/config_egtr.json --out F:/GRAFOS/gqa_egtr --batch-size 2

    python scripts/generate_graphs.py --dataset gqa --root G:/BASES/GQA --sgg pix2grp --repo Pix2Grp_CVPR2024 --checkpoint Pix2Grp_CVPR2024/ckpt/vg_sgg.pth --out F:/GRAFOS/gqa_pix2grp --batch-size 6

    python scripts/generate_graphs.py --dataset gqa --root G:/BASES/GQA --sgg graphrcnn --repo Graph-RCNN --checkpoint ckpt/sg_baseline_ckpt.pth --out F:/GRAFOS/gqa_graphrcnn --batch-size 2

    # LAION
    python scripts/generate_graphs.py --dataset laion --root G:/BASES/LAION50G/images --sgg reltr --repo RelTR --checkpoint ckpt/checkpoint0149.pth --out F:/GRAFOS/laion_reltr

    python scripts/generate_graphs.py --dataset laion --root G:/BASES/LAION50G/images --sgg egtr --repo egtr --checkpoint "ckpt/egtr-epoch=03-validation_loss=1.71.ckpt" --egtr-config ckpt/config_egtr.json --out F:/GRAFOS/laion_egtr --batch-size 2

    python scripts/generate_graphs.py --dataset laion --root G:/BASES/LAION50G/images --sgg pix2grp --repo Pix2Grp_CVPR2024 --checkpoint Pix2Grp_CVPR2024/ckpt/vg_sgg.pth --out F:/GRAFOS/laion_pix2grp --batch-size 6

    python scripts/generate_graphs.py --dataset laion --root G:/BASES/LAION50G/images --sgg graphrcnn --repo Graph-RCNN --checkpoint ckpt/sg_baseline_ckpt.pth --out F:/GRAFOS/laion_graphrcnn --batch-size 2

O Graph R-CNN (ECCV 2018, variante sg_baseline) usa os pesos ``sg_baseline_ckpt.pth`` fornecidos pelo usuário, sem download
automático. Exige ``pip install yacs easydict`` e roda no Python e PyTorch atuais por meio de substitutos injetados em
``sgal/sgg/graphrcnn.py``, sem alterar o repositório. Com ``--batch-size 2`` usa cerca de 5 GB e leva cerca de 1 s por
imagem (RTX 3060). As probabilidades são baixas (não estão na escala do RelTR), e a seleção usa as confianças alinhadas.

O Pix2Grp (CVPR 2024) é o terceiro gerador. O repositório é um fork do LAVIS e exige ambiente próprio (Python 3.8,
PyTorch 2.0 e ``transformers`` 4.29.2, ver ``Pix2Grp_CVPR2024/requirements_pix2sgg.txt``), que é o ``egtr-eval`` neste computador, com os pacotes do ``sgal``. Os
pesos ``vg_sgg.pth`` (cerca de 920 MB) são baixados do Hugging Face se faltarem. A geração amostra tokens, e ``--seed``
fixa a semente de cada lote. Os escores do modelo não são probabilidades (ver ``sgal/sgg/pix2grp.py``), então a seleção
e a análise usam as confianças alinhadas à escala do RelTR.

Para o LAION, ``--root`` é a pasta de imagens no formato do ``img2dataset`` (``<passo>/<lote>/<chave>.jpg`` com a legenda
em ``<chave>.json``). Sem manifesto, todas as imagens abaixo da raiz são listadas, o que demora em pastas grandes. Para
usar um manifesto, acrescentar ``--laion-manifest <arquivo>``, e para uma amostra reprodutível, ``--subset-size N``.

Para o GQA, ``--root`` deve conter ``images/images/*.jpg`` (ou ``images/*.jpg``). O dataset não tem legendas, e só as
imagens são usadas na geração. Para testar antes de rodar as 148.854 imagens, acrescentar ``--subset-size 500``.

Para o VG, ``--root`` deve conter ``VG_100K/``, ``VG_100K_2/`` e ``region_descriptions.json``. Na geração dos grafos o
grafo de referência não é usado. Ele só é lido no aprendizado ativo, com ``--vg-relationships scene_graphs.json``.

Se a pasta dos modelos (``--sgg-dir``, padrão ``<projeto>/sgg_models``) não existir ou estiver incompleta,
o repositório é clonado e os pesos são baixados antes da execução. ``--repo``, ``--checkpoint`` e ``--artifact``
permitem usar caminhos próprios. No EGTR, ``--checkpoint`` aceita o arquivo ``.ckpt`` direto, com o ``config.json``
do treinamento em ``--egtr-config`` (padrão: ``config_egtr.json`` ou ``config.json`` ao lado do checkpoint), sem
precisar da pasta de artefato. Pesos indicados por arquivo não são baixados automaticamente.

Se ``--repo``, ``--checkpoint`` ou ``--artifact`` apontarem para locais inexistentes, o repositório é clonado
e os pesos são baixados exatamente nesses locais.

O modelo e a inferência rodam na GPU (``--device cuda``, padrão), e o script para com erro se a GPU não estiver
disponível. Só o carregamento e o redimensionamento das imagens ficam na CPU, nos workers do DataLoader. O EGTR usa a
atenção deformável em PyTorch (o kernel CUDA do repositório não é compilado, e a mensagem "it is running on cpu!"
é do código deles e não significa CPU). Em uma GPU de 8 GB, ``--batch-size 2`` é o mais rápido (cerca de 0,3 s por
imagem e 3 GB). Com 4 ou mais, a memória estoura e passa a usar a RAM do sistema, o que torna tudo bem mais lento.

O processo é retomável: repetir o mesmo comando continua do último shard gravado.
"""
import argparse

import _common as C
from sgal.generation import generate_scene_graphs, subsample_indices
from sgal.sgg import load_sgg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_dataset_args(p)
    p.add_argument("--sgg", choices=["reltr", "egtr", "pix2grp", "graphrcnn"], required=True)
    p.add_argument("--repo", help="pasta do repositório do SGG (padrão: a pasta gerenciada em --sgg-dir)")
    p.add_argument("--checkpoint", help="RelTR: checkpoint0149.pth. EGTR: arquivo .ckpt (usa --egtr-config). "
                                        "Pix2Grp: vg_sgg.pth. Graph R-CNN: sg_baseline_ckpt.pth. Padrão: o baixado em --sgg-dir")
    p.add_argument("--artifact", help="EGTR: pasta com config.json e checkpoints/epoch=*.ckpt (padrão: a baixada)")
    p.add_argument("--egtr-config", help="EGTR com --checkpoint: config.json do treinamento (padrão: ao lado do checkpoint)")
    C.add_sgg_assets_args(p)
    p.add_argument("--trust-checkpoint", action="store_true", help="permite pickle completo no checkpoint (confie na origem)")
    p.add_argument("--topk", type=int, default=100, help="arestas mantidas por imagem")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda", help="dispositivo do SGG (padrão: cuda). Use cpu apenas para testes")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--shard-size", type=int, default=2048)
    p.add_argument("--subset-size", type=int, default=None, help="usa um subconjunto aleatório reprodutível")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--show-layers", choices=["summary", "full", "none"], default="summary",
                   help="mostra as camadas do modelo antes de gerar: tabela resumida (padrão), repr completo ou nada")
    p.add_argument("--layers-depth", type=int, default=2, help="níveis da tabela resumida (padrão 2)")
    a = p.parse_args()
    if str(a.device).startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            p.error("--device cuda solicitado, mas o PyTorch não encontrou GPU (torch.cuda.is_available() é falso). "
                    "Verifique o driver e a versão do PyTorch com CUDA, ou use --device cpu.")

    ds = C.dataset_from_args(a)                                  # transform=None: o SGG faz o pré-processamento
    weights = a.checkpoint if (a.sgg != "egtr" or a.checkpoint) else a.artifact
    ov = {a.sgg: {"repo_path": a.repo, "weights_path": weights}} if (a.repo or weights) else None
    # Caminhos próprios (--repo, --checkpoint, --artifact) também são completados: o que faltar neles é clonado ou
    # baixado exatamente ali. Sem eles, vale a pasta gerenciada em --sgg-dir.
    managed = C.ensure_sgg_assets(a, required=(a.sgg,), overrides=ov, only=(a.sgg,))
    m = managed.get(a.sgg)
    if not m:
        p.error(f"modelo {a.sgg} indisponível em {a.sgg_dir}")
    repo = m["repo_path"]
    if a.sgg == "reltr":
        sgg = load_sgg("reltr", repo_path=repo, checkpoint=m["checkpoint"], device=a.device,
                       topk=a.topk, trust_checkpoint=a.trust_checkpoint)
    elif a.sgg == "graphrcnn":
        sgg = load_sgg("graphrcnn", repo_path=repo, checkpoint=m["checkpoint"], device=a.device, topk=a.topk)
    elif a.sgg == "pix2grp":
        sgg = load_sgg("pix2grp", repo_path=repo, checkpoint=m["checkpoint"], device=a.device, topk=a.topk,
                       seed=a.seed)
    elif "checkpoint" in m:                                      # EGTR por arquivo .ckpt + config
        sgg = load_sgg("egtr", repo_path=repo, checkpoint=m["checkpoint"], config_path=a.egtr_config, device=a.device,
                       topk=a.topk, trust_checkpoint=a.trust_checkpoint)
    else:
        sgg = load_sgg("egtr", repo_path=repo, artifact_path=m["artifact_path"], device=a.device,
                       topk=a.topk, trust_checkpoint=a.trust_checkpoint)
    if a.show_layers != "none":
        from sgal.sgg.base import model_summary
        print(f"\n== Camadas do modelo {a.sgg} (dispositivo: {a.device}) ==")
        print(model_summary(sgg.model, a.layers_depth) if a.show_layers == "summary" else sgg.model)
        print()
    idx = subsample_indices(len(ds), a.subset_size, a.seed) if a.subset_size else None
    store = generate_scene_graphs(ds, sgg, a.out, indices=idx, batch_size=a.batch_size, num_workers=a.num_workers,
                                  shard_size=a.shard_size, overwrite=a.overwrite)
    print(store)


if __name__ == "__main__":
    main()
