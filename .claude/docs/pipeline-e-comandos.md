# Pipeline e comandos

Todos os scripts ficam em `scripts/` e funcionam a partir da raiz do repositório. Em caminhos do Windows, usar barras normais (`G:/BASES/COCO`) e evitar barra invertida final antes de aspas.

## Instalação

```
pip install -e .            # numpy, torch, torchvision, Pillow
pip install matplotlib gdown
pip install pandas pyarrow ijson   # opcionais (parquet do LAION e JSON grandes do VG)
```

`git` deve estar no PATH. RelTR exige `scipy`. EGTR exige `transformers==4.18.0`, `timm==0.5.4`, `pytorch-lightning==1.6.4` e `pycocotools`. Por conflito de versões, usar ambientes separados para a geração dos grafos com cada modelo.

## 1. Geração dos grafos

```
python scripts/generate_graphs.py --dataset coco --root "G:/BASES/COCO" --sgg reltr --out graphs/coco_reltr --device cuda
python scripts/generate_graphs.py --dataset vg --root "G:/BASES/VG" --sgg egtr --out graphs/vg_egtr --subset-size 20000
python scripts/generate_graphs.py --dataset gqa --root "G:/BASES/GQA" --sgg reltr --out graphs/gqa_reltr --device cuda
```

GQA: a pasta deve conter `images/images/*.jpg` (ou `images/*.jpg`). O dataset não tem legendas, então serve à geração e à análise dos grafos, e `--save-labels` no aprendizado ativo gravaria legendas vazias. Para um teste rápido, acrescentar `--subset-size 500` e `--out graphs/gqa_reltr_teste`.

Parâmetros relevantes: `--topk` (100, máximo 200 no RelTR), `--batch-size` (8), `--num-workers` (4), `--shard-size` (2048), `--subset-size`, `--seed`, `--overwrite`, `--device`.

Os parâmetros `--tau-plus`, `--band-width`, `--gminus-min` e `--gminus-max` **não** existem aqui. Os limiares só entram na análise e na seleção.

Arquivos do COCO fora do padrão: `--coco-ann-file` e `--coco-image-dir`. LAION: `--laion-manifest`, `--laion-path-col`, `--laion-caption-col`. VG: `--vg-relationships`, `--vg-max-captions`. A pasta do VG deve conter `VG_100K/`, `VG_100K_2/` e `region_descriptions.json` (legendas). Para o grafo de referência, `--vg-relationships scene_graphs.json` (ou `relationships.json`), com rótulos do VG original e não restritos ao VG150. A primeira leitura gera um cache em `<root>/.sgal_cache` e, sem `ijson`, usa cerca de 5 GB de RAM.

## Pasta dos modelos de SGG

Todos os scripts verificam `sgg_models/` (ou `--sgg-dir`, ou a variável `SGAL_SGG_DIR`). O que faltar é obtido:

```
sgg_models/RelTR/                          repositório yrcong/RelTR (git clone)
sgg_models/RelTR/ckpt/checkpoint0149.pth   pesos (Google Drive, gdown)
sgg_models/egtr/                           repositório naver-ai/egtr
sgg_models/artifacts/egtr_vg/              config.json e checkpoints/epoch=*.ckpt
```

- Em `generate_graphs.py`, `--repo`, `--checkpoint` (RelTR) e `--artifact` (EGTR) aceitam locais próprios. O que faltar neles é clonado ou baixado exatamente ali (caminhos relativos valem a partir da pasta atual). Apenas o modelo de `--sgg` é preparado.
- Nos demais scripts, falha na preparação gera apenas aviso. `--no-sgg-check` ou `SGAL_SKIP_SGG_CHECK=1` desativa a verificação.
- Nada é apagado. Uma pasta incompleta e não vazia gera erro.

## 2. Análise das distribuições

```
python scripts/analyze_distributions.py --graphs graphs/coco_reltr graphs/vg_egtr --out analysis \
    --tau-plus 0.8 --band-width 0.2 \
    --dataset-stats coco_train=coco,G:/BASES/COCO,split=train2017 vg=vg,G:/BASES/VG
```

- Saídas: relatório JSON e PNGs por par (dataset, SGG), `comparison.txt`, `confidence_cdf.png`, e por dataset um JSON mais `datasets_comparison.txt` e `.csv`.
- `--dataset-stats` recebe `rótulo=tipo,raiz[,chave=valor]`. Por padrão todo o dataset é lido, e `--max-images N` limita a uma amostra.
- Consultar este relatório **antes** de fixar `tau_plus` e `band_width`. A confiança tripla pode tornar `conf >= 0,80` rara.
- Os geradores de SGG têm escalas de confiança diferentes (o escore de predicado do EGTR é muito menor que o do RelTR), e com `tau_plus = 0,80` o EGTR fica sem imagens elegíveis. Para comparar os geradores na mesma escala, `--align-to reltr` leva as confianças dos demais geradores à distribuição do RelTR do mesmo dataset por mapeamento de quantis. É o padrão (`--align-to ""` desliga), não altera os grafos do RelTR, preserva a ordem das arestas, não altera os shards e os relatórios registram `aligned_to`. O mapeamento é ajustado com as `--align-topk` (padrão 50) melhores arestas de cada imagem, para que a diferença no número de arestas mantidas (100 no EGTR e cerca de 75 no RelTR) não infle as confianças. Só os limiares na faixa alta de confiança (acima de 0,4) têm o mesmo significado nos dois geradores. Exige exatamente um conjunto do gerador de referência por dataset em `--graphs`. Exemplo: `--graphs F:/GRAFOS/coco_reltr F:/GRAFOS/coco_egtr F:/GRAFOS/vg_reltr F:/GRAFOS/vg_egtr --align-to reltr --no-sgg-check`. A seleção usa o mesmo alinhamento (ver a seção 3).
- `--no-sgg-check` evita clonar os repositórios e baixar os pesos de RelTR e EGTR, que este script não utiliza.

## 3. Ciclos de seleção

```
python scripts/run_experiment.py --graphs graphs/coco_reltr --out runs/coco_reltr \
    --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 \
    --tau-plus 0.8 --band-width 0.2 \
    --dataset coco --root "G:/BASES/COCO" --save-labels
```

- A seleção usa as confianças na escala do RelTR. Com grafos de outro gerador, `--align-ref` é obrigatório e recebe os grafos do RelTR do mesmo dataset: `--graphs F:/GRAFOS/coco_egtr --align-ref F:/GRAFOS/coco_reltr --out runs/coco_egtr`. Com grafos do RelTR, não é necessário.
- Sem `--dataset`, o oráculo não é consultado e o registro guarda apenas índices.
- `--include` seleciona variantes (a lista está em `metodo.md`).
- Faixa livre de g- (ablação), com limite inferior inclusivo e superior exclusivo: `--gminus-min 0.2 --gminus-max 0.4`. Usar uma pasta `--out` própria.
- Usar os mesmos limiares na análise e na execução.
- Saídas: `metrics.csv`, `ledger_<variante>_seed<s>.json`, `config.json`.

## 4. Gráficos

```
python scripts/plot_results.py --runs runs/coco_reltr --out figs/coco_reltr --title "COCO, RelTR" --formats png pdf
```

Gera uma figura por métrica, o painel, a diferença de cobertura para o aleatório, a sobreposição (Jaccard) entre variantes e as tabelas CSV que alimentam cada figura. `--x n_labeled` usa imagens rotuladas no eixo horizontal.

## Testes

```
python -m pytest tests -q
```

Os testes usam dados sintéticos e modelos simulados, sem rede, GPU nem os pesos reais.
