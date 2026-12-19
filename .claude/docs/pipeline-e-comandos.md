# Pipeline e comandos

Todos os scripts ficam em `scripts/` e funcionam a partir da raiz do repositório. Em caminhos do Windows, usar barras normais (`G:/BASES/COCO`) e evitar barra invertida final antes de aspas.

## Ambiente

O ambiente padrão do repositório é o `sg` (`C:\Anaconda\envs\sg`, PyTorch 2.10.0 com CUDA 12.8, torchvision 0.25.0 e NumPy 2.4). O segundo é o `egtr-eval` (`C:\Users\Gabriel\.conda\envs\egtr-eval`), com Python 3.8 e dedicado ao Pix2Grp. Os comandos deste documento devem ser executados após `conda activate sg`. O Graph R-CNN já tem `yacs` e `easydict` no `sg`. O `pytest` ainda não está instalado nele.

## Instalação

```
pip install -e .            # numpy, torch, torchvision, Pillow
pip install matplotlib gdown
pip install pandas pyarrow ijson   # opcionais (parquet do LAION e JSON grandes do VG)
pip install yacs easydict          # Graph R-CNN
```

`git` deve estar no PATH. RelTR exige `scipy`. EGTR exige `transformers==4.18.0`, `timm==0.5.4`, `pytorch-lightning==1.6.4` e `pycocotools`. O Pix2Grp (fork do LAVIS) exige Python 3.8, PyTorch 2.0 e `transformers==4.29.2` (`Pix2Grp_CVPR2024/requirements_pix2sgg.txt`). No Windows, o Pix2Grp roda sem WSL no `egtr-eval` (Python 3.8, `torch==2.0.1` e `torchvision==0.15.2` do índice `cu118`, `transformers==4.29.2`, `tokenizers==0.13.3`, `timm==0.4.12`, `peft==0.5.0`, `numpy==1.24.4`, `opencv-python-headless==4.8.1.78`, mais `omegaconf`, `iopath`, `decord`, `webdataset`, `fairscale`, `einops`, `pycocoevalcap`, `scikit-learn`, `h5py`, `msgspec`, `cloudpickle`, `tabulate` e `termcolor`), pois o `requirements_pix2sgg.txt` é um export do conda para Linux. Por conflito de versões, usar ambientes separados para a geração dos grafos com cada modelo.

## 1. Geração dos grafos

```
python scripts/generate_graphs.py --dataset coco --root "G:/BASES/COCO" --sgg reltr --out graphs/coco_reltr --device cuda
python scripts/generate_graphs.py --dataset vg --root "G:/BASES/VG" --sgg egtr --out graphs/vg_egtr --subset-size 20000
python scripts/generate_graphs.py --dataset gqa --root "G:/BASES/GQA" --sgg reltr --out graphs/gqa_reltr --device cuda
python scripts/generate_graphs.py --dataset coco --root "G:/BASES/COCO" --sgg pix2grp --repo Pix2Grp_CVPR2024 \
    --checkpoint Pix2Grp_CVPR2024/ckpt/vg_sgg.pth --out graphs/coco_pix2grp --device cuda --batch-size 6
python scripts/generate_graphs.py --dataset coco --root "G:/BASES/COCO" --sgg graphrcnn --repo Graph-RCNN \
    --checkpoint ckpt/sg_baseline_ckpt.pth --out graphs/coco_graphrcnn --device cuda --batch-size 2
```

Pix2Grp: os pesos `vg_sgg.pth` (cerca de 920 MB) são baixados do Hugging Face se faltarem. A geração amostra tokens e é lenta (segundos por imagem), e `--seed` fixa a semente de cada lote. Os escores do modelo incluem um reforço do pós-processamento e não são probabilidades, então a seleção e a análise usam as confianças alinhadas ao RelTR. Ainda não foi executado com os pesos reais, e a primeira execução deve ser feita com `--subset-size 50`.

Graph R-CNN (variante `sg_baseline`): usa os pesos `sg_baseline_ckpt.pth` (cerca de 548 MB) fornecidos pelo usuário, sem download automático, e o repositório `Graph-RCNN/` clonado na raiz. Roda no Python e no PyTorch atuais sem compilar extensões (ver `decisoes-e-pendencias.md`) e exige `pip install yacs easydict`. Com `--batch-size 2` leva cerca de 1,1 s por imagem e 5 GB de GPU, e com 8 a memória da GPU é saturada. As probabilidades são baixas, então a seleção e a análise usam as confianças alinhadas ao RelTR.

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
sgg_models/Pix2Grp_CVPR2024/               repositório SHTUPLUS/Pix2Grp_CVPR2024
sgg_models/Pix2Grp_CVPR2024/ckpt/vg_sgg.pth   pesos (Hugging Face)
sgg_models/Graph-RCNN/                     repositório jayden118/Graph-RCNN
sgg_models/Graph-RCNN/ckpt/sg_baseline_ckpt.pth   pesos fornecidos pelo usuário (sem download)
```

- Em `generate_graphs.py`, `--repo`, `--checkpoint` (RelTR, Pix2Grp e Graph R-CNN) e `--artifact` (EGTR) aceitam locais próprios. O que faltar neles é clonado ou baixado exatamente ali (caminhos relativos valem a partir da pasta atual). Apenas o modelo de `--sgg` é preparado.
- Nos demais scripts, só RelTR e EGTR são verificados, e falha na preparação gera apenas aviso. `--no-sgg-check` ou `SGAL_SKIP_SGG_CHECK=1` desativa a verificação.
- Nada é apagado. Uma pasta incompleta e não vazia gera erro.

## 2. Análise das distribuições

```
python scripts/analyze_distributions.py --graphs graphs/coco_reltr graphs/vg_egtr --out analysis \
    --tau-plus 0.8 --band-width 0.2 \
    --dataset-stats coco_train=coco,G:/BASES/COCO,split=train2017 vg=vg,G:/BASES/VG
```

- Pasta: cada execução grava em `--out/tau<τ+>_bw<largura>`, por exemplo `analysis/tau0.8_bw0.2`. Com a faixa livre de g-, os limites entram no nome (`analysis/tau0.8_bw0.2_gm0.3-0.5`). Limiares diferentes ficam em pastas separadas, e repetir os mesmos limiares sobrescreve a pasta.
- Saídas: relatório JSON e PNGs por par (dataset, SGG), `comparison.txt`, `confidence_cdf.png`, `confidence_boxplot.png` (números em `confidence_boxplot.csv`), e por dataset um JSON mais `datasets_comparison.txt` e `.csv`.
- `--dataset-stats` recebe `rótulo=tipo,raiz[,chave=valor]`. Por padrão todo o dataset é lido, e `--max-images N` limita a uma amostra.
- Consultar este relatório **antes** de fixar `tau_plus` e `band_width`. A confiança tripla pode tornar `conf >= 0,80` rara.
- Os geradores de SGG têm escalas de confiança diferentes (o escore de predicado do EGTR é muito menor que o do RelTR), e com `tau_plus = 0,80` o EGTR fica sem imagens elegíveis. Para comparar os geradores na mesma escala, `--align-to reltr` leva as confianças dos demais geradores à distribuição do RelTR do mesmo dataset por mapeamento de quantis. É o padrão (`--align-to ""` desliga), não altera os grafos do RelTR, preserva a ordem das arestas, não altera os shards e os relatórios registram `aligned_to`. O mapeamento é ajustado com as `--align-topk` (padrão 50) melhores arestas de cada imagem, para que a diferença no número de arestas mantidas (100 no EGTR e cerca de 75 no RelTR) não infle as confianças. Só os limiares na faixa alta de confiança (acima de 0,4) têm o mesmo significado nos dois geradores. Exige exatamente um conjunto do gerador de referência por dataset em `--graphs`. Exemplo: `--graphs F:/GRAFOS/coco_reltr F:/GRAFOS/coco_egtr F:/GRAFOS/vg_reltr F:/GRAFOS/vg_egtr --align-to reltr --no-sgg-check`. A seleção usa o mesmo alinhamento (ver a seção 3).
- `--no-sgg-check` evita clonar os repositórios e baixar os pesos de RelTR e EGTR, que este script não utiliza.
- Diferença para os rótulos: `--labels vg=vg,G:/BASES/vg,relationships_file=scene_graphs.json gqa=gqa,G:/BASES/GQA,scene_graphs_dir=sceneGraphs` compara cada conjunto de `--graphs` do mesmo dataset com os grafos anotados, por classe e sem caixas. Saídas: `labels_<dataset>_<sgg>.json`, `labels_comparison.txt`, `labels_comparison.csv` e `labels_comparison.png`. `--max-images` limita a uma amostra. Só VG e GQA têm grafo de referência. COCO, LAION, NABirds e Dogs vs. Cats não têm.

## 3. Ciclos de seleção

```
python scripts/run_experiment.py --graphs graphs/coco_reltr --out runs \
    --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 \
    --tau-plus 0.8 --band-width 0.2 \
    --dataset coco --root "G:/BASES/COCO" --save-labels
```

- A seleção usa as confianças na escala do RelTR. Com grafos de outro gerador, `--align-ref` é obrigatório e recebe os grafos do RelTR do mesmo dataset: `--graphs F:/GRAFOS/coco_egtr --align-ref F:/GRAFOS/coco_reltr --out runs`. Com grafos do RelTR, não é necessário.
- Sem `--dataset`, o oráculo não é consultado e o registro guarda apenas índices.
- `--include` seleciona variantes (a lista está em `metodo.md`).
- Faixa livre de g- (ablação), com limite inferior inclusivo e superior exclusivo: `--gminus-min 0.2 --gminus-max 0.4`. Os limites entram no nome da subpasta (`_gm0.2-0.4`).
- Usar os mesmos limiares na análise e na execução.
- Pasta: cada execução grava em `--out/<dataset>_<sgg>_tau<τ+>_bw<largura>[_gm<lo>-<hi>]_c<ciclos>_b<orçamento>_i<base inicial>`, por exemplo `runs/coco_reltr_tau0.8_bw0.2_c10_b500_i500`. Repetir a mesma combinação sobrescreve a pasta. Sementes e `--include` não entram no nome.
- Saídas: `metrics.csv`, `ledger_<variante>_seed<s>.json`, `config.json` e `figuras/` com `cobertura.png`, `cobertura_final.png`, `cobertura_ultimos_ciclos.png`, `cobertura_curvas.csv`, `cobertura_final.csv`, `cobertura_ultimos_ciclos.csv` e `comparacao_pareada.csv` (proposta contra cada alternativa, semente a semente, na AULC e no último ciclo).

## 4. Gráficos

```
python scripts/plot_results.py --runs runs/coco_reltr_tau0.8_bw0.2_c10_b500_i500 --out figs/coco_reltr --title "COCO, RelTR" --formats png pdf
```

Gera uma figura por métrica, o painel, a diferença de cobertura para o aleatório, a sobreposição (Jaccard) entre variantes e as tabelas CSV que alimentam cada figura. `--x n_labeled` usa imagens rotuladas no eixo horizontal.

## 5. Treino e avaliação por ciclo (ResNet-50 e CLIP)

Antes, gerar os grafos dos datasets novos:

```
python scripts/generate_graphs.py --dataset nabirds --root G:/BASES/NABirds --sgg reltr --repo RelTR --checkpoint ckpt/checkpoint0149.pth --out F:/GRAFOS/nabirds_reltr
python scripts/generate_graphs.py --dataset catsdogs --root G:/BASES/dogs-vs-cats --sgg reltr --repo RelTR --checkpoint ckpt/checkpoint0149.pth --out F:/GRAFOS/catsdogs_reltr
```

Aprendizado ativo e treino (padrões: 10 ciclos, orçamento 500, base inicial 1000, sementes 42 43 44, `sg_soft_triple` e `random`, g+ em 0,80 e g- em [0,60; 0,80), RelTR):

```
python scripts/train_active_learning.py --dataset nabirds --root G:/BASES/NABirds --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
python scripts/train_active_learning.py --dataset catsdogs --root G:/BASES/dogs-vs-cats --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
python scripts/train_active_learning.py --dataset vg --root G:/BASES/vg --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
python scripts/train_active_learning.py --dataset gqa --root G:/BASES/GQA --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
python scripts/plot_training.py --runs runs_treino --out figs/treino --formats png pdf
```

- Os grafos vêm de `--graphs-root/<dataset>_<sgg>`. Com `--sgg egtr` (ou `pix2grp`, `graphrcnn`), `--graphs-root/<dataset>_reltr` é usado no alinhamento.
- Ablações: `--variants sg_soft_triple sg_hard_triple sg_soft_mean sg_soft_nbr sg_soft_static random`, e a faixa livre de g- com `--gminus-min` e `--gminus-max`.
- Treino: `--epochs`, `--batch-size`, `--lr`, `--num-workers`, `--device`. Teste: `--test-size` (5000, sorteadas de todo o dataset com semente fixa em todos os datasets).
- GQA: por padrão lê `questions1.2/{train,val,testdev}_balanced_questions.json` (`--gqa-questions` troca os arquivos). A primeira leitura gera um cache em `<root>/.sgal_cache`.
- Saídas: as de `run_experiment.py`, mais `split.json`, `train_<variante>_seed<s>_c<ciclo>.json` e `results.csv` (uma linha por estratégia, semente e ciclo). A execução interrompida é retomada sem refazer os treinos gravados.
- O modelo é treinado do zero em cada ciclo, de 0 (base inicial) a `--cycles`. Com os padrões, são 63 treinos por dataset.
- `plot_training.py` gera `curvas_desempenho` (por ciclo), `comparativo_desempenho`, `comparativo_cobertura`, `ganho_sobre_aleatorio`, as tabelas CSV e `comparacao_pareada.csv` (proposta contra cada alternativa na métrica principal, AULC e último ciclo).
- O CLIP exige `transformers` e baixa os pesos do Hugging Face na primeira execução.

## Testes

```
python -m pytest tests -q
```

Os testes usam dados sintéticos e modelos simulados, sem rede, GPU nem os pesos reais.
