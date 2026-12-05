# QueryBySGG: seleção de amostras por grafos de cena em ciclos de aprendizado ativo

Pacote para simular ciclos de aprendizado ativo em que **nenhum modelo é treinado**. O foco é a etapa de seleção: a cada ciclo, um lote de imagens é escolhido sob um orçamento fixo e o rótulo verdadeiro é revelado após a seleção. Existe uma única base incremental, que cresce a cada ciclo com as imagens rotuladas.

O método avaliado é a seleção por grafos de cena informativos. As ablações de penalidade e de assinatura, além de um controle aleatório, são executadas sobre a mesma base inicial para cada semente.

## Estrutura

```
sgal/
  graphs.py        SceneGraph e SceneGraphStore (armazenamento CSR, sem pickle)
  subgraphs.py     construção de g+ e g-, assinaturas e elegibilidade
  strategies.py    SceneGraphStrategy (soft, hard) e RandomStrategy
  cycle.py         CycleConfig, Oracle e ActiveLearningLoop
  tracking.py      LabelLedger: imagens rotuladas e lote de cada ciclo
  metrics.py       métricas de seleção (cobertura, redundância, entropia)
  experiments.py   build_variants e run_experiments
  generation.py    geração de grafos de cena antes do aprendizado ativo
  analysis.py      distribuições dos datasets e das confianças
  plots.py         gráficos dos ciclos (curvas, ganho sobre o aleatório, sobreposição)
  datasets/        COCO, LAION (subconjunto) e Visual Genome 100K
  sgg/             RelTR e EGTR (VG150) e assets.py (clonagem e download automáticos)
  testing.py       dados sintéticos e FakeSGG, usados apenas pelos testes
scripts/           generate_graphs, analyze_distributions, run_experiment, plot_results
tests/             90 testes (pytest)
```

## Instalação

```
pip install -e .            # numpy, torch, torchvision, Pillow
pip install matplotlib      # gráficos da análise
pip install pandas pyarrow  # manifesto .parquet do LAION (opcional)
pip install ijson           # leitura em fluxo dos JSON do Visual Genome (opcional)
pip install gdown           # download dos pesos de RelTR e EGTR (e git no PATH)
```

Os dois modelos de SGG são carregados a partir dos repositórios originais clonados localmente, que trazem dependências próprias: RelTR exige `scipy`, e EGTR exige `transformers==4.18.0`, `timm==0.5.4`, `pytorch-lightning==1.6.4` e `pycocotools`. Por esse conflito de versões, recomenda-se um ambiente separado para a etapa de geração de grafos. A etapa de seleção depende apenas de NumPy.

## Fluxo de uso

### 1. Geração dos grafos de cena

```
python scripts/generate_graphs.py --dataset coco --root "G:/BASES/COCO" --sgg reltr --out graphs/coco_reltr --device cuda

python scripts/generate_graphs.py --dataset vg --root "G:/BASES/VG" --sgg egtr --out graphs/vg_egtr --subset-size 20000
```

**Pasta dos modelos de SGG.** Todos os scripts verificam a pasta `sgg_models/` (ou a indicada em `--sgg-dir` ou na variável `SGAL_SGG_DIR`). Se o repositório de um modelo estiver ausente, ele é clonado novamente, e se os pesos estiverem ausentes, são baixados do Google Drive:

```
sgg_models/RelTR/                    repositório yrcong/RelTR
sgg_models/RelTR/ckpt/checkpoint0149.pth
sgg_models/egtr/                     repositório naver-ai/egtr
sgg_models/artifacts/egtr_vg/        config.json e checkpoints/epoch=*.ckpt
```

Requisitos: `git` no PATH e `pip install gdown`. No `generate_graphs.py`, o modelo escolhido em `--sgg` é obrigatório e uma falha interrompe o script. Nos demais scripts, que não usam SGG, uma falha apenas gera um aviso. Para pular a verificação, usar `--no-sgg-check` ou a variável `SGAL_SKIP_SGG_CHECK=1`. Caminhos próprios são possíveis com `--repo`, `--checkpoint` (RelTR) e `--artifact` (EGTR), e o que faltar neles também é clonado ou baixado exatamente no local indicado (caminhos relativos valem a partir da pasta atual). No `generate_graphs.py`, apenas o modelo escolhido em `--sgg` é preparado.

Cuidados: nada é apagado. Uma pasta existente, incompleta e não vazia gera erro em vez de ser sobrescrita. Os downloads passam por pasta temporária, de modo que uma interrupção não deixa arquivo parcial. O arquivo do EGTR é extraído com rejeição de caminhos inseguros, e o SHA-256 de cada download é gravado em `.sgal_asset.json`. Os repositórios são clonados do ramo padrão, sem versão fixa, e executam código de terceiros. Para fixar uma revisão revisada, preencher `ref` em `SGG_ASSETS` (`sgal/sgg/assets.py`). Os IDs do Google Drive vêm dos READMEs oficiais, e o formato do arquivo do EGTR (zip ou tar com `config.json` e `checkpoints/`) não foi verificado, pois o download não foi executado neste ambiente. Se o formato for diferente, o erro indicará o link para baixar e organizar manualmente.

A geração grava shards `.npz` e é retomável: repetir o mesmo comando continua do último shard concluído. Imagens ilegíveis recebem `valid=False` e grafo vazio. Os pesos de RelTR e de EGTR (VG150) são distribuídos nos repositórios originais, via Google Drive.

Caminhos no Windows: `--root` recebe a pasta que contém `annotations` e `train2017`, por exemplo `G:/BASES/COCO`. Barras normais funcionam no Windows e evitam o problema da barra invertida seguida de aspas no `cmd`. Se as anotações ou as imagens estiverem em outro local, são informadas por `--coco-ann-file` e `--coco-image-dir`.

### 2. Análise das distribuições

```
python scripts/analyze_distributions.py --graphs graphs/coco_reltr graphs/vg_egtr \
    --out analysis --tau-plus 0.8 --band-width 0.2 \
    --dataset-stats coco_train=coco,G:/BASES/COCO,split=train2017 coco_val=coco,G:/BASES/COCO,split=val2017 \
                    vg=vg,G:/BASES/VG laion=laion,G:/BASES/LAION,manifest=meta.parquet
```

Cada item de `--dataset-stats` tem a forma `rótulo=tipo,raiz[,chave=valor,...]`. O rótulo nomeia os arquivos de saída e permite repetir o mesmo tipo com opções diferentes. As chaves são argumentos do construtor do dataset (`split`, `ann_file`, `image_dir`, `manifest`, `max_captions` etc.). A forma curta `tipo=raiz` continua aceita. Caminhos não podem conter vírgulas. Por padrão todas as imagens são lidas, e `--max-images N` limita a uma amostra. Além de um JSON por dataset, são gravados `datasets_comparison.txt` e `datasets_comparison.csv` com uma coluna por rótulo.

O relatório cobre arestas por imagem, histograma e percentis da confiança, fração de arestas acima de `tau+` e na faixa de g-, elegibilidade e sua varredura em função de `tau+`, distribuição de predicados (entropia e Gini) e concentração das assinaturas. Esta análise deve ser consultada **antes** de fixar os limiares, pois a confiança tripla (produto de sujeito, predicado e objeto) tende a ser baixa e pode tornar `conf >= 0,80` raro.

### 3. Ciclos de seleção

```
python scripts/run_experiment.py --graphs graphs/coco_reltr --out runs/coco_reltr \
    --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 \
    --dataset coco --root /dados/coco --save-labels
```

A seleção usa as confianças na escala do RelTR. Grafos de outro gerador exigem `--align-ref` com os grafos do RelTR do mesmo dataset, por exemplo `--graphs graphs/coco_egtr --align-ref graphs/coco_reltr`.

Saídas: `metrics.csv` (uma linha por variante, semente e ciclo), `ledger_<variante>_seed<s>.json` e `config.json`.

### 4. Gráficos dos ciclos

```
python scripts/plot_results.py --runs runs/coco_reltr --out figs/coco_reltr --title "COCO, RelTR" --formats png pdf
```

Gera uma figura por métrica de seleção (média entre sementes e faixa de um desvio padrão), um painel com todas, a diferença de cobertura para o aleatório (pareada por semente) e a matriz de sobreposição (Jaccard) entre as imagens selecionadas por cada variante. Os dados de cada figura são gravados em CSV (`curves_*.csv`, `gain_cov_all.csv`, `overlap_jaccard.csv`, `final_summary.csv`), de modo que as figuras possam ser refeitas depois. Os gráficos da análise de distribuições são gerados por `analyze_distributions.py` (pasta `plots/` e `confidence_cdf.png`). A pasta `runs/` pode ser regravada com novas figuras a qualquer momento, pois `metrics.csv` e os ledgers contêm tudo o que é necessário.

Uso programático:

```python
from sgal import SceneGraphStore, CycleConfig, run_experiments, labeled_images, cycle_batch

store = SceneGraphStore.load_dir("graphs/coco_reltr")
res = run_experiments(store, CycleConfig(n_cycles=10, budget=500, init_size=500), seeds=[42, 43, 44])
ledger = res["sg_soft_triple"][42]     # variante e semente
labeled_images(ledger, upto_cycle=3)   # imagens rotuladas até o ciclo 3 (inclusive)
cycle_batch(ledger, 3)                 # lote aceito no ciclo 3 (kind="selected" ou "rejected" também)
ledger.unlabeled_indices()             # imagens ainda não rotuladas
```

## Variantes

| nome | papel |
|---|---|
| `random` | controle |
| `sg_soft_triple` | caso padrão: penalização suave, assinatura tripla |
| `sg_hard_triple` | ablação de penalidade: regra dura |
| `sg_soft_mean` | ablação de escore: média sobre as assinaturas |
| `sg_soft_nbr` | ablação de assinatura: tripla com vizinhança de 1 salto |

Resumo do procedimento: cada imagem elegível possui g+ (arestas com `conf >= tau+`, com pesos proporcionais à confiança) e g- (aresta de menor confiança na faixa `[tau+ - 0,20, tau+)`). A assinatura de uma relação é a tripla (rótulo do sujeito, predicado, rótulo do objeto), e a imagem coloca nela uma massa de no máximo 1. A contagem `n(s)` soma as massas da base rotulada e do lote em construção, e o ganho de uma assinatura é `H(n(s) + m) - H(n(s))`, em que `H` é o número harmônico interpolado. A seleção é gulosa, com desempate aleatório semeado, implementada como guloso preguiçoso (equivalente ao guloso simples, pois os escores nunca aumentam). Quando o lote não pode ser completado, o restante é preenchido aleatoriamente entre imagens inelegíveis. A especificação está em `.claude/docs/metodo.md`.

## Métricas de seleção

Calculadas com uma assinatura de referência fixa (tripla), independente da variante, para permitir comparação justa: `cov_all`, `cov_plus` e `cov_minus` (fração das assinaturas do pool já cobertas), `F_coverage`, `n_covered_sigs`, `repeat_rate`, `intra_repeat_rate`, `fill_frac`, `ineligible_frac_pool`, `select_seconds`, `n_new_sigs`, `redundancy`, `eligible_frac_batch`, `tail_share_batch` e `pred_entropy`.

## Testes

```
python -m pytest tests -q
```

## Pontos a confirmar e limitações

1. **Legendas do Visual Genome.** São as descrições de região, pois o dataset não possui legenda de imagem inteira.
2. **Integração com RelTR e EGTR.** Os adaptadores foram escritos a partir da leitura do código-fonte dos repositórios e verificados apenas com modelos de substituição nos testes. A execução do código real e dos checkpoints não foi realizada neste ambiente. A primeira execução com os pesos reais deve ser feita sobre poucas imagens, conferindo visualmente os grafos gerados. O EGTR exige versões antigas de `transformers`, e o RelTR é incompatível com `torchvision` 1.x devido à verificação de versão em `util/misc.py`.
3. **Segurança dos checkpoints.** `torch.load` é chamado com `weights_only=True`. Usar `--trust-checkpoint` apenas para arquivos de origem confiável.
