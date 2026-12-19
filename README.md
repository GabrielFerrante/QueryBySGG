# QueryBySGG: seleção de amostras por grafos de cena em ciclos de aprendizado ativo

Pacote para simular ciclos de aprendizado ativo em que **nenhum modelo é treinado**. O foco é a etapa de seleção: a cada ciclo, um lote de imagens é escolhido sob um orçamento fixo e o rótulo verdadeiro é revelado após a seleção. Existe uma única base incremental, que cresce a cada ciclo com as imagens rotuladas.

O método avaliado é a seleção por grafos de cena informativos, explicada em [Algoritmo de seleção](#algoritmo-de-seleção). As ablações de penalidade e de assinatura, além de um controle aleatório, são executadas sobre a mesma base inicial para cada semente.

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
  sgg/             RelTR, EGTR, Pix2Grp e Graph R-CNN (VG150) e assets.py (clonagem e download automáticos)
  testing.py       dados sintéticos e FakeSGG, usados apenas pelos testes
scripts/           generate_graphs, analyze_distributions, run_experiment, plot_results
tests/             90 testes (pytest)
```

## Instalação

O ambiente padrão é o `sg` (`conda activate sg`), e o segundo é o `egtr-eval` (Python 3.8, dedicado ao Pix2Grp). Os comandos abaixo e os da seção seguinte pressupõem o `sg` ativo.

```
pip install -e .            # numpy, torch, torchvision, Pillow
pip install matplotlib      # gráficos da análise
pip install pandas pyarrow  # manifesto .parquet do LAION (opcional)
pip install ijson           # leitura em fluxo dos JSON do Visual Genome (opcional)
pip install gdown           # download dos pesos de RelTR e EGTR (e git no PATH)
pip install yacs easydict   # Graph R-CNN
```

Os dois modelos de SGG são carregados a partir dos repositórios originais clonados localmente, que trazem dependências próprias: RelTR exige `scipy`, e EGTR exige `transformers==4.18.0`, `timm==0.5.4`, `pytorch-lightning==1.6.4` e `pycocotools`. Por esse conflito de versões, recomenda-se um ambiente separado para a etapa de geração de grafos. O Pix2Grp (fork do LAVIS) exige Python 3.8, PyTorch 2.0 e `transformers==4.29.2`, em ambiente próprio (`egtr-eval`, sem WSL no Windows, com a lista de pacotes em `.claude/docs/pipeline-e-comandos.md`). A etapa de seleção depende apenas de NumPy.

O Pix2Grp e o Graph R-CNN estão clonados na raiz do repositório e são aceitos em `--sgg`:

```
python scripts/generate_graphs.py --sgg pix2grp --repo Pix2Grp_CVPR2024 --checkpoint Pix2Grp_CVPR2024/ckpt/vg_sgg.pth ...
python scripts/generate_graphs.py --sgg graphrcnn --repo Graph-RCNN --checkpoint ckpt/sg_baseline_ckpt.pth --batch-size 2 ...
```

O Graph R-CNN (variante `sg_baseline`) usa pesos fornecidos manualmente, exige `yacs` e `easydict` (já instalados no `sg`) e roda no Python e no PyTorch atuais por substitutos injetados em tempo de execução, sem alterar o repositório clonado (ver `.claude/docs/decisoes-e-pendencias.md`).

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

Os resultados ficam em uma subpasta de `--out` nomeada pelos limiares (no exemplo, `analysis/tau0.8_bw0.2`), de modo que execuções com faixas diferentes não se sobrescrevem.

Cada item de `--dataset-stats` tem a forma `rótulo=tipo,raiz[,chave=valor,...]`. O rótulo nomeia os arquivos de saída e permite repetir o mesmo tipo com opções diferentes. As chaves são argumentos do construtor do dataset (`split`, `ann_file`, `image_dir`, `manifest`, `max_captions` etc.). A forma curta `tipo=raiz` continua aceita. Caminhos não podem conter vírgulas. Por padrão todas as imagens são lidas, e `--max-images N` limita a uma amostra. Além de um JSON por dataset, são gravados `datasets_comparison.txt` e `datasets_comparison.csv` com uma coluna por rótulo.

O relatório cobre arestas por imagem, histograma e percentis da confiança, fração de arestas acima de `tau+` e na faixa de g-, elegibilidade e sua varredura em função de `tau+`, distribuição de predicados (entropia e Gini) e concentração das assinaturas. Esta análise deve ser consultada **antes** de fixar os limiares, pois a confiança tripla (produto de sujeito, predicado e objeto) tende a ser baixa e pode tornar `conf >= 0,80` raro.

### 3. Ciclos de seleção

```
python scripts/run_experiment.py --graphs graphs/coco_reltr --out runs \
    --cycles 10 --budget 500 --init-size 500 --seeds 42 43 44 \
    --dataset coco --root /dados/coco --save-labels
```

A seleção usa as confianças na escala do RelTR. Grafos de outro gerador exigem `--align-ref` com os grafos do RelTR do mesmo dataset, por exemplo `--graphs graphs/coco_egtr --align-ref graphs/coco_reltr`.

Cada execução grava numa subpasta de `--out` com o dataset e o gerador dos grafos, os limiares e os ciclos (no exemplo, `runs/coco_reltr_tau0.8_bw0.2_c10_b500_i500`). Saídas: `metrics.csv` (uma linha por variante, semente e ciclo), `ledger_<variante>_seed<s>.json`, `config.json` e, em `figuras/`, os gráficos de cobertura: `cobertura.png` (seis painéis por imagens rotuladas, cada um com uma pergunta no título: cobertura do pool, ganho sobre o aleatório em pontos percentuais, cobertura de g+ e de g-, a função maximizada e assinaturas inéditas por lote) e `cobertura_final.png` (cobertura no último ciclo por variante), com os números em `cobertura_curvas.csv` e `cobertura_final.csv`.

### 4. Gráficos dos ciclos

```
python scripts/plot_results.py --runs runs/coco_reltr_tau0.8_bw0.2_c10_b500_i500 --out figs/coco_reltr --title "COCO, RelTR" --formats png pdf
```

Gera uma figura por métrica de seleção (média entre sementes e faixa de um desvio padrão), um painel com todas, a diferença de cobertura para o aleatório (pareada por semente) e a matriz de sobreposição (Jaccard) entre as imagens selecionadas por cada variante. Os dados de cada figura são gravados em CSV (`curves_*.csv`, `gain_cov_all.csv`, `overlap_jaccard.csv`, `final_summary.csv`), de modo que as figuras possam ser refeitas depois. Os gráficos da análise de distribuições são gerados por `analyze_distributions.py` (pasta `plots/`, `confidence_cdf.png` e `confidence_boxplot.png`, este com os números em `confidence_boxplot.csv`). A pasta `runs/` pode ser regravada com novas figuras a qualquer momento, pois `metrics.csv` e os ledgers contêm tudo o que é necessário.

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

## Algoritmo de seleção

A cada ciclo são escolhidas até `B` imagens (o orçamento) do conjunto não rotulado. O critério é a **novidade das relações** de cada imagem em comparação com a base rotulada e com o lote em construção. A escolha usa apenas os grafos de cena e as contagens de relações, sem modelo treinado e sem acesso aos rótulos das imagens candidatas.

### 1. Preparação das imagens (uma única vez)

Cada aresta de um grafo é uma relação (sujeito, predicado, objeto) com confiança `c`, dada pelo produto das pontuações de sujeito, predicado e objeto. Nos geradores diferentes do RelTR, `c` é levada à escala do RelTR do mesmo dataset por mapeamento de quantis. De cada grafo são extraídos até dois subgrafos:

| subgrafo | arestas | peso de cada aresta |
|---|---|---|
| `g+` | todas as arestas com `c >= 0,80` | `c` dividido pela soma das confianças de `g+` |
| `g-` | apenas uma, a de menor confiança na faixa `[0,60; 0,80)` | 1 |

As demais arestas são ignoradas. Um empate na menor confiança de `g-` é resolvido por um sorteio fixo por imagem. Em um grafo de uma única aresta, ela é `g+` se `c >= 0,60`, e caso contrário é descartada. A imagem é **elegível** quando possui `g+` ou `g-`.

Cada aresta aproveitada recebe uma **assinatura**, que é a tripla de rótulos (por exemplo, `person riding horse`). A **massa** de uma assinatura na imagem é a soma dos pesos das arestas com aquela assinatura, limitada a 1:

```
m_I(s) = min(1, soma dos pesos das arestas de I com assinatura s)
```

Exemplo de extração em um grafo com cinco arestas:

| relação | `c` | resultado |
|---|---|---|
| person riding horse | 0,92 | `g+`, peso 0,92 / (0,92 + 0,85) = 0,52 |
| person wearing hat | 0,85 | `g+`, peso 0,85 / (0,92 + 0,85) = 0,48 |
| horse near fence | 0,70 | ignorada, está na faixa mas não é a de menor confiança |
| man has head | 0,65 | `g-`, peso 1 |
| tree behind horse | 0,30 | ignorada, está abaixo da faixa |

### 2. Ganho de novidade e escore

A contagem de uma assinatura soma as massas das imagens da base rotulada (`n_R`) e das imagens já escolhidas para o lote (`n_B`):

```
n(s) = n_R(s) + n_B(s)
```

O ganho de novidade usa o número harmônico `H`, com interpolação linear para contagens fracionárias:

```
H(x)        = H_k + (x - k) / (k + 1),   com k = piso(x), H_0 = 0 e H_k = 1 + 1/2 + ... + 1/k
ganho_I(s)  = H(n(s) + m_I(s)) - H(n(s))
escore(I)   = soma de ganho_I(s) sobre as assinaturas distintas de I
```

Com massa 1 e contagem inteira, o ganho vale `1 / (1 + n(s))`. Uma relação inédita vale 1, uma relação já contada uma vez vale 0,5 e uma já contada nove vezes vale 0,1. Assim, relações repetidas perdem valor sem chegar a zero.

### 3. Montagem do lote

A base inicial é sorteada e é a mesma para todas as variantes de uma semente. Em seguida, cada ciclo segue o procedimento:

```
n_R <- massas das imagens da base inicial
para cada ciclo:
    n_B  <- 0
    lote <- vazio
    enquanto o lote tiver menos de B imagens e houver candidata elegível:
        I*   <- candidata de maior escore, calculado com n = n_R + n_B
        lote <- lote + I*
        n_B  <- n_B + massas de I*
    se o lote tiver menos de B imagens:
        completar com sorteio entre as imagens inelegíveis
    aceitas <- balanceamento(lote)                    # etapa opcional
    o oráculo revela os rótulos das imagens aceitas, que passam à base rotulada
    n_R <- n_R + massas das imagens aceitas
```

- Como `n_B` é atualizado a cada escolha, uma imagem que repete relações recém-escolhidas perde posição dentro do mesmo lote.
- Empates de escore são resolvidos por uma ordem aleatória com semente, sorteada a cada ciclo.
- Imagens removidas pelo balanceamento não entram em `n_R` e continuam no conjunto não rotulado.
- A implementação usa o guloso preguiçoso (lazy greedy). Como as contagens só crescem, o escore de uma candidata nunca aumenta, de modo que apenas o topo de uma fila de prioridade precisa ser reavaliado. O lote é igual ao do guloso simples (Minoux, 1978).

### 4. Exemplo numérico

Orçamento de 2 imagens, com `n_R(s1) = 2` e `n_R(s2) = 0`. A imagem `I1` tem `s1` e `s2`, e a imagem `I2` tem apenas `s1`, todas com massa 1.

| passo | imagem | cálculo | escore | escolha |
|---|---|---|---|---|
| 1 | `I1` | 1/(1+2) + 1/(1+0) | 1,333 | `I1` |
| 1 | `I2` | 1/(1+2) | 0,333 | |
| 2 | `I2` | 1/(1+3), pois `I1` já foi contada em `n_B` | 0,250 | `I2` |

### 5. Garantia teórica

O escore por soma é o ganho marginal da função de cobertura de relações do lote `T`:

```
F(T) = soma sobre s de [ H(n_R(s) + soma de m_I(s) para I em T) - H(n_R(s)) ]
```

`F` é monótona e submodular, e por isso o lote guloso alcança pelo menos `(1 - 1/e)` do valor do lote ótimo (Nemhauser, Wolsey e Fisher, 1978). A garantia se refere à cobertura de relações, e não ao desempenho de um modelo treinado com as imagens escolhidas. Ela não se aplica às ablações de escore por média e de regra dura.

### 6. Ablações

- **Escore por média** (`sg_soft_mean`): o escore é a média dos ganhos, e não a soma.
- **Regra dura** (`sg_hard_triple`): só são pontuadas as imagens em que todas as assinaturas têm `n(s) = 0`. O preenchimento usa apenas imagens inelegíveis, e o lote pode ficar menor que o orçamento.
- **Vizinhança de 1 salto** (`sg_soft_nbr`): a assinatura inclui, além da tripla, as arestas vizinhas que estão em `g+` ou na faixa de `g-`.
- **Contagens estáticas** (`sg_soft_static`): o escore é calculado uma única vez com as contagens da base, sem atualização a cada imagem escolhida, e entram as candidatas de maior escore.
- **Faixa livre de g-** (`--gminus-min` e `--gminus-max`): o limite inferior é inclusivo e o superior é exclusivo, sem passar do limiar de `g+`. Um grafo de uma única aresta é sempre aproveitado.
- **g- sem faixa** (`--band-width 0.8`): `g-` é a aresta de menor confiança do grafo.

Os limiares são configuráveis por `--tau-plus` e `--band-width`. A especificação completa está em [.claude/docs/metodo.md](.claude/docs/metodo.md), e o pseudo-código de referência em [.claude/docs/pseudo-algoritmo.md](.claude/docs/pseudo-algoritmo.md).

## Variantes

| nome | papel |
|---|---|
| `random` | controle |
| `sg_soft_triple` | caso padrão: penalização suave, assinatura tripla |
| `sg_hard_triple` | ablação de penalidade: regra dura |
| `sg_soft_mean` | ablação de escore: média sobre as assinaturas |
| `sg_soft_nbr` | ablação de assinatura: tripla com vizinhança de 1 salto |
| `sg_soft_static` | ablação de contagens: estáticas, só da base rotulada |

## Métricas de seleção

Calculadas com uma assinatura de referência fixa (tripla), independente da variante, para permitir comparação justa: `cov_all`, `cov_plus` e `cov_minus` (fração das assinaturas do pool já cobertas), `F_coverage`, `n_covered_sigs`, `repeat_rate`, `intra_repeat_rate`, `fill_frac`, `ineligible_frac_pool`, `select_seconds`, `n_new_sigs`, `redundancy`, `eligible_frac_batch`, `tail_share_batch` e `pred_entropy`.

As variantes são comparadas com a proposta semente a semente, na AULC (área sob a curva em função das imagens rotuladas, dividida pela extensão do eixo) e no último ciclo, com média, desvio padrão amostral e o número de sementes em que a proposta é melhor (`figuras/comparacao_pareada.csv`).

## Testes

```
python -m pytest tests -q
```

## Pontos a confirmar e limitações

1. **Legendas do Visual Genome.** São as descrições de região, pois o dataset não possui legenda de imagem inteira.
2. **Integração com RelTR e EGTR.** Os adaptadores foram escritos a partir da leitura do código-fonte dos repositórios e verificados apenas com modelos de substituição nos testes. A execução do código real e dos checkpoints não foi realizada neste ambiente. A primeira execução com os pesos reais deve ser feita sobre poucas imagens, conferindo visualmente os grafos gerados. O EGTR exige versões antigas de `transformers`, e o RelTR é incompatível com `torchvision` 1.x devido à verificação de versão em `util/misc.py`.
3. **Segurança dos checkpoints.** `torch.load` é chamado com `weights_only=True`. Usar `--trust-checkpoint` apenas para arquivos de origem confiável.
