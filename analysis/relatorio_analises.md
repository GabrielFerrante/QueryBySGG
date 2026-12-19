# Relatório das análises de distribuição dos datasets e dos grafos de cena

Data: 18/12/2026. Fontes: as pastas `analysis/tau0.8_bw0.2`, `analysis/tau0.7_bw0.2` e `analysis/tau0.6_bw0.2`, geradas por `scripts/analyze_distributions.py` com a comparação com os grafos anotados (`--labels`), e a contagem de imagens compartilhadas entre os datasets (seção 3.1). As fórmulas da seção 2 foram conferidas contra o código de `sgal/analysis.py`, `sgal/graphs.py` e `sgal/subgraphs.py`.

## 1. Escopo

As análises descrevem os três datasets usados até o momento (COCO, Visual Genome 100K e GQA) e os grafos de cena gerados para eles por três modelos de scene graph generation (SGG, geração de grafos de cena), todos treinados no VG150: RelTR e EGTR nos três datasets, e Pix2Grp só no Visual Genome. O objetivo é verificar se os limiares que definem os subgrafos do método são adequados antes de usá-los na seleção:

- **g+**: arestas com confiança `c >= tau+`.
- **g-**: a aresta de menor confiança na faixa `[tau+ - largura, tau+)`.
- **Elegibilidade**: uma imagem é elegível se tem pelo menos um subgrafo (g+ ou g-).

Três configurações foram analisadas, todas com largura de faixa de 0,20:

| Pasta | `tau+` | Faixa de g- | Situação |
|---|---|---|---|
| `tau0.8_bw0.2` | 0,80 | `[0,60, 0,80)` | Configuração adotada nos experimentos de `runs/` |
| `tau0.7_bw0.2` | 0,70 | `[0,50, 0,70)` | Configuração alternativa, só analisada |
| `tau0.6_bw0.2` | 0,60 | `[0,40, 0,60)` | Configuração alternativa, só analisada |

| Dataset | Imagens | Gerador | Relações por imagem | Objetos por imagem |
|---|---|---|---|---|
| COCO (train2017) | 118.287 | RelTR | 74,9 | 46,4 |
| | | EGTR | 100,0 | 45,7 |
| Visual Genome 100K | 108.077 | RelTR | 74,3 | 46,0 |
| | | EGTR | 100,0 | 45,6 |
| | | Pix2Grp | 100,0 | 35,4 |
| GQA | 148.854 | RelTR | 74,4 | 46,1 |
| | | EGTR | 100,0 | 45,6 |

Nenhuma imagem ficou sem grafo em nenhum dos sete conjuntos. EGTR e Pix2Grp devolvem sempre as 100 melhores relações (limite `topk`), enquanto o RelTR devolve entre 30 e 99 relações por imagem. Os grafos do Pix2Grp foram gerados com `max_len` 768 e meia precisão, e os do GQA com esse gerador ainda não existem.

## 2. Cálculos comuns e de cada gráfico

Esta seção descreve como cada número e cada gráfico é obtido. As seções 3 e 4 apresentam os resultados.

### 2.1 Confiança da aresta e alinhamento

A confiança bruta de uma aresta `e` é o produto dos três escores do gerador:

```
c(e) = s_sujeito(e) × s_predicado(e) × s_objeto(e)
```

Os escores não estão na mesma escala nos três geradores. O escore de predicado do EGTR é muito menor que o do RelTR, e os do Pix2Grp nem são probabilidades, pois o repositório multiplica o escore do rótulo gerado por 5 nas entidades e por 2 nos predicados (o produto chega a 46,9). Por isso as confianças do EGTR e do Pix2Grp são levadas à escala do RelTR do mesmo dataset por mapeamento de quantis (`QuantileAligner` em `sgal/graphs.py`):

1. Em cada imagem, as arestas são ordenadas pela confiança bruta, e ficam as 50 primeiras. Isso é feito no gerador de origem e no RelTR.
2. É montada uma grade de probabilidades `P` com 2.001 pontos igualmente espaçados em `[0, 1]`, mais 120 pontos em escala logarítmica entre `10^-6` e `10^-1` em cada cauda.
3. Os nós são os quantis das duas populações nessa grade: `q_origem(P)` e `q_RelTR(P)`.
4. Toda aresta do gerador de origem recebe `c'(e) = interp(c(e); q_origem, q_RelTR)`, uma interpolação linear por partes.

A função é crescente, então a ordem das arestas dentro de cada grafo não muda. No RelTR, `c'(e) = c(e)`. Todas as medidas a seguir usam `c'`, e os limiares valem na escala do RelTR para os três geradores.

### 2.2 Subgrafos e elegibilidade

Com `tau_low = tau+ - largura`, para uma imagem `I`:

- `I` tem g+ se `max_e c'(e) >= tau+`.
- `I` tem g- se existe ao menos uma aresta com `tau_low <= c'(e) < tau+`. O subgrafo g- é a de menor confiança entre elas, com empates resolvidos por sorteio fixo (`tie_seed` 42).
- `I` é elegível se tem g+ ou g-. As demais formam a zona morta.
- Um grafo com uma única aresta é tratado à parte: a aresta vira g+ se `c'(e) >= tau_low`. Esse caso não ocorre nos conjuntos analisados, que têm pelo menos 30 arestas por imagem.

As frações por imagem são `contagem / total de imagens`. As frações por aresta são `contagem / total de arestas`.

### 2.3 Gráfico `<dataset>_<sgg>_conf_triplet.png`

Dois histogramas com 20 bins de largura 0,05 em `[0, 1]`:

- **Esquerda, confiança das arestas**: `n_k = #{e : c'(e) ∈ [0,05k, 0,05(k+1))}`, sobre todas as arestas de todas as imagens.
- **Direita, maior confiança por imagem**: a mesma contagem aplicada a `m_I = max_e c'(e)`, um valor por imagem.

O eixo vertical está em escala logarítmica, porque as contagens dos bins variam em várias ordens de grandeza. A linha vermelha tracejada marca `tau+`, e a laranja tracejada marca `tau_low`.

### 2.4 Gráfico `<dataset>_<sgg>_eligibility_triplet.png`

É a varredura do limiar. Para cada `t` em {0,50, 0,60, 0,70, 0,80, 0,90, 0,95}, com a largura fixa em 0,20 (portanto `tau_low = t - 0,20`), são contadas as imagens com g+, com g- e elegíveis pela regra da seção 2.2. Cada curva é `100 × contagem / total de imagens`, e a linha vertical pontilhada marca o `tau+` da execução.

### 2.5 Gráfico `<dataset>_<sgg>_tails.png`

Dois gráficos de rank e frequência, os dois em escala log-log. O rank 1 é o item mais frequente.

- **Esquerda, predicados**: `n_p = #{e : predicado(e) = p}`, contado sobre **todas** as arestas (não só as dos subgrafos). Os valores são ordenados de forma decrescente, os nulos são descartados e o ponto de rank `r` é `(r, n_(r))`.
- **Direita, assinaturas**: a assinatura de uma aresta é a tripla (rótulo do sujeito, predicado, rótulo do objeto). Para cada assinatura `s` que aparece em g+ ou g- de alguma imagem, `f_s` é o número de imagens em que ela aparece (uma vez por imagem). Os valores são ordenados de forma decrescente e desenhados como no painel da esquerda.

As medidas de resumo associadas a esse gráfico, presentes nos relatórios JSON e em `comparison.txt`, são:

- **Entropia normalizada**: `H = -Σ p_k ln p_k / ln K`, com `p_k` a fração das ocorrências da classe `k` e `K` o número de classes presentes. Vale 1 para a distribuição uniforme.
- **Índice de Gini**: com as contagens em ordem crescente `c_1 <= ... <= c_n`, `G = Σ_i (2i - n - 1) c_i / (n Σ_i c_i)`. Vale 0 para a distribuição uniforme e se aproxima de 1 quando tudo se concentra em uma classe.
- **Tamanho da cabeça**: o menor número de classes cuja soma alcança 80% das ocorrências.
- **Participação dos 5 primeiros**: soma das 5 maiores contagens dividida pelo total.
- **Assinaturas em uma única imagem**: `#{s : f_s = 1} / número de assinaturas distintas`.
- **Participação das 100 mais frequentes**: soma dos 100 maiores `f_s` dividida por `Σ_s f_s`.
- **Potencial de redundância** (`plural_potential`): fração das imagens elegíveis em que todas as assinaturas têm `f_s >= 2`, ou seja, também aparecem em outra imagem.

### 2.6 Gráfico `confidence_cdf.png`

É a função de distribuição acumulada empírica das confianças alinhadas, uma curva por par (dataset, SGG). As `n` confianças de todas as arestas são ordenadas, `x_(1) <= ... <= x_(n)`, e o ponto `i` da curva é `(x_(i), (i - 1) / n)`: a fração das arestas com confiança menor que `x_(i)`. Para que a figura fique leve, só um ponto a cada `max(n / 2000, 1)` é desenhado. O painel da esquerda usa eixo horizontal linear, e o da direita usa eixo logarítmico entre `10^-6` e 1. A linha tracejada marca `tau+`, e a pontilhada marca `tau_low`.

### 2.7 Gráfico `confidence_boxplot.png` e `confidence_boxplot.csv`

Para cada par (dataset, SGG), duas populações de confianças alinhadas:

- **Todas as arestas**.
- **As 50 melhores de cada imagem**, isto é, as arestas com posição menor que 50 na ordenação por confiança dentro da imagem. É a mesma população usada no ajuste do alinhamento.

Para cada população são calculados os percentis 1, 25, 50, 75 e 99 (`numpy.percentile`, com interpolação linear) e a média. A caixa vai do percentil 25 ao 75, o traço interno é a mediana, o losango é a média e os bigodes vão do percentil 1 ao 99. Os pontos isolados não são desenhados, pois seriam milhões. O eixo vertical é logarítmico, e valores abaixo de `10^-6` aparecem em `10^-6`, só na figura (o CSV traz os valores reais). As linhas horizontais marcam `tau+` e `tau_low`.

### 2.8 Gráfico `labels_comparison.png` e arquivos `labels_*`

A comparação com os grafos anotados é feita imagem a imagem, no nível das classes e sem caixas:

1. Os nomes das triplas anotadas são levados ao vocabulário do VG150 por uma normalização mínima: letras minúsculas, sem artigos (`a`, `an`, `the`) nas pontas e, se o nome não existir, sem o `s` final (`pants` vira `pant`). Sinônimos não são resolvidos. As triplas que não cabem no vocabulário são descartadas.
2. Entram as imagens com pelo menos uma tripla anotada expressível. `G_I` é o conjunto das triplas anotadas distintas da imagem `I`.
3. As arestas geradas da imagem são ordenadas por `c'`, formando a lista de triplas `T_I`.

As medidas são:

- **Fração expressível**: `Σ_I triplas anotadas expressíveis / Σ_I triplas anotadas`.
- **Recall@K**, para K em {20, 50, 100}: `média_I |G_I ∩ T_I[:K]| / |G_I|`.
- **Precisão por região**, para g+ (`c' >= tau+`), faixa de g- (`tau_low <= c' < tau+`) e restante: `Σ_I #{e ∈ região : tripla(e) ∈ G_I} / Σ_I #{e ∈ região}`. É uma média sobre todas as arestas da região, e não por imagem. A faixa considera todas as suas arestas, e não só a aresta escolhida como g-.
- **Controle**: as mesmas medidas comparando `G_I` com as arestas da imagem seguinte na lista de imagens comparadas (a última é comparada com a primeira). Dá o acerto esperado ao acaso.
- **Divergência de Jensen-Shannon (JS)**: `P` é a distribuição de predicados das 20 melhores arestas de cada imagem, somadas sobre todas as imagens, e `Q` é a distribuição de predicados das triplas anotadas distintas. `JS = ½ KL(P ‖ M) + ½ KL(Q ‖ M)`, com `M = (P + Q) / 2` e logaritmo na base 2. Vale 0 para distribuições iguais e 1 para distribuições disjuntas.

A figura tem uma coluna por dataset e duas linhas. A de cima mostra o recall@K e a de baixo a precisão por região, com uma barra por gerador e um traço preto sobre cada barra com o valor do controle.

### 2.9 Características dos datasets

Para cada imagem são lidos o número de legendas, o número de palavras de cada legenda (separação por espaços) e as dimensões em pixels (pelo cabeçalho do arquivo, sem decodificar a imagem). São reportados a média e os percentis dessas medidas, os megapixels (`largura × altura / 10^6`), a proporção entre largura e altura e a fração de imagens que não puderam ser abertas. Essa análise não gera gráfico e não depende dos limiares.

## 3. Resultados

### 3.1 Características dos datasets

Arquivos: `dataset_coco.json`, `dataset_vg.json`, `dataset_gqa.json` e `datasets_comparison.txt` (nas pastas de 0,80 e 0,70, iguais entre si).

| | COCO | VG | GQA |
|---|---|---|---|
| Imagens | 118.287 | 108.077 | 148.854 |
| Legendas por imagem (média) | 5,0 | 44,4 | 0 |
| Palavras por legenda (mediana) | 10 | 5 | não se aplica |
| Dimensão mediana (px) | 640 × 480 | 500 × 375 | 500 × 385 |
| Megapixels (mediana) | 0,27 | 0,19 | 0,19 |
| Imagens ilegíveis | 0% | 0% | 0% |

No VG, as "legendas" são as descrições de regiões (`region_descriptions.json`), curtas e numerosas. O GQA não tem legendas, apenas perguntas e grafos anotados.

**Sobreposição de imagens.** Os três datasets compartilham boa parte das imagens, o que foi conferido pelos nomes dos arquivos e pelo `image_data.json` do VG:

- 108.079 imagens do GQA (72,6%) são imagens do VG, e elas cobrem 99,8% do VG. As 40.775 restantes têm prefixo `n` e não pertencem ao VG.
- 51.498 imagens do VG (47,6%) têm identificador do COCO, e 49.038 delas estão no COCO train2017 (41,5% desse split).

Essa sobreposição explica boa parte da semelhança entre os resultados dos três datasets. Ela também significa que os geradores, treinados no VG150, viram durante o treino parte das imagens analisadas, o que pesa na comparação com os rótulos (seção 3.8).

### 3.2 Distribuição das confianças das arestas

Gráficos: `conf_triplet`, `confidence_cdf` e `confidence_boxplot` (seções 2.3, 2.6 e 2.7). Esses resultados não dependem dos limiares.

| Medida (escala do RelTR) | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|---|
| Mediana das arestas | 0,001 | 0,000 | 0,001 | 0,000 | 0,000 | 0,001 | 0,000 |
| Percentil 95 das arestas | 0,294 | 0,234 | 0,301 | 0,240 | 0,240 | 0,298 | 0,238 |
| Percentil 99 das arestas | 0,576 | 0,533 | 0,580 | 0,536 | 0,536 | 0,578 | 0,534 |
| Mediana da maior confiança por imagem | 0,482 | 0,493 | 0,488 | 0,498 | 0,542 | 0,485 | 0,495 |
| Percentil 95 da maior confiança por imagem | 0,800 | 0,801 | 0,802 | 0,803 | 0,807 | 0,801 | 0,802 |
| Maior confiança observada | 0,986 | 0,986 | 0,980 | 0,980 | 0,980 | 0,980 | 0,980 |

A distribuição é extremamente concentrada perto de zero. A mediana das arestas é da ordem de 0,001, e só 1% delas passa de cerca de 0,58. A maior confiança de cada imagem, por outro lado, tem mediana próxima de 0,49, de modo que quase toda imagem tem ao menos uma relação de confiança intermediária. No Pix2Grp, essa mediana é maior (0,54), porque as relações de confiança alta se espalham por mais imagens.

**Verificação do alinhamento.** Na população das 50 melhores arestas, os percentis do EGTR alinhado coincidem com os do RelTR até a sexta casa decimal (por exemplo, mediana de 0,00718 nos dois no COCO), o que confirma que o mapeamento de quantis faz o que se propõe. Na população completa, EGTR e Pix2Grp ficam abaixo do RelTR (mediana de 0,0003 contra 0,001 no EGTR), porque têm 100 arestas por imagem e as excedentes são as de menor confiança. Pelo mesmo motivo, EGTR e Pix2Grp têm exatamente a mesma fração de arestas acima de cada limiar e na faixa no VG (0,638% e 1,594% com 0,60, por exemplo): os dois têm 100 arestas por imagem, os limiares caem na parte alta da distribuição, e lá as duas populações foram igualadas à do RelTR.

### 3.3 Posição dos limiares na distribuição

Números de `comparison.txt` e dos campos `percentile_rank_tau_plus`, `frac_edges_ge_tau_plus` e `frac_edges_in_band` dos relatórios JSON.

| Medida | `tau+ = 0,80` | `tau+ = 0,70` | `tau+ = 0,60` |
|---|---|---|---|
| Percentil de `tau+` entre as arestas (RelTR) | 99,91 a 99,92 | 99,64 a 99,65 | 99,14 a 99,16 |
| Arestas com `c >= tau+` | 0,063% a 0,089% | 0,258% a 0,359% | 0,627% a 0,859% |
| Arestas na faixa de g- | 0,56% a 0,77% | 0,97% a 1,33% | 1,55% a 2,15% |
| Arestas abaixo da faixa | 99,1% a 99,4% | 98,3% a 98,8% | 97,0% a 97,8% |
| Arestas de g+ por imagem que tem g+ | 1,17 a 1,28 | 1,33 a 1,63 | 1,65 a 2,05 |

Com `tau+ = 0,80`, g+ corresponde ao 0,1% superior das arestas. Esse valor coincide com o percentil 95 da maior confiança por imagem, ou seja, só uma imagem em cada vinte tem alguma relação acima do limiar. Quando existe, g+ quase sempre tem uma única aresta. Com 0,60, g+ passa a ser o 0,85% superior das arestas e tem cerca de duas arestas por imagem.

### 3.4 Elegibilidade e varredura do limiar

Gráfico: `eligibility_triplet` (seção 2.4).

| Imagens | Configuração | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|---|---|
| Com g+ | 0,80 | 5,0% | 5,1% | 5,2% | 5,3% | 5,7% | 5,0% | 5,2% |
| | 0,70 | 15,8% | 16,9% | 16,4% | 17,2% | 20,0% | 16,2% | 17,0% |
| | 0,60 | 30,5% | 32,5% | 31,1% | 32,9% | 38,6% | 30,8% | 32,6% |
| Elegíveis | 0,80 | 30,5% | 32,5% | 31,1% | 32,9% | 38,6% | 30,8% | 32,6% |
| | 0,70 | 47,0% | 48,9% | 48,0% | 49,7% | 57,7% | 47,6% | 49,2% |
| | 0,60 | 63,5% | 64,1% | 65,0% | 65,2% | 73,2% | 64,3% | 64,7% |
| Elegíveis só com g- | 0,80 | 83,7% | 84,3% | 83,3% | 83,9% | 85,2% | 83,6% | 84,2% |
| | 0,70 | 66,3% | 65,4% | 65,8% | 65,3% | 65,3% | 66,0% | 65,4% |
| | 0,60 | 51,9% | 49,3% | 52,1% | 49,6% | 47,3% | 52,1% | 49,5% |

| Varredura (VG) | 0,50 | 0,60 | 0,70 | 0,80 | 0,90 | 0,95 |
|---|---|---|---|---|---|---|
| Imagens com g+, RelTR | 48,0% | 31,1% | 16,4% | 5,2% | 0,3% | 0,0% |
| Elegíveis, RelTR | 79,4% | 65,0% | 48,0% | 31,1% | 16,4% | 10,2% |
| Imagens com g+, Pix2Grp | 57,7% | 38,6% | 20,0% | 5,7% | 0,3% | 0,0% |
| Elegíveis, Pix2Grp | 83,9% | 73,2% | 57,7% | 38,6% | 20,0% | 11,9% |

Dois fatos se destacam. Primeiro, a elegibilidade é determinada pelo limite inferior da faixa (`tau_low`) e não por `tau+`. Uma imagem é elegível se a sua maior confiança é pelo menos `tau_low`, e por isso os elegíveis com um `tau+` são exatamente as imagens com g+ quando `tau+` vale 0,20 a menos (31,1% nos dois casos, no VG com RelTR, para 0,80 e 0,60). Segundo, a proporção de imagens elegíveis que só têm g- cai de 84% com 0,80 para cerca de 50% com 0,60, o que muda o equilíbrio entre as relações confiáveis e as incertas na seleção.

### 3.5 Caudas de predicados e objetos

Gráfico: painel esquerdo de `tails` (seção 2.5). Esses resultados não dependem dos limiares, pois são calculados sobre todas as arestas.

| Medida | RelTR (três datasets) | EGTR (três datasets) | Pix2Grp (VG) |
|---|---|---|---|
| Predicados presentes | 50 de 50 | 50 de 50 | 50 de 50 |
| Entropia normalizada dos predicados | 0,555 a 0,558 | 0,554 a 0,556 | 0,832 |
| Gini dos predicados | 0,863 a 0,865 | 0,863 a 0,864 | 0,597 |
| Predicados que somam 80% das arestas | 6 | 6 | 17 |
| Participação dos 5 predicados mais frequentes | 77,6% a 77,9% | 79,0% a 79,3% | 35,8% |
| Objetos presentes | 148 de 150 | 150 de 150 | 150 de 150 |
| Objetos que somam 80% das ocorrências | 61 a 62 | 68 | 76 |

No RelTR e no EGTR, os predicados mais frequentes são `on` (33% a 35%), `has` (17% a 19%), `near`, `of`, `behind`, `in` e `wearing`, e seis predicados concentram 80% das arestas. O Pix2Grp distribui os predicados de forma muito mais uniforme: `on` cai para 12,9%, e predicados raros nos outros geradores, como `walking on`, `lying on` e `laying on`, chegam a cerca de 4% cada. Os objetos são bem mais distribuídos que os predicados nos três geradores (Gini de 0,46 a 0,54).

### 3.6 Assinaturas e redundância

Gráfico: painel direito de `tails` (seção 2.5). Só contam as assinaturas que aparecem em g+ ou g- de alguma imagem, pois são as únicas que o método enxerga.

| `tau+ = 0,80` | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|---|
| Assinaturas distintas | 1.024 | 764 | 1.097 | 776 | 3.511 | 1.161 | 824 |
| Assinaturas distintas em g+ | 278 | 216 | 284 | 214 | 577 | 303 | 229 |
| Assinaturas distintas em g- | 1.008 | 759 | 1.085 | 774 | 3.433 | 1.149 | 822 |
| Assinaturas em uma única imagem | 32,8% | 27,4% | 35,2% | 27,7% | 45,9% | 33,4% | 25,1% |
| Participação das 100 mais frequentes | 81,0% | 82,3% | 79,4% | 81,5% | 55,5% | 79,9% | 81,7% |
| Imagens por assinatura (mediana) | 3 | 5 | 3 | 5 | 2 | 3 | 5,5 |
| Potencial de redundância | 99,1% | 99,5% | 98,9% | 99,4% | 96,2% | 99,2% | 99,6% |

| Assinaturas distintas | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|---|
| `tau+ = 0,80` | 1.024 | 764 | 1.097 | 776 | 3.511 | 1.161 | 824 |
| `tau+ = 0,70` | 1.562 | 1.096 | 1.687 | 1.106 | 5.698 | 1.828 | 1.176 |
| `tau+ = 0,60` | 2.351 | 1.562 | 2.522 | 1.596 | 8.984 | 2.676 | 1.702 |
| Em g+, `tau+ = 0,60` | 1.150 | 821 | 1.247 | 831 | 4.054 | 1.299 | 882 |

No RelTR e no EGTR com 0,80, o universo de assinaturas é pequeno: cerca de 1.000 no RelTR e 800 no EGTR, de um espaço possível de 150 × 50 × 150 combinações. Quase todas aparecem em g-, e menos de um terço aparece em g+. A distribuição é muito desigual: as 100 assinaturas mais frequentes concentram cerca de 80% das ocorrências, lideradas por "man wearing shirt", "train on track", "window on building" e "plate on table". No EGTR, as relações com "man wearing ..." dominam ainda mais. A cada redução de 0,10 em `tau+`, o universo cresce cerca de 50% no RelTR e 40% no EGTR, e com 0,60 metade das assinaturas aparece em g+.

O Pix2Grp tem um universo três vezes maior no VG (3.511 assinaturas contra 1.097 do RelTR com 0,80), com quase metade das assinaturas em uma única imagem. As mais frequentes são as mesmas cenas em outra ordem de sujeito e objeto ("train on track", "building has window", "shirt on man", "food on plate"). A seção 3.8 mostra que parte dessa diversidade vem de relações menos corretas.

O potencial de redundância fica entre 95% e 99,6% nas três configurações. Em quase toda imagem elegível, todas as assinaturas aparecem também em outra imagem. Isso antecipa o comportamento da regra dura, que só aceita imagens com assinaturas inéditas e fica sem candidatas depois de poucos ciclos (ver `runs/relatorio_resultados.md`).

### 3.7 Comparativo entre as três configurações

| | `tau+ = 0,80` | `tau+ = 0,70` | `tau+ = 0,60` |
|---|---|---|---|
| Imagens com g+ (RelTR e EGTR) | 5,0% a 5,3% | 15,8% a 17,2% | 30,5% a 32,9% |
| Elegíveis (RelTR e EGTR) | 30,5% a 32,9% | 47,0% a 49,7% | 63,5% a 65,2% |
| Zona morta (RelTR e EGTR) | 67% a 70% | 50% a 53% | 35% a 37% |
| Elegíveis só com g- | 83% a 85% | 65% a 66% | 47% a 52% |
| Assinaturas distintas (RelTR) | 1.024 a 1.161 | 1.562 a 1.828 | 2.351 a 2.676 |
| Assinaturas distintas (EGTR) | 764 a 824 | 1.096 a 1.176 | 1.562 a 1.702 |
| Assinaturas distintas em g+ (RelTR) | 278 a 303 | 623 a 727 | 1.150 a 1.299 |
| Assinaturas em uma única imagem (RelTR) | 32,8% a 35,2% | 31,8% a 36,2% | 35,2% a 36,9% |
| Participação das 100 mais frequentes (RelTR) | 79% a 81% | 73% a 74% | 66% a 67% |

As estatísticas de predicados, objetos e confianças não dependem dos limiares e são iguais nas três pastas.

### 3.8 Comparação com os grafos anotados

Gráfico: `labels_comparison` (seção 2.8). As arestas geradas são comparadas com os grafos anotados do VG (`scene_graphs.json`) e do GQA (`sceneGraphs/`).

| | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|
| Imagens comparadas | 89.316 | 89.316 | 89.316 | 52.111 | 52.111 |
| Triplas anotadas expressíveis no VG150 | 28,0% | 28,0% | 28,0% | 4,1% | 4,1% |
| Recall@20 | 41,1% | 36,3% | 27,6% | 38,7% | 35,5% |
| Recall@100 | 51,4% | 50,9% | 43,9% | 48,5% | 49,6% |
| Recall@20, controle | 3,1% | 2,8% | 2,1% | 3,3% | 3,1% |
| JS dos predicados | 0,033 | 0,048 | 0,156 | 0,178 | 0,190 |

| Precisão | `tau+` | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|
| g+ | 0,80 | **56,3%** | **46,4%** | **36,2%** | 23,0% | 35,0% |
| | 0,70 | **49,7%** | **42,1%** | **28,5%** | 23,5% | 30,4% |
| | 0,60 | **44,4%** | **38,0%** | **21,0%** | 23,2% | 26,1% |
| Faixa de g- | 0,80 (`[0,60, 0,80)`) | 43,0% | 37,0% | 19,3% | 23,3% | 25,0% |
| | 0,70 (`[0,50, 0,70)`) | 37,0% | 32,2% | 14,7% | 21,1% | 20,2% |
| | 0,60 (`[0,40, 0,60)`) | 31,1% | 27,9% | 12,9% | 18,1% | 16,8% |
| Fora dos subgrafos | as três | 6,0% a 6,6% | 13,2% a 13,4% | 2,0% a 2,1% | 3,6% a 3,9% | 7,8% a 8,0% |
| Controle | as três | 0,5% a 2,4% | 1,1% a 2,3% | 0,2% a 1,8% | 0,3% a 1,5% | 0,6% a 2,5% |

| Arestas em g+ nas imagens comparadas | VG RelTR | VG EGTR | VG Pix2Grp | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|
| `tau+ = 0,80` | 6.539 | 6.567 | 5.893 | 3.612 | 4.024 |
| `tau+ = 0,70` | 26.135 | 26.249 | 23.709 | 15.120 | 16.231 |
| `tau+ = 0,60` | 62.223 | 62.404 | 56.946 | 36.431 | 38.167 |

Recall e JS não dependem dos limiares e são iguais nas três pastas.

**A confiança alinhada é informativa no VG.** Nos três geradores e nas três configurações, a precisão cai de g+ para a faixa de g- e da faixa para o restante, sempre muito acima do controle. No RelTR com 0,80, uma aresta de g+ está correta em 56% dos casos, uma aresta da faixa em 43% e uma aresta fora dos subgrafos em 6,6%, contra 0,5% a 2,4% no controle. Os limiares separam, portanto, relações de qualidade diferente, como o método pressupõe.

**A precisão cai de forma gradual com o limiar.** No RelTR, a precisão de g+ cai 6,6 pontos percentuais de 0,80 para 0,70 e mais 5,3 de 0,70 para 0,60. O número de arestas em g+ cresce 4,0 vezes no primeiro passo e 2,4 vezes no segundo. A precisão de g+ com 0,70 (49,7%) ainda fica acima da faixa de g- com 0,80 (43,0%). Com 0,60, g+ (44,4%) praticamente empata com a faixa de g- de 0,80: as relações chamadas de alta confiança passam a ser tão corretas quanto as que a configuração atual trata como incertas.

**O Pix2Grp é mais diverso e menos correto.** A precisão do Pix2Grp em g+ fica 20 a 23 pontos abaixo da do RelTR, e com 0,60 cai para 21%. A distribuição de predicados se afasta da anotada (JS de 0,156 contra 0,033), o que é coerente com a uniformidade observada na seção 3.5. O universo três vezes maior da seção 3.6 vem, em boa parte, de relações que não estão nos grafos anotados.

**O GQA não permite avaliar os limiares.** Só 4,1% das triplas anotadas do GQA são expressíveis no VG150, porque o GQA usa um vocabulário próprio, com nomes normalizados e muito mais classes. Os predicados anotados também têm outra distribuição (`wearing` é o mais frequente, com 24%, contra `on` nos grafos gerados), e a JS passa de 0,17. No RelTR com 0,80, a precisão de g+ (23,0%) é igual à da faixa (23,3%). Os números do GQA medem o desencontro de vocabulário mais do que a qualidade das arestas.

**Ressalvas da comparação.**

- Os três geradores foram treinados no VG150, cujas imagens são as do VG. Na divisão usual do VG150, cerca de 70% das imagens são de treino, e por isso a maior parte das imagens comparadas do VG foi vista pelos geradores. As precisões do VG tendem a ser otimistas em relação a imagens novas.
- Os grafos anotados do VG são reconhecidamente incompletos, e uma relação correta que não foi anotada conta como erro. Esse efeito puxa a precisão para baixo, no sentido contrário ao da ressalva anterior.
- O acerto por classe não exige a mesma instância nem a mesma caixa, o que torna a medida mais tolerante que as métricas usuais de SGG.
- A precisão da faixa de g- considera todas as arestas da faixa. O método usa só a de menor confiança de cada imagem, que fica perto do limite inferior e tende a ter precisão menor que a média da faixa.

## 4. Comparativo geral

**Entre datasets.** Para o mesmo gerador, COCO, VG e GQA são quase indistinguíveis em todas as medidas que dependem dos grafos: as frações de g+, g- e elegíveis diferem em menos de 2 pontos percentuais em todas as configurações, os percentis de confiança diferem em menos de 0,01 e os predicados mais frequentes são os mesmos, na mesma ordem. Isso decorre de dois fatores. O primeiro é a sobreposição de imagens (o GQA contém o VG, e quase metade do VG vem do COCO). O segundo é que os geradores foram treinados no VG150 e impõem o mesmo vocabulário a qualquer imagem. A diferença mais visível é no tamanho do universo, que cresce com o número de imagens (o GQA tem o maior). Os datasets diferem bastante nas legendas (cinco por imagem no COCO, dezenas de descrições curtas no VG e nenhuma no GQA) e no vocabulário dos grafos anotados, que só é compatível com o dos geradores no VG.

**Entre geradores.** Depois do alinhamento, RelTR e EGTR têm frações de g+ e de elegibilidade muito próximas, com o EGTR ligeiramente acima. O EGTR produz de 25% a 37% menos assinaturas distintas, mais repetição de relações de vestuário e precisão de 3 a 10 pontos menor no VG. O Pix2Grp é o oposto do EGTR: o universo é três vezes maior que o do RelTR, a elegibilidade é maior e os predicados são bem mais variados, mas a precisão é a mais baixa dos três. Entre os três, o RelTR combina a maior precisão com um universo intermediário.

**Entre configurações.** Cada redução de 0,10 em `tau+` aumenta em cerca de 17 pontos percentuais as imagens elegíveis, aumenta o universo de assinaturas em 40% a 60% e reduz a precisão de g+ em 4 a 8 pontos no VG. Com 0,80, g+ é raro e o método depende quase só de g-. Com 0,60, g+ e g- passam a ter peso parecido na seleção, mas g+ perde a vantagem de precisão que justifica chamá-lo de alta confiança.

## 5. Conclusão sobre os limiares de g+ e da faixa de g-

Das três configurações analisadas, **`tau+ = 0,70` com faixa de 0,20 é o melhor equilíbrio**. A configuração atual (0,80) é válida, mas restritiva demais para o orçamento adotado, e 0,60 amplia a cobertura à custa de esvaziar a distinção entre relações confiáveis e incertas. A mudança para 0,70 ainda depende da confirmação nos ciclos de seleção.

**O que vale para as três configurações.**

- O critério de confiança separa relações corretas de incorretas. No VG, a precisão é maior em g+ que na faixa de g-, e muito maior na faixa que fora dela, nos três geradores. A premissa do método, de que a confiança alinhada indica a qualidade da relação, se sustenta.
- A faixa de g- não é ruído. Mesmo com 0,60, 31% das arestas da faixa `[0,40, 0,60)` estão corretas no RelTR, cinco vezes a precisão da região abaixo dela. g- representa relações plausíveis e incertas, e não erros evidentes.
- A elegibilidade é controlada pelo limite inferior da faixa, e não por `tau+`. Com a largura fixa, ajustar `tau+` move os dois limites juntos. Essa dependência precisa constar em qualquer descrição do método.

**Por que não 0,80.**

- **g+ é raro.** Só 5% das imagens têm g+, com cerca de 1,2 aresta em média. Em 84% das imagens elegíveis, o subgrafo disponível é apenas a aresta de g-. O componente de alta confiança, que é metade da definição do método, pesa pouco na seleção.
- **Dois terços do pool são invisíveis.** Entre 61% e 70% das imagens não são elegíveis e só entram no conjunto rotulado pelo preenchimento aleatório.
- **O universo de relações é pequeno para o orçamento.** Com 760 a 1.160 assinaturas distintas no RelTR e no EGTR e lotes de 500 imagens, a estratégia padrão cobre 99,5% ou mais das assinaturas já no 2º ciclo em todos os seis experimentos (`runs/relatorio_resultados.md`). A partir daí, nenhum lote traz relação nova, e as métricas de cobertura deixam de separar as variantes.

**Por que não 0,60.**

- A precisão de g+ do RelTR no VG cai para 44,4%, praticamente igual à da faixa de g- com 0,80 (43,0%). As relações de "alta confiança" deixam de ser mais confiáveis que as que hoje são tratadas como incertas, e a distinção entre g+ e g- perde o sentido que o método lhe atribui.
- A faixa de g- desce para `[0,40, 0,60)`, com precisão de 31%. A aresta escolhida como g-, a de menor confiança da faixa, fica perto de 0,40.
- O ganho de cobertura continua grande (65% de elegíveis e cerca de 2.500 assinaturas no RelTR), mas cada relação a mais vem com qualidade menor. Para um método cuja premissa é a qualidade das relações confiáveis, esse ganho não compensa a perda.

**Por que 0,70.** Essa configuração triplica as imagens com g+ em relação a 0,80, eleva a elegibilidade para perto de 48% e aumenta o universo em cerca de 50%, o que tende a retardar a saturação. O custo medido é de 6,6 pontos percentuais na precisão de g+ do RelTR no VG (56,3% para 49,7%), e g+ com 0,70 continua mais preciso que a faixa de g- atual. Ela troca cerca de um oitavo da precisão por quatro vezes mais relações de alta confiança, e mantém g+ claramente acima de g- (49,7% contra 37,0%).

**Sobre o gerador.** A escolha do gerador pesa mais que a do limiar. O Pix2Grp aumenta muito a diversidade, mas a precisão de g+ fica entre 21% e 36% conforme o limiar, e a da faixa de g- entre 13% e 19%. Com ele, a seleção cobriria muitas relações que não correspondem à imagem. O RelTR continua sendo a melhor referência para os experimentos de seleção.

**O que falta para decidir.** Uma execução de `run_experiment.py` com `tau+ = 0,70` deve confirmar que o universo maior adia a saturação da cobertura além do 2º ciclo. Enquanto isso não for feito, a configuração atual (0,80 e 0,20) continua registrada como a decisão vigente em `.claude/docs/decisoes-e-pendencias.md`, e os resultados de `runs/` devem ser lidos à luz da saturação no 2º ciclo. A comparação com os rótulos não deve ser usada para o GQA, por causa do desencontro de vocabulário.

## 6. Arquivos de referência

| Análise | Arquivos | Cálculo |
|---|---|---|
| Características dos datasets | `dataset_*.json`, `datasets_comparison.txt`, `datasets_comparison.csv` | seção 2.9 |
| Resumo por par (dataset, SGG) | `comparison.txt`, `report_<dataset>_<sgg>.json` | seções 2.1, 2.2 e 2.5 |
| Histogramas de confiança | `plots/*_conf_triplet.png` | seção 2.3 |
| Elegibilidade e varredura | `plots/*_eligibility_triplet.png` | seção 2.4 |
| Caudas e assinaturas | `plots/*_tails.png` | seção 2.5 |
| Distribuição acumulada | `confidence_cdf.png` | seção 2.6 |
| Box plot | `confidence_boxplot.png`, `confidence_boxplot.csv` | seção 2.7 |
| Comparação com os grafos anotados | `labels_*.json`, `labels_comparison.txt`, `labels_comparison.csv`, `labels_comparison.png` | seção 2.8 |
| Resultados da seleção | `../runs/relatorio_resultados.md` | não se aplica |
