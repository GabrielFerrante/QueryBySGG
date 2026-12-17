# Relatório dos experimentos de seleção por grafos de cena

Data: 09/12/2026. Fonte: as seis pastas de `runs/`, geradas por `scripts/run_experiment.py`.

## 1. Escopo

Foram avaliadas a abordagem padrão (`sg_soft_triple`), três ablações (`sg_hard_triple`, `sg_soft_mean` e `sg_soft_nbr`) e o controle aleatório (`random`), em seis combinações de dataset e gerador de grafos:

| Experimento | Imagens no pool | Assinaturas distintas no pool | Cobertura da base inicial |
|---|---|---|---|
| COCO, RelTR | 118.287 | 1.024 | 9,0% |
| COCO, EGTR | 118.287 | 764 | 11,4% |
| VG, RelTR | 108.077 | 1.097 | 8,3% |
| VG, EGTR | 108.077 | 776 | 11,9% |
| GQA, RelTR | 148.854 | 1.161 | 7,8% |
| GQA, EGTR | 148.854 | 824 | 10,9% |

Configuração comum: `tau+ = 0,80`, faixa de g- de 0,20, 10 ciclos com orçamento de 500 imagens, base inicial de 500 imagens e sementes 42, 43 e 44. Ao final, cada variante tem 5.500 imagens rotuladas. Os grafos do EGTR foram alinhados à escala do RelTR do mesmo dataset. A base inicial é idêntica entre as variantes de uma mesma semente, o que foi conferido nos ledgers.

Cerca de 67% a 70% das imagens de cada pool são inelegíveis (sem g+ nem g-), de modo que as estratégias por grafos de cena escolhem entre aproximadamente 30% do pool.

O desempenho é medido apenas pela cobertura de relações do conjunto rotulado. Nenhum modelo é treinado nesta etapa, e as conclusões não se estendem ao desempenho do VLM.

## 2. Métricas utilizadas

Todas as métricas usam a assinatura tripla (sujeito, predicado, objeto) como régua comum, inclusive para a variante com vizinhança.

- **Cobertura de assinaturas (`cov_all`)**: fração das assinaturas distintas do pool (as que aparecem em g+ ou g- de alguma imagem) presentes no conjunto rotulado.
- **Cobertura de g+ e de g- (`cov_plus`, `cov_minus`)**: a mesma fração, restrita às assinaturas que aparecem em cada papel, contando apenas quando a imagem rotulada traz a assinatura naquele papel.
- **Cobertura de relações (`F_coverage`)**: a função maximizada pelo método, soma do número harmônico das massas acumuladas. Continua crescendo depois que `cov_all` chega a 100%, pois ocorrências repetidas também somam, com valor decrescente.
- **Diagnósticos**: taxa de repetição em relação à base, repetição dentro do lote, fração do lote por preenchimento, fração de assinaturas de predicados da cauda e entropia normalizada dos predicados.

A variação entre sementes é pequena em todas as métricas de cobertura (desvio padrão de até 1,1 ponto percentual em `cov_all` e de até 2,7 nas coberturas por papel). Por isso, as tabelas apresentam apenas as médias.

## 3. Abordagem padrão em comparação com o aleatório

| | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|
| `cov_all` no ciclo 1 (1.000 imagens), padrão | 64,6% | 83,9% | 60,2% | 83,2% | 57,2% | 79,4% |
| `cov_all` no ciclo 10 (5.500 imagens), aleatório | 31,4% | 38,8% | 31,3% | 39,9% | 28,5% | 36,7% |
| Ciclo em que o padrão atinge 99% de `cov_all` | 2 | 2 | 2 | 2 | 2 | 2 |
| Maior vantagem sobre o aleatório (p.p., ciclo 2) | +83,3 | +78,7 | +83,1 | +76,8 | +83,9 | +79,0 |
| Vantagem no ciclo 10 (p.p.) | +68,6 | +61,2 | +68,7 | +60,1 | +71,5 | +63,3 |
| `F_coverage` no ciclo 10, padrão / aleatório | 3,69× | 3,15× | 3,69× | 3,08× | 4,05× | 3,36× |

Em todos os experimentos, a abordagem padrão com 1.000 imagens rotuladas cobre mais assinaturas que o aleatório com 5.500. O padrão cobre 99,5% ou mais das assinaturas do pool já no 2º ciclo (1.500 imagens), enquanto o aleatório termina os dez ciclos com 28% a 40% de cobertura. A vantagem em pontos percentuais diminui depois do 2º ciclo apenas porque o padrão já está em 100% e o aleatório continua subindo devagar.

## 4. Comparativo entre as variantes

### 4.1 Cobertura de assinaturas

`cov_all` no ciclo 1:

| Variante | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|
| Padrão (`sg_soft_triple`) | 64,6 | 83,9 | 60,2 | 83,2 | 57,2 | 79,4 |
| Regra dura (`sg_hard_triple`) | 64,2 | 84,2 | 60,1 | 83,8 | 56,7 | 79,6 |
| Escore por média (`sg_soft_mean`) | 58,4 | 77,3 | 54,1 | 77,0 | 51,1 | 72,2 |
| Vizinhança (`sg_soft_nbr`) | 24,7 | 32,5 | 23,4 | 32,6 | 22,5 | 30,3 |
| Aleatório | 13,6 | 17,3 | 13,5 | 18,7 | 11,9 | 16,7 |

`cov_all` no ciclo 10:

| Variante | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | GQA RelTR | GQA EGTR |
|---|---|---|---|---|---|---|
| Padrão | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 | 100,0 |
| Regra dura | 94,7 | 95,8 | 94,7 | 94,7 | 95,3 | 94,1 |
| Escore por média | 100,0 | 100,0 | 99,9 | 100,0 | 99,9 | 100,0 |
| Vizinhança | 82,2 | 89,3 | 82,5 | 91,1 | 70,4 | 82,9 |
| Aleatório | 31,4 | 38,8 | 31,3 | 39,9 | 28,5 | 36,7 |

### 4.2 Cobertura por papel no ciclo 10

| Variante | g+ (faixa entre os seis experimentos) | g- (faixa) |
|---|---|---|
| Padrão | 94,5% a 96,3% | 99,4% a 99,9% |
| Regra dura | 34,5% a 39,6% | 84,8% a 89,0% |
| Escore por média | 62,8% a 81,0% | 99,8% a 100,0% |
| Vizinhança | 88,6% a 91,3% | 69,3% a 90,8% |
| Aleatório | 27,5% a 40,2% | 27,9% a 38,8% |

### 4.3 Cobertura de relações (função maximizada) no ciclo 10

| Variante | COCO RelTR | COCO EGTR | VG RelTR | VG EGTR | GQA RelTR | GQA EGTR | Diferença para o padrão |
|---|---|---|---|---|---|---|---|
| Padrão | 2.111 | 1.769 | 2.202 | 1.787 | 2.329 | 1.903 | |
| Escore por média | 2.042 | 1.703 | 2.131 | 1.722 | 2.242 | 1.823 | −3,2% a −4,2% |
| Vizinhança | 1.597 | 1.434 | 1.692 | 1.488 | 1.593 | 1.464 | −16,8% a −31,6% |
| Regra dura | 989 | 757 | 1.061 | 765 | 1.130 | 803 | −51,5% a −57,8% |
| Aleatório | 573 | 562 | 597 | 580 | 575 | 567 | −68% a −75% |

A ordem das variantes em `F_coverage` é a mesma nos seis experimentos: padrão, escore por média, vizinhança, regra dura e aleatório.

### 4.4 Análise de cada variante

**Padrão (`sg_soft_triple`).** É a melhor variante em `F_coverage` e em `cov_all` em todos os experimentos, e a única que fica acima de 94% na cobertura de g+ e de g- ao mesmo tempo. No 1º ciclo, apenas 9% a 10% das assinaturas do lote já estavam na base, contra 44% a 52% no aleatório. Depois da saturação (ciclo 2), os lotes não trazem assinaturas inéditas, e o método passa a escolher imagens cujas relações têm as menores contagens, o que mantém o crescimento de `F_coverage` e da cobertura de g+.

**Escore por média (`sg_soft_mean`).** Chega aos mesmos 100% de `cov_all`, com até dois ciclos de atraso em três dos seis experimentos e 6 a 7 pontos percentuais a menos no ciclo 1. A perda em `F_coverage` é pequena (3% a 4%), mas a cobertura de g+ cai 15 a 32 pontos percentuais. A causa está na normalização. Uma imagem com uma única relação inédita de g- recebe o escore máximo (1), enquanto uma imagem com várias arestas em g+ divide a massa entre elas e tem média menor. A média favorece imagens com poucas relações e deixa de lado cenas mais ricas. Como consequência, a repetição no lote é nula no 1º ciclo e a fração de predicados da cauda é maior (0,42 a 0,48 contra 0,33 a 0,38 no padrão). Essa variante não tem a garantia de aproximação da função submodular.

**Regra dura (`sg_hard_triple`).** É equivalente ao padrão no 1º ciclo, mas trava entre 94% e 96% de `cov_all` a partir do 2º ciclo. A partir do 3º ciclo, nenhuma imagem elegível tem todas as assinaturas inéditas, entre 32 mil e 47 mil candidatas são rejeitadas por ciclo, em média, e 100% do lote passa a vir do preenchimento aleatório entre imagens inelegíveis, que não têm relações. Assim, 4.000 das 5.000 imagens escolhidas nos ciclos não acrescentam nenhuma cobertura, e `F_coverage` fica parada no valor do ciclo 2. A cobertura de g+ (34,5% a 39,6%) fica no nível do aleatório, porque imagens com g+ costumam trazer também uma relação já vista e são rejeitadas. A regra dura é a que mais diversifica predicados (entropia final de 0,67 a 0,70), mas com um conjunto rotulado bem menor em relações.

**Vizinhança de 1 salto (`sg_soft_nbr`).** Fica abaixo do padrão em `cov_all` (70% a 91% no ciclo 10) e em `F_coverage` (17% a 32% a menos), e tem a maior repetição dentro do lote (0,56 a 0,62 no ciclo 1). Em compensação, cobre 89% a 91% das assinaturas de g+, perto do padrão. Como as assinaturas com vizinhança quase nunca se repetem entre imagens, toda imagem elegível parece inédita, e o escore passa a refletir a massa total da imagem, que chega a 2 quando ela tem g+ e g-. A variante passa a preferir imagens com os dois subgrafos, sem distinguir as relações que já estão na base. Ao contrário das demais, continua trazendo assinaturas triplas inéditas até o ciclo 10 (37 a 70 por lote). A comparação é desfavorável a ela por construção, pois a régua de avaliação é a assinatura tripla, que é o que o padrão otimiza.

### 4.5 Sobreposição das seleções

Índice de Jaccard entre as imagens escolhidas nos dez ciclos (sem a base inicial), média das sementes:

| Par de variantes | Faixa entre os seis experimentos |
|---|---|
| Padrão e escore por média | 0,35 a 0,43 |
| Padrão e vizinhança | 0,26 a 0,32 |
| Padrão e regra dura | 0,06 a 0,10 |
| Qualquer variante e aleatório | 0,02 a 0,03 |

O padrão e o escore por média escolhem conjuntos parecidos, o que é coerente com coberturas finais próximas. A regra dura se separa das demais a partir do 3º ciclo, quando passa a preencher o lote com imagens inelegíveis.

## 5. Comparativo entre geradores e datasets

**RelTR e EGTR.** Os grafos do EGTR, mesmo alinhados à escala do RelTR, têm de 25% a 29% menos assinaturas distintas no pool (764 a 824 contra 1.024 a 1.161). Com um universo menor, a cobertura no ciclo 1 é maior com o EGTR (79% a 84% contra 57% a 65% no padrão), o aleatório também cobre mais (37% a 40% contra 28% a 31%), e a vantagem do padrão no ciclo 10 é menor (60 a 63 pontos percentuais contra 69 a 72). A ordem das variantes e a saturação no 2º ciclo são as mesmas nos dois geradores.

**Datasets.** COCO e VG dão resultados quase idênticos para o mesmo gerador, como já ocorria na análise das distribuições de confiança. O GQA com RelTR tem o maior universo (1.161 assinaturas) e é onde o aleatório (28,5%) e a vizinhança (70,4%) ficam mais longe do padrão.

Os resultados são consistentes nos seis experimentos. Nenhuma conclusão depende de um dataset ou gerador específico.

## 6. Outros diagnósticos

| Diagnóstico | Padrão | Regra dura | Escore por média | Vizinhança | Aleatório |
|---|---|---|---|---|---|
| Repetição em relação à base, ciclo 1 | 0,09 a 0,10 | 0 | 0 | 0,27 a 0,30 | 0,44 a 0,52 |
| Repetição dentro do lote, ciclo 1 | 0,14 a 0,17 | 0 | 0 | 0,56 a 0,62 | 0,34 a 0,40 |
| Predicados da cauda no lote, ciclo 1 | 0,33 a 0,38 | 0,43 a 0,49 | 0,42 a 0,48 | 0,16 a 0,23 | 0,12 a 0,18 |
| Entropia dos predicados, ciclo 10 | 0,57 a 0,63 | 0,67 a 0,70 | 0,61 a 0,65 | 0,44 a 0,57 | 0,46 a 0,51 |
| Fração do lote por preenchimento, ciclos 3 a 10 | 0 | 1,00 | 0 | 0 | 1,00 (por definição) |
| Tempo de seleção por ciclo | 0,15 a 0,25 s | 0,02 s | 0,28 a 0,55 s | 0,04 a 0,06 s | menos de 0,01 s |

Todas as variantes por grafos de cena aumentam a presença de predicados raros em relação ao aleatório, exceto a vizinhança, que fica próxima dele. O custo computacional da seleção é desprezível em todas.

## 7. Limitações e cuidados de interpretação

1. **Saturação precoce.** O universo de assinaturas tem entre 764 e 1.161 elementos, e o orçamento de 500 imagens por ciclo o esgota no 2º ciclo. Nos ciclos 3 a 10, `cov_all` não distingue o padrão do escore por média, e apenas `F_coverage` e as coberturas por papel continuam informativas.
2. **Régua de avaliação.** As métricas usam a assinatura tripla, que é o objeto otimizado pelo padrão. A comparação favorece o padrão por construção, sobretudo em relação à vizinhança, cujo objetivo é outro.
3. **Cobertura não é desempenho.** As métricas medem a diversidade de relações do conjunto rotulado. O efeito sobre o VLM depende da etapa de treinamento, que não faz parte deste repositório.
4. **Garantia teórica.** A garantia de `(1 − 1/e)` vale apenas para o padrão. O escore por média e a regra dura não a têm.
5. **Sementes.** Foram usadas três sementes. A variação entre elas é pequena, mas não há teste estatístico formal.

## 8. Conclusões

- A abordagem padrão é a melhor em todos os seis experimentos. Com 1.000 imagens rotuladas, cobre mais relações que o aleatório com 5.500, e cobre praticamente todas as relações do pool com 1.500 imagens.
- O escore por média chega à mesma cobertura de assinaturas, mas cobre bem menos relações de alta confiança (g+), por favorecer imagens com poucas relações.
- A regra dura funciona apenas no 1º ciclo. A partir do 3º, todo o orçamento vai para imagens sem relações, o que torna essa variante inadequada com o orçamento usado.
- A vizinhança de 1 salto torna as assinaturas quase únicas, perde a noção de repetição e fica entre o padrão e o aleatório na régua tripla.
- A ordem das variantes é a mesma para RelTR e EGTR e para COCO, VG e GQA.

## Figuras de cada experimento

Curvas de cobertura (`cobertura.png`) e cobertura no último ciclo (`cobertura_final.png`):

- [COCO, RelTR](coco_reltr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura.png) e [final](coco_reltr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura_final.png)
- [COCO, EGTR](coco_egtr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura.png) e [final](coco_egtr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura_final.png)
- [VG, RelTR](vg100k_reltr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura.png) e [final](vg100k_reltr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura_final.png)
- [VG, EGTR](vg100k_egtr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura.png) e [final](vg100k_egtr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura_final.png)
- [GQA, RelTR](gqa_reltr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura.png) e [final](gqa_reltr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura_final.png)
- [GQA, EGTR](gqa_egtr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura.png) e [final](gqa_egtr_tau0.8_bw0.2_c10_b500_i500/figuras/cobertura_final.png)
