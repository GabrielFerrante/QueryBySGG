# Método de seleção por grafos de cena informativos

Especificação do que está implementado em `sgal/subgraphs.py` e `sgal/strategies.py`. A referência do método é o `pseudo-algoritmo.md`, que traz o pseudo-código, as propriedades e o exemplo numérico. Os valores entre parênteses são os padrões.

## Entrada

Para cada imagem do pool, um grafo de cena com nós (classe, pontuação) e arestas (sujeito, predicado, objeto, pontuações de sujeito, predicado e objeto). A confiança de uma aresta é o produto das três pontuações.

As confianças de todos os geradores são mantidas na escala do RelTR do mesmo dataset, na análise e na seleção. Para os demais geradores, cada confiança é trocada pelo valor de mesmo quantil na distribuição do RelTR (`align_to_reference` em `sgal/graphs.py`), com ajuste nas 50 melhores arestas de cada imagem. A ordem das arestas é preservada, e os limiares abaixo valem nessa escala.

## Subgrafos g+ e g-

Parâmetros: `tau_plus` (0,80) e `band_width` (0,20). O valor `tau_low = tau_plus - band_width` (0,60) é o chamado `tau_minus` no pseudo-algoritmo.

- **g+**: todas as arestas com `conf >= tau_plus`.
- **g-**: a aresta de menor confiança na faixa de g-. Empates são resolvidos por um sorteio fixo por imagem, com `tie_seed` (42), igual em todos os ciclos, estratégias e sementes de execução.
  - Padrão: faixa colada em g+, `[tau_low, tau_plus)`.
  - Ablação de faixa livre: `--gminus-min` (inclusivo) e `--gminus-max` (exclusivo, no máximo `tau_plus`). Cobre também as faixas disjuntas do pseudo-algoritmo.
  - Ablação sem faixa: `--band-width 0.8`, que leva `tau_low` a zero.
- **Grafo de uma única aresta**: se `conf >= tau_low`, a aresta é g+. Caso contrário, o grafo é descartado. Na ablação de faixa livre, a única aresta é sempre g+, sem depender de limiar.
- **Elegibilidade**: uma imagem é elegível se possuir pelo menos um subgrafo.

## Assinatura, pesos e massa

Uma assinatura identifica uma relação para fins de novidade.

- `triple` (caso padrão): tripla (rótulo do sujeito, predicado, rótulo do objeto).
- `triple_nbr` (ablação): tripla acrescida da vizinhança de 1 salto. É apenas um tipo de assinatura, sem limiar próprio: são vizinhas as arestas na região de g+ (`conf >= tau_plus`) ou na faixa de g- escolhida. No padrão isso equivale a `conf >= tau_low`.

Em g+, o peso de cada aresta é `c(e)` dividido pela soma das confianças de g+. A aresta de g- tem peso 1. A massa `m_I(s)` da assinatura `s` na imagem `I` é a soma dos pesos das arestas com essa assinatura, limitada a 1.

## Novidade e escore

- `n(s)`: soma das massas de `s` nas imagens do conjunto rotulado (`n_R`), que cresce a cada ciclo, mais as do lote em construção (`n_B`), atualizado a cada imagem escolhida.
- `H(x)`: número harmônico com interpolação linear, `H_k + (x - k) / (k + 1)` com `k` igual ao piso de `x`.
- Ganho da assinatura: `H(n(s) + m_I(s)) - H(n(s))`. Com massa 1 e contagem inteira, vale `1 / (1 + n(s))`.
- Escore da imagem (`score_mode`): `sum` (padrão) soma os ganhos das assinaturas distintas. `mean` (ablação) usa a média.

## Penalidade

- `soft` (caso padrão): escore acima.
- `hard`: só são pontuadas as imagens em que todas as assinaturas têm `n(s) = 0`.

## Montagem do lote

1. Guloso: a cada passo entra a imagem de maior escore. As massas dela são somadas a `n_B` e os escores são reavaliados.
2. Implementação por guloso preguiçoso (lazy greedy) com fila de prioridade. É equivalente ao guloso simples porque os escores nunca aumentam quando as contagens crescem.
3. Empates são resolvidos por ordem aleatória semeada, sorteada a cada ciclo.
4. Se o lote não puder ser completado, as vagas restantes são preenchidas por sorteio entre as imagens inelegíveis. As rejeitadas pela regra dura não entram no preenchimento, e o lote pode ficar menor que o orçamento.
5. Gancho opcional de balanceamento: imagens removidas retornam ao conjunto não rotulado e podem ser selecionadas depois.
6. As contagens da base só mudam em `commit`, após o balanceamento.
7. Ablação de contagens estáticas (`counts = static`): o escore de cada candidata é calculado uma única vez com `n = n_R`, sem `n_B`, e entram as candidatas de maior escore, com o mesmo desempate e o mesmo preenchimento.

## Variantes executadas

| nome | penalidade | assinatura | escore |
|---|---|---|---|
| `sg_soft_triple` (padrão) | soft | triple | sum |
| `sg_hard_triple` | hard | triple | sum |
| `sg_soft_mean` | soft | triple | mean |
| `sg_soft_nbr` | soft | triple_nbr | sum |
| `sg_soft_static` | soft, contagens estáticas | triple | sum |
| `random` (controle) | não se aplica | não se aplica | não se aplica |

As sementes mestras padrão de `run_experiment.py` são 42, 43 e 44, e os sorteios de cada ciclo variam com o índice do ciclo.

## Métricas de seleção

Calculadas com a assinatura de referência `triple`, fixa e independente da variante, para que a comparação seja justa.

- `F_coverage`: cobertura de relações `F` do conjunto rotulado, soma de `H` das massas acumuladas.
- `n_covered_sigs` e `cov_all`, `cov_plus`, `cov_minus`: número e fração das assinaturas do pool já cobertas.
- `n_new_sigs`: assinaturas inéditas trazidas pelo lote.
- `repeat_rate`: fração das assinaturas distintas do lote que já existiam na base.
- `intra_repeat_rate`: fração das assinaturas distintas do lote presentes em mais de uma imagem escolhida.
- `redundancy`: redundância do lote.
- `fill_frac`: fração do lote que entra por preenchimento (no controle aleatório, vale 1).
- `ineligible_frac_pool`: fração inelegível do pool não rotulado antes da seleção.
- `select_seconds`: tempo de seleção. É a única métrica que varia entre execuções iguais.
- `eligible_frac_batch`, `tail_share_batch` e `pred_entropy`: fração elegível do lote, fração de assinaturas de cauda e entropia dos predicados.

## Comparação entre variantes

- AULC: área sob a curva da métrica em função das imagens rotuladas (regra do trapézio), dividida pela extensão do eixo.
- Comparação pareada: diferença entre a proposta e cada alternativa, calculada semente a semente, na AULC e no último ciclo, com média, desvio padrão amostral e o número de sementes em que a proposta é melhor (`figuras/comparacao_pareada.csv`).
