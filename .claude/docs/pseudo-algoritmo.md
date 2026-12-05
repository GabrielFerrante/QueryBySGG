# Seleção de amostras por novidade relacional em grafos de cena

Documento de referência para a implementação da estratégia de seleção no repositório de cálculo. Descreve o pseudo-código e o cálculo de cada etapa. A estratégia não executa o VLM, depende apenas dos grafos de cena e das contagens de relações da base rotulada.

## 1. Visão geral

A cada ciclo, a estratégia escolhe um lote de `B` imagens do conjunto não rotulado. O critério é a **novidade das relações** da imagem em relação ao conjunto rotulado e ao lote já em construção.

1. Cada imagem tem um grafo de cena, com uma confiança por aresta, gerado uma única vez por um modelo pré-treinado e congelado.
2. De cada grafo são extraídos até dois sub-grafos: `g+` (relações de alta confiança) e `g-` (uma relação de confiança intermediária).
3. Cada aresta recebe uma **assinatura** (a tripla sujeito, predicado, objeto), um **peso** e, por imagem, uma **massa** por assinatura.
4. A base rotulada e o lote têm **contagens** de assinaturas.
5. O **escore** da imagem soma o ganho de novidade de cada assinatura, que diminui à medida que a relação se repete.
6. O lote é construído de forma gulosa: escolhe-se a imagem de maior escore, atualiza-se a contagem do lote e recalculam-se os escores.

## 2. Notação

| Símbolo | Significado |
|---|---|
| `U` | conjunto não rotulado (pool) do ciclo |
| `R` | base rotulada, formada pelas imagens já aceitas |
| `B` | orçamento do ciclo (tamanho do lote) |
| `tau_plus` | limiar de `g+` (padrão 0,80, fixo) |
| `tau_minus` | limite inferior da faixa de `g-` (padrão 0,60) |
| `c(e)` | confiança da aresta `e` |
| `sigma(e)` | assinatura da aresta `e` (texto da tripla) |
| `S(I)` | sub-grafos da imagem `I` (`g+` e `g-`) |
| `w(e)` | peso da aresta `e` |
| `m_I(sigma)` | massa que a imagem `I` coloca na assinatura `sigma` |
| `A(I)` | assinaturas distintas de `I`, isto é, aquelas com `m_I(sigma) > 0` |
| `n_R(sigma)` | contagem de `sigma` na base rotulada |
| `n_B(sigma)` | contagem de `sigma` no lote em construção |
| `n(sigma)` | `n_R(sigma) + n_B(sigma)` |
| `C`, `D` | candidatas elegíveis e inelegíveis de `U` |

## 3. Parâmetros

| Parâmetro | Padrão | Observação |
|---|---|---|
| `tau_plus` | 0,80 | fixo em todos os experimentos |
| `tau_minus` | 0,60 | ablação: larguras de faixa de 10 a 40 pontos, faixas disjuntas e controle sem faixa (`tau_minus = 0`) |
| `B` | definido no experimento | orçamento por ciclo |
| `seed` | 42, 43, 44 | sementes mestras, com sorteios derivados e variáveis com o índice do ciclo |
| `score_mode` | `sum` | ablação: `mean` |
| `penalty` | `soft` | ablação: `hard` |
| `counts` | `incremental` | ablação: `static` (contagens só da base, sem atualização no lote) |
| `signature` | `triple` | ablação: tripla com vizinhança de um salto |

## 4. Cálculo por etapa

### Etapa 0: pré-processamento (uma vez, antes do primeiro ciclo)

Tudo o que depende apenas do grafo de cena é calculado uma vez e guardado. A elegibilidade de uma imagem, os pesos e as massas não mudam ao longo dos ciclos. Só precisam ser recalculados se `tau_plus`, `tau_minus` ou o gerador de grafos mudarem.

#### 4.1 Extração dos sub-grafos

Para cada imagem, com arestas `E_I` e confianças `c(e)`:

- **Sem arestas** (`E_I` vazio): não há sub-grafo, e a imagem é **inelegível**.
- **Uma única aresta `e`:**
  - se `c(e) >= tau_minus`, a aresta é `g+`, mesmo que esteja dentro da faixa de `g-`;
  - se `c(e) < tau_minus`, a imagem é descartada e é **inelegível**.
- **Duas ou mais arestas:**
  - `g+` é o conjunto de todas as arestas com `c(e) >= tau_plus`;
  - `g-` é a aresta de **menor** confiança entre as que satisfazem `tau_minus <= c(e) < tau_plus`;
  - a imagem é elegível se tem `g+` ou `g-`, isto é, se `S(I)` não é vazio.
- Arestas com `c(e) < tau_minus` são descartadas, por serem provável ruído do gerador.
- Empate na menor confiança de `g-`: sorteio fixo por imagem, com a semente, feito uma única vez, para o conjunto de assinaturas ser constante.

#### 4.2 Assinatura

`sigma(e)` é o texto da tripla `(sujeito, predicado, objeto)`. Duas imagens compartilham uma relação quando têm a mesma assinatura. Na ablação de vizinhança de um salto, a assinatura é ampliada com as arestas adjacentes aos nós da tripla.

#### 4.3 Pesos

- `g-` contribui com uma única aresta, de peso 1.
- Em `g+`, o peso de cada aresta é guiado pela confiança:

```
w(e) = c(e) / soma_{e' em g+} c(e')
```

Os pesos de `g+` somam 1, assim como o peso de `g-`. A novidade de `g+` é, portanto, a média das novidades das suas arestas ponderada pela confiança.

#### 4.4 Massa

```
m_I(sigma) = min(1, soma_{e : sigma(e) = sigma} w(e))
```

O limite 1 evita que a imagem conte mais de uma vez por repetir a assinatura em `g+` e em `g-`. `A(I)` é o conjunto das assinaturas com massa positiva.

### Etapa 1: contagens da base rotulada

```
n_R(sigma) = soma_{I em R} m_I(sigma)
```

Calculada no início da seleção a partir de `R`. `n_R` fica **fixa** durante a construção do lote.

### Etapa 2: número harmônico com interpolação linear

`H_0 = 0` e `H_k = 1 + 1/2 + ... + 1/k`. Para um argumento real `x >= 0`, com `k = floor(x)`:

```
H(x) = H_k + (x - k) / (k + 1)
```

O piso `k` apenas escolhe o intervalo em que `x` está. `H` é contínua, crescente e côncava, e coincide com `H_k` nos inteiros. Os valores `H_k` são pré-calculados em uma tabela.

### Etapa 3: ganho e escore

Ganho de novidade de uma assinatura:

```
ganho_I(sigma | n) = H(n(sigma) + m_I(sigma)) - H(n(sigma))
```

Com massa 1 e contagem inteira, o ganho vale `1 / (1 + n(sigma))`. O escore da imagem é

```
s(I | n) = soma_{sigma em A(I)} ganho_I(sigma | n)        (score_mode = sum)
s(I | n) = (1 / |A(I)|) * soma ...                         (score_mode = mean)
```

com `n = n_R + n_B`. O escore por soma é o principal, porque é o ganho marginal exato da função de cobertura abaixo.

### Etapa 4: construção gulosa do lote

A cada passo escolhe-se a candidata de maior escore, soma-se a massa dela a `n_B` e os escores são recalculados com a nova contagem. Isso rebaixa as imagens que repetem relações recém-escolhidas. Se as candidatas acabam antes de `B`, o lote é completado por sorteio entre as inelegíveis.

### Etapa 5: atualização depois do balanceamento

O lote selecionado passa pelo balanceamento, que pode retirar imagens. A contagem `n_R` do ciclo seguinte é calculada **somente** com as imagens **aceitas** pelo balanceamento. O `n_B` do fim da seleção inclui as imagens retiradas e não deve ser reaproveitado. As imagens retiradas permanecem em `U`. As imagens aceitas saem de `U` e entram em `R`.

## 5. Pseudo-código

### 5.1 Pré-processamento (uma vez)

```
funcao precomputar(imagens, tau_plus, tau_minus, seed):
    para cada imagem I em imagens:
        arestas <- grafo_de_cena(I)            # lista de (sujeito, predicado, objeto, c)
        (g_mais, g_menos) <- extrair_subgrafos(arestas, tau_plus, tau_minus, seed)
        se g_mais vazio e g_menos vazio:
            elegivel[I] <- falso
            A[I] <- {}
            continuar
        elegivel[I] <- verdadeiro
        w <- pesos(g_mais, g_menos)
        m[I][sigma] <- min(1, soma dos w(e) com sigma(e) = sigma)   # para cada sigma
        A[I] <- {sigma : m[I][sigma] > 0}
    retornar elegivel, A, m
```

```
funcao extrair_subgrafos(arestas, tau_plus, tau_minus, seed):
    se |arestas| = 0:
        retornar (vazio, vazio)
    se |arestas| = 1:
        e <- arestas[0]
        se c(e) >= tau_minus:
            retornar ([e], vazio)              # aresta unica vira g+
        senao:
            retornar (vazio, vazio)            # descartada, imagem inelegivel
    g_mais <- [e em arestas com c(e) >= tau_plus]
    faixa  <- [e em arestas com tau_minus <= c(e) < tau_plus]
    se faixa nao vazia:
        g_menos <- [aresta de menor c(e) em faixa]    # empate: sorteio fixo por imagem
    senao:
        g_menos <- vazio
    retornar (g_mais, g_menos)
```

```
funcao pesos(g_mais, g_menos):
    soma_c <- soma de c(e) para e em g_mais
    para cada e em g_mais:  w[e] <- c(e) / soma_c
    para cada e em g_menos: w[e] <- 1
    retornar w
```

### 5.2 Funções auxiliares

```
# Tabela harmonica: Hk[0] = 0, Hk[k] = Hk[k-1] + 1/k
funcao H(x):
    k <- piso(x)
    retornar Hk[k] + (x - k) / (k + 1)

funcao escore(I, n, score_mode):
    s <- 0
    para cada sigma em A[I]:
        s <- s + H(n[sigma] + m[I][sigma]) - H(n[sigma])
    se score_mode = "mean":
        s <- s / |A[I]|
    retornar s
```

### 5.3 Seleção de um lote (por ciclo)

```
funcao selecionar_lote(U, n_R, B, seed_ciclo, params):
    C <- [I em U com elegivel[I]]
    D <- [I em U sem elegivel[I]]
    n_B <- tabela com valor 0 para toda sigma
    lote <- []

    # chave de desempate sorteada uma vez por candidata, com a semente do ciclo
    chave[I] <- sorteio(seed_ciclo, I)   para cada I em C

    enquanto |lote| < B e C nao vazio:
        n <- n_R + n_B
        se params.penalty = "hard":
            C_validas <- [I em C com n[sigma] = 0 para toda sigma em A[I]]
            se C_validas vazio: parar o laco
        senao:
            C_validas <- C
        I_estrela <- argmax sobre I em C_validas de (escore(I, n), chave[I])
        lote <- lote + [I_estrela]
        C <- C sem I_estrela
        para cada sigma em A[I_estrela]:
            n_B[sigma] <- n_B[sigma] + m[I_estrela][sigma]

    se |lote| < B:
        lote <- lote + amostra_aleatoria(D, B - |lote|, seed_ciclo)
    retornar lote
```

Variante `counts = static`: o escore de cada candidata é calculado uma única vez com `n = n_R`, e o lote é formado pelas `B` candidatas de maior escore, mantendo a regra de desempate e de preenchimento.

### 5.4 Atualização depois do balanceamento

```
funcao atualizar_base(n_R, U, lote, aceitas):
    # aceitas = imagens do lote que o balanceamento manteve
    para cada I em aceitas:
        para cada sigma em A[I]:
            n_R[sigma] <- n_R[sigma] + m[I][sigma]
    U <- U sem aceitas             # as retiradas pelo balanceamento permanecem em U
    retornar n_R, U
```

### 5.5 Versão acelerada (guloso preguiçoso)

O ganho de uma assinatura só diminui conforme a contagem cresce. Por isso o escore de uma candidata nunca aumenta, e valores antigos são limites superiores válidos. O resultado é idêntico ao da versão simples (Minoux, 1978).

```
funcao selecionar_lote_preguicoso(U, n_R, B, seed_ciclo):
    heap <- fila de prioridade com (escore(I, n_R), chave[I], I) para I em C
    n_B <- tabela com valor 0
    lote <- []
    enquanto |lote| < B e heap nao vazio:
        (s_antigo, chave_I, I) <- retirar o maior de heap
        s_novo <- escore(I, n_R + n_B)
        se heap vazio ou (s_novo, chave_I) >= maior (s, chave) de heap:
            lote <- lote + [I]
            atualizar n_B com as massas de I
        senao:
            inserir (s_novo, chave_I, I) em heap
    completar o lote com sorteio entre D, se necessario
    retornar lote
```

## 6. Propriedades

A função de cobertura que a estratégia maximiza, com `T` um conjunto de imagens:

```
F(T) = soma_sigma [ H(n_R(sigma) + soma_{I em T} m_I(sigma)) - H(n_R(sigma)) ]
```

- `F` é **monótona e submodular**. O argumento de `H` é uma soma de massas não negativas e fixas, `H` é côncava e crescente, e a soma de funções submodulares é submodular.
- O ganho marginal de acrescentar `I*` a um lote `B` é `F(B + {I*}) - F(B) = s(I* | n)`, com `n = n_R + n_B`. Logo, o algoritmo guloso com o escore por soma maximiza `F` com restrição de cardinalidade `B`.
- Para esse problema, o conjunto obtido satisfaz `F(lote) >= (1 - 1/e) * F(otimo)` (Nemhauser, Wolsey e Fisher, 1978), com qualquer regra de desempate.
- A garantia vale para a cobertura de relações, e não para o desempenho do VLM. Ela **não** vale para o escore por média (`score_mode = mean`), que é só uma ablação.
- A prova exige que, para cada imagem, `A(I)` e as massas sejam fixas antes do laço guloso, o que é garantido pela etapa 0.

## 7. Exemplo numérico

`B = 2`, `n_R(s1) = 2`, `n_R(s2) = 0`. Candidatas:

- `A`: `s1` em `g+` (massa 1) e `s2` em `g-` (massa 1).
- `B`: apenas `s1` em `g+` (massa 1).

| Passo | Candidata | Cálculo | Escore |
|---|---|---|---|
| 1 | A | `1/(1+2) + 1/(1+0)` | 1,333 |
| 1 | B | `1/(1+2)` | 0,333 |

`A` é escolhida e `n_B(s1) = 1`, `n_B(s2) = 1`. No passo 2, `n(s1) = 3`, e `B` vale `1/(1+3) = 0,25`. Como é a única candidata, entra no lote.

## 8. Cenários de borda

| Cenário | Comportamento |
|---|---|
| Imagem sem arestas | Inelegível, só entra no lote pelo preenchimento |
| Uma única aresta com `c >= tau_minus` | Vira `g+` |
| Uma única aresta com `c < tau_minus` | Descartada, inelegível |
| Duas ou mais arestas empatadas em `g+` | Todas entram em `g+`, com pesos proporcionais à confiança |
| Empate na menor confiança de `g-` | Sorteio fixo por imagem, com a semente |
| Mesma assinatura em `g+` e em `g-` | A massa é limitada a 1 pelo `min` |
| Candidatas esgotadas antes de `B` | Preenchimento por sorteio entre as inelegíveis |
| Imagens retiradas pelo balanceamento | Não são contadas em `n_R`, permanecem em `U` |

## 9. Diagnósticos a registrar por ciclo

- Cobertura de relações `F` do conjunto rotulado e número de assinaturas distintas cobertas, também para as estratégias que não a otimizam.
- Taxa de repetição: fração das assinaturas do lote que já existiam em `R`.
- Repetição dentro do lote: fração das assinaturas que aparecem em mais de uma imagem escolhida.
- Fração do lote que entra por preenchimento.
- Fração de imagens inelegíveis do pool, conhecida desde o primeiro ciclo.
- Tempo de seleção.

## 10. Testes sugeridos

- `|lote| <= B`, sem imagens repetidas e sem imagens de fora de `U`.
- Pesos de `g+` somam 1, e toda massa está em `(0, 1]`.
- `H(k)` coincide com o número harmônico nos inteiros, e `H` é contínua e crescente.
- O ganho é sempre não negativo e não aumenta quando a contagem cresce.
- O guloso preguiçoso e o guloso simples produzem o mesmo lote, com a mesma semente.
- Mesma semente produz o mesmo lote, e sementes diferentes alteram só os desempates.
- O exemplo numérico da seção 7 reproduz os escores 1,333, 0,333 e 0,25.
- Imagens sem arestas e imagens de uma aresta abaixo de `tau_minus` são inelegíveis.

## 11. Pontos em aberto

- **Composição de `R`:** se `n_R` reúne as bases de rótulos reais e de pseudo-rótulos ou se cada base mantém a sua contagem. Sem filtro de confiança na pseudo-rotulação, as duas bases recebem as mesmas imagens e as contagens coincidem. REPOSTA - CADA BASE MANTÉM CONTAGEM PRÓPRIA.
- **Desempate em `g-`:** o sorteio fixo por imagem é a proposta. (é fixo)
- **Faixas de `g-` para a ablação:** dependem da distribuição de confiança do gerador, que deve ser examinada antes de fixá-las. RESPOSTA - Avaliação das confianças para definir a melhor faixa, para cada dataset, com base em cada sgg, olhar o resultado da análise.
- **Vizinhança de um salto:** a definição exata da assinatura estendida ainda precisa ser fixada. RESPOSTA - Para ablação, usar somente de 1 salto por  exemplo.
