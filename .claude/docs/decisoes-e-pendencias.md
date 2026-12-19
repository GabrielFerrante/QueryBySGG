# Decisões adotadas, pontos a confirmar e limitações

## Parâmetros do método confirmados (03/12/2026)

Regra de escopo: só são implementadas as opções pedidas na proposta. Uma ablação nova depende de pedido explícito.

| item | decisão | como configurar |
|---|---|---|
| Limiar de g+ | valor fixo, padrão 0,80, inclusive | `--tau-plus` |
| Faixa de g- padrão | colada em g+, 20 pontos percentuais abaixo: [0,60; 0,80) | `--band-width 0.2` |
| Faixa de g- livre (ablação futura) | limite inferior inclusivo e limite superior exclusivo, desligada por padrão | `--gminus-min` e `--gminus-max` |
| g- sem faixa (ablação) | usa sempre a aresta de menor confiança | `--band-width` igual a `--tau-plus` (0.8 no padrão) |
| Orçamento do ciclo | valor inteiro fixo | `--budget` (padrão 500) |
| Escore da imagem | soma, que é o ganho marginal (padrão), ou média (ablação) | `sg_soft_triple` e `sg_soft_mean` |
| Penalização | sempre há penalização: suave (padrão) ou dura (ablação) | `sg_soft_triple` e `sg_hard_triple` |
| Contagem de assinaturas | soma das massas no conjunto rotulado, que cresce a cada ciclo, e no lote em construção | sem opção |
| Assinatura do subgrafo | tripla (padrão) ou vizinhança de 1 salto (ablação) | `sg_soft_triple` e `sg_soft_nbr` |
| Confiança da aresta | produto sujeito x predicado x objeto | sem opção |
| Escala entre geradores | confianças levadas à escala do RelTR do mesmo dataset, na análise e na seleção | `--align-ref` na seleção, `--align-to reltr` (padrão) na análise |

- A faixa padrão é medida em pontos percentuais (0,80 menos 0,20 resulta em 0,60), e não como 20% de 0,80. Uma confiança de 0,60 ou de 0,7999 pertence à faixa, e uma de 0,80 pertence a g+.
- g+ reúne todas as arestas com `conf >= tau_plus`, com pesos proporcionais à confiança.
- Em um grafo de uma única aresta, ela é g+ se `conf >= tau_plus - band_width`, mesmo estando dentro da faixa de g-. A exceção é a faixa livre, descrita abaixo.
- O lote pode ficar menor que o orçamento quando o pool se esgota, quando o balanceamento retira imagens ou quando a regra dura não encontra inelegíveis suficientes para o preenchimento.
- Cada ablação de escore, penalização ou assinatura altera um único fator do caso padrão. A faixa de g- é configurada por execução e vale para todas as variantes dela.

### Faixa livre de g- (regras confirmadas)

1. O limite superior não pode passar de `tau_plus`. Arestas entre o limite superior e `tau_plus` ficam fora dos dois subgrafos.
2. Em um grafo de uma única aresta, ela é aproveitada sem depender de limiar. É registrada como g+, o papel que tem na regra padrão, com massa 1.
3. A vizinhança de 1 salto é apenas um tipo de assinatura. São vizinhas as arestas na região de g+ (`conf >= tau_plus`) ou na faixa de g- escolhida.

g- sem faixa pode ser executado com `--band-width 0.8` ou com `--gminus-min 0`, que produzem o mesmo resultado.

### Opções removidas em 03/12/2026

Sem penalização (`sg_none_triple`), contagens estáticas (`sg_soft_static`, a variante `counts = static` do pseudo-algoritmo, restabelecida em 18/12/2026, ver "Comparações e análise estatística"), assinatura por categorias (`sg_soft_cat`, `--category-map`), `top1` (`--gplus-mode`), filtro próprio de vizinhança (`neighbor_min_conf`) e os modos de confiança `geomean`, `predicate` e `min` (`--conf-mode`). Comandos que usam essas opções passam a terminar em erro. Os relatórios gravados antes em `analysis/` continuam com os mesmos números, mas os novos JSON não têm mais a chave do modo de confiança.

## Escala das confianças entre geradores (decidido em 03/12/2026)

As escalas de confiança são mantidas iguais em todo o repositório. A escala comum é a do RelTR do mesmo dataset.

- **Motivo**: com `tau_plus = 0,80` e `band_width = 0,20`, nenhuma imagem do EGTR é elegível na escala original, enquanto o RelTR tem g+ em 5,0% das imagens e 30,5% elegíveis (COCO). A causa é o escore do predicado do EGTR, baixo por construção (ver Resultados).
- **Método**: mapeamento de quantis (classe `QuantileAligner`, função `align_to_reference` em `sgal/graphs.py`), aplicado em `SceneGraphStore.confidences`. É ajustado com as 50 melhores arestas de cada imagem, e não com todas, porque o EGTR guarda 100 arestas por imagem e o RelTR cerca de 75, e a cauda extra de baixa confiança inflaria as melhores arestas do EGTR. A ordem das arestas é preservada. Os shards não são alterados, e os grafos do RelTR não mudam.
- **Seleção**: `run_experiment.py` exige em `--align-ref` os grafos do RelTR do mesmo dataset quando `--graphs` vem de outro gerador, e não há opção para desligar. O `config.json` registra o gerador, o dataset, `aligned_to` e `align_topk`. No uso programático, `align_to_reference` precisa ser chamada antes de `run_experiments`.
- **Análise**: `--align-to reltr` é o padrão de `analyze_distributions.py`, com o mesmo ajuste (`--align-topk 50`). As opções `--align-to ""` e `--align-topk` continuam existindo para a análise, e valores diferentes do padrão geram relatórios em escala diferente da usada na seleção.
- **Ajuste**: usa os grafos de todas as imagens do dataset e nenhum rótulo.
- **Limite**: não é uma calibração de probabilidade. Só os limiares na faixa alta de confiança (acima de 0,4) têm o mesmo significado nos dois geradores (ver Resultados). Nas ablações com faixa livre baixa ou sem faixa, a comparação entre geradores não é equivalente.
- **Alternativas não adotadas**: limiar próprio por gerador (por exemplo `tau_plus = 0,05` no EGTR) e a transformação potência `c^0,13`, que deixa g+ em 0,6%.
- **Resultados anteriores**: seleções com grafos do EGTR feitas sem alinhamento devem ser refeitas.

## Modelos de SGG adicionais (06/12/2026)

Foi pedido acrescentar à raiz do repositório o MSDN, o Graph R-CNN e o Pix2Grp e configurar os scripts para aceitá-los. Os três foram clonados na raiz (do ramo padrão, sem versão fixa) e constam do `.gitignore`. O Pix2Grp e o Graph R-CNN foram integrados. A pasta do MSDN foi excluída pelo usuário e o modelo não será integrado.

- **Pix2Grp** (`--sgg pix2grp`, `sgal/sgg/pix2grp.py`): usa os pesos `vg_sgg.pth` (Hugging Face, cerca de 920 MB, baixados se faltarem) e o vocabulário do VG150, idêntico ao das listas do repositório (150 objetos e 50 predicados, na mesma ordem). A conversão da predição e o contrato de chamada foram verificados com modelo substituto. A execução real foi feita no Windows, sem WSL, no ambiente `egtr-eval` (Python 3.8.20, PyTorch 2.0.1 com CUDA 11.8, torchvision 0.15.2, `transformers` 4.29.2, `timm` 0.4.12, `peft` 0.5.0 e NumPy 1.24.4), sem a instalação completa do `requirements_pix2sgg.txt`. O `peft` precisa ser anterior ao 0.10, pois o repositório importa `prepare_model_for_int8_training`, e o `lavis.models` também importa `cv2` (`opencv-python-headless` 4.8.1.78). Um teste com 2 imagens do GQA gerou 100 relações por imagem, com escores acima de 1 (reforço do rótulo gerado), de modo que o alinhamento ao RelTR continua obrigatório. A geração em larga escala ainda não foi executada. **Velocidade** (RTX 3060, lote 4): o repositório gera em 36 segmentos de 32 tokens (`max_len` 1024) devolvendo atenções e estados ocultos a cada passo, e o tempo por lote é praticamente constante em 2, 3 e 4 imagens (custo por passo, não por imagem). O baseline levou 38 s por lote (0,11 img/s). O adaptador passou a converter o modelo inteiro para fp16 (`half=True`, em `_half_model`), sem alterar o repositório. Ficam em fp32 a cabeça de regressão das caixas (`pos_adapter`), o NMS e os escores enviados ao pós-processamento (a amostragem com `multinomial` roda na CPU, sem suporte a meia precisão). Resultados em lote de 4: 22,4 s (0,18 img/s) e 3,6 GB, com a mesma distribuição de confianças da versão com autocast só no decodificador (mediana 0,918 e p90 5,54 contra 0,917 e 5,54). Por lote: 6 imagens, 25,2 s (0,24 img/s, 5,1 GB), 8 imagens, 29,7 s (0,27 img/s, 6,6 GB), 10 imagens, 41,3 s (0,24 img/s, 8,1 GB, sem folga na VRAM). Lotes de 12 ou mais passam dos 8 GB e ficam muito lentos. O exemplo usa `--batch-size 6`, e 8 é o máximo razoável. Reduzir `max_len` acelera quase linearmente (512: 0,32 img/s; 256: 0,63 img/s), mas muda os grafos (a mediana da confiança cai de 0,92 para 0,32 em 512, e as relações de alta confiança diminuem), e o YAML de avaliação do VG fechado (`rel_det_vg_pgsg_eval.yaml`) usa 1024. **Decisão**: o adaptador passou a usar `max_len` = 768 por padrão (27 segmentos em vez de 36), valor que o repositório adota nas configurações de vocabulário aberto (`rel_det_vg_pgsg_eval_ov*.yaml`). Isso difere da avaliação publicada para o `vg_sgg.pth`, então os grafos gerados com 768 não são equivalentes aos de 1024 e não devem ser misturados na mesma pasta `--out`. O `min_len` (768) não tem efeito, pois o `generate` do modelo usa um mínimo fixo de 24 tokens por segmento.
- **Escores do Pix2Grp**: o pós-processamento do repositório multiplica por 5 o escore da entidade e por 2 o do predicado rotulado pela geração, então os escores não são probabilidades e o produto pode passar de 1. Os valores do modelo são guardados sem alteração, e a escala é resolvida pelo alinhamento ao RelTR, obrigatório na seleção para qualquer gerador diferente do RelTR.
- **Amostragem**: a geração amostra tokens. A semente é fixada no início de cada lote (`--seed`), e o grafo de uma imagem depende das demais imagens do lote, como no EGTR.
- **MSDN descartado**: o código era Python 2 (18 dos 48 arquivos `.py`) com extensões CUDA próprias, e a pasta foi excluída pelo usuário.
- **Graph R-CNN** (`--sgg graphrcnn`, `sgal/sgg/graphrcnn.py`, decidido em 06/12/2026): só a variante `sg_baseline`, com os pesos `ckpt/sg_baseline_ckpt.pth` fornecidos pelo usuário (sem download automático, `--checkpoint` obrigatório fora de `sgg_models/`). O `sg_imp` não é usado e o `faster_rcnn_ckpt.pth` é dispensável, pois o checkpoint do baseline já traz detector e cabeçote de relações. O código de `Graph-RCNN/` **não foi alterado**. O porte é feito em tempo de execução, por substitutos injetados antes da importação: `lib.scene_parser.rcnn._C` (NMS, RoIAlign e RoIPool do `torchvision.ops`, em lugar da extensão CUDA que não compila no PyTorch atual), `torch._six`, `_download_url_to_file`, `numpy.float` (restaurado só durante a construção do modelo) e um ajuste de `BoxList.add_field` que leva os campos tensoriais ao dispositivo das caixas (o repositório indexa tensores da CPU com índices da GPU, o que o PyTorch antigo aceitava). Os nomes do checkpoint são remapeados (`module.` e `roi_heads.relation.*` para `rel_heads.rel_predictor.*`), e as 583 chaves coincidem com as do modelo (`strict=True`). O carregamento usa `weights_only=True`. Dependências novas: `yacs` e `easydict`, usadas pelo próprio repositório.
- **Saída do Graph R-CNN**: até 64 detecções por imagem e, para cada par ordenado, o predicado de maior probabilidade sem o fundo. A aresta é ordenada por sujeito x predicado x objeto, como em `SceneParser._post_processing`, e ficam as `--topk` primeiras. As probabilidades são baixas (por exemplo, predicado 0,17 numa imagem de zebras) e o modelo costuma produzir os dois sentidos do mesmo par (zebra has head, head has zebra). A escala é resolvida pelo alinhamento ao RelTR, como nos demais geradores.
- **Verificação do Graph R-CNN**: foram executadas imagens reais do COCO na RTX 3060, e os grafos são coerentes (zebra has head/leg/ear), as primeiras arestas de uma imagem coincidem entre lote de 1 e de 2, e `generate_graphs.py` gerou um store de 6 imagens. Não foi feita comparação numérica com o código original em PyTorch 1.0 (o ambiente antigo não existe aqui), então a equivalência dos operadores do `torchvision` (`roi_align` com `aligned=False`) e a ordem dos 150 rótulos (padrão do VG150, a lista não está no repositório) são hipóteses, apoiadas só na coerência dos grafos. Desempenho: `--batch-size 2` leva cerca de 1,1 s por imagem e 5 GB, e `--batch-size 8` chega a 12 GB (a memória da GPU é saturada). O código do repositório imprime "Number of proposals ... too small" quando uma imagem tem poucas detecções.
- **Ambiente local**: a GPU é uma RTX 3060 (capacidade 8.6). O ambiente padrão do repositório é o `sg` (`C:\Anaconda\envs\sg`, PyTorch 2.10.0 com CUDA 12.8, torchvision 0.25.0, NumPy 2.4, com `yacs` e `easydict`), e o segundo é o `egtr-eval`, recriado com Python 3.8 para o Pix2Grp (a configuração anterior, com Python 3.12 para o EGTR, foi substituída, e o `pip freeze` dela está em `C:\Users\Gabriel\.conda\envs\egtr-eval.freeze_antes_pix2grp.txt`). O EGTR passou a ser executado no `sg`. O Graph R-CNN foi executado no `sg` com 6 imagens do COCO, sem compilar nada. A suíte `pytest` foi executada no ambiente `ragded`, pois o `sg` não tem `pytest`. O Pix2Grp roda no `egtr-eval`.
- **Escopo**: o `CLAUDE.md` ainda cita dois modelos de SGG (RelTR e EGTR) e precisa ser atualizado.
- **Verificação dos modelos nos demais scripts**: sem `only`, `ensure_sgg_assets` verifica só RelTR e EGTR. Pix2Grp e Graph R-CNN só são preparados por `generate_graphs.py --sgg pix2grp` ou `--sgg graphrcnn`.

## Treino e avaliação por ciclo (14/12/2026)

Foi pedido treinar modelos sobre a base rotulada, o que amplia o escopo anterior (seleção sem modelo). A seleção continua sem modelo e não conhece o oráculo. Script: `scripts/train_active_learning.py`. Módulo: `sgal/training.py`.

| item | decisão | como configurar |
|---|---|---|
| Modelos | ResNet-50 (`IMAGENET1K_V1`) na classificação e CLIP ViT-B/16 (`openai/clip-vit-base-patch16`, pelo `transformers`) no contrastivo | pelo `--dataset` |
| Datasets | `nabirds` e `catsdogs` (classificação), `vg` e `gqa` (contrastivo) | `--dataset` |
| Quando treinar | em cada ciclo (0 é a base inicial), do zero a partir dos pesos pré-treinados, com as imagens rotuladas até o ciclo. O ciclo 0 é treinado uma vez por semente, pois a base inicial é a mesma entre as estratégias | sem opção |
| Ciclos, orçamento e base inicial | 10, 500 e 1000 | `--cycles`, `--budget`, `--init-size` |
| Base inicial | balanceada entre as classes na classificação (uma imagem por classe por rodada, em ordem sorteada, até completar), aleatória no contrastivo | sem opção |
| Estratégias treinadas | `sg_soft_triple` e `random` por padrão. Ablações: `sg_hard_triple`, `sg_soft_mean`, `sg_soft_nbr` | `--variants` |
| Limiares | os mesmos de `run_experiment.py`: g+ em 0,80 e g- em [0,60; 0,80) | `--tau-plus`, `--band-width`, `--gminus-min`, `--gminus-max` |
| Gerador de grafos | RelTR por padrão. Os demais são alinhados à escala do RelTR com `<dataset>_reltr` | `--sgg`, `--graphs-root` |
| Teste | em todos os datasets, 5000 imagens sorteadas de todo o dataset com semente 0, fixas entre ciclos, estratégias e sementes, fora do pool. A divisão oficial do NABirds não é usada | `--test-size` |
| Texto do VG | descrições de região concatenadas com `. `: as 5 primeiras se couberem em 77 tokens do CLIP, senão as 4 primeiras | sem opção |
| Texto do GQA | pares `"<pergunta> <resposta>"` dos arquivos balanceados com resposta (train, val e testdev), com a mesma regra de 5 ou 4. Escolha do usuário entre grafo anotado do GQA, regiões do VG e perguntas e respostas | `--gqa-questions` |
| Métricas | classificação: acurácia, top-5, acurácia balanceada, precisão macro e F1 macro. Contrastivo: R@1, R@5 e R@10 nos dois sentidos e a média das seis. Mais as métricas de cobertura do mesmo ciclo (`cov_all`, `cov_plus`, `cov_minus`, `F_coverage`, `n_covered_sigs`, `pred_entropy`) | sem opção |

- **Hiperparâmetros da ResNet-50**: SGD com momento 0,9, taxa 0,01, decaimento de pesos 1e-4, lote 64, 30 épocas, cosseno, recorte aleatório de 224 com espelhamento, teste com 256 e recorte central de 224, precisão mista.
- **Hiperparâmetros do CLIP**: AdamW com taxa 1e-5, betas (0,9, 0,98), eps 1e-6, decaimento 0,1 só nos pesos com duas ou mais dimensões, lote 64, 10 épocas, aquecimento de até 500 passos (no máximo 10% do total) e cosseno, temperatura limitada a 100, recorte aleatório de escala 0,9 a 1, precisão mista. `--epochs`, `--batch-size` e `--lr` alteram os dois modelos.
- **Texto cortado**: se nem as 4 primeiras descrições couberem em 77 tokens, o tokenizador corta o texto. A regra não desce para 3.
- **Pool**: imagens ilegíveis e, no contrastivo, imagens sem texto (no GQA, as dos splits test e challenge, sem resposta) ficam fora do pool e do teste. O pool é recortado do store (`SceneGraphStore.subset`), e a renumeração das linhas muda a chave do sorteio de empates de g- em relação a `run_experiment.py`. A cobertura é medida sobre o pool, sem o teste.
- **Retomada**: `train_<variante>_seed<s>_c<ciclo>.json` é reaproveitado só com os mesmos hiperparâmetros e as mesmas imagens de treino e teste.
- **Reprodutibilidade do treino**: a semente fixa a inicialização da cabeça e a ordem dos lotes, mas o cuDNN e a precisão mista não são determinísticos, e o treino repetido pode variar um pouco.
- **Empates na recuperação**: contam a favor do par correto, o que pode inflar o R@K no GQA, onde textos iguais (por exemplo, perguntas genéricas com a mesma resposta) aparecem em imagens diferentes.
- **NABirds**: não estava em disco na implementação. O leitor segue o formato oficial (`images.txt`, `image_class_labels.txt`, `classes.txt`) e não foi executado com os arquivos reais. Os grafos de NABirds e Dogs vs. Cats ainda precisam ser gerados (`--out F:/GRAFOS/nabirds_reltr` e `F:/GRAFOS/catsdogs_reltr`).
- **Custo**: com os padrões são 11 treinos por estratégia e semente (ciclos 0 a 10), ou 63 por dataset e gerador com 2 estratégias e 3 sementes (o ciclo 0 é compartilhado).
- **Dependência nova**: `transformers` (já instalado no `sg`, versão 5.1) para o CLIP. Os pesos são baixados do Hugging Face na primeira execução.
- **Não executado**: nada desta etapa foi executado, nem os testes, a pedido do usuário (GPU ocupada).

## Diferença entre os grafos gerados e os rótulos (14/12/2026)

`analyze_distributions.py --labels` (função `compare_with_labels` em `sgal/analysis.py`). Referência: `scene_graphs.json` no VG e `sceneGraphs/*_sceneGraphs.json` (train e val) no GQA, lidos por `reference_triples`.

- **Acerto por classe e sem caixas**: uma aresta gerada acerta quando a tripla (sujeito, predicado, objeto) aparece na referência da mesma imagem, sem exigir a mesma instância. É otimista e não é comparável ao R@K dos artigos de SGG.
- **Vocabulário**: os nomes da referência são levados ao VG150 com normalização mínima (minúsculas, artigos nas pontas removidos e plural com `s` final). Sinônimos não são resolvidos (por exemplo `to the left of` do GQA não tem correspondente). A fração expressível é relatada, e só as tripletas expressíveis entram nas demais medidas.
- **Medidas**: recall das tripletas distintas de referência nas 20, 50 e 100 melhores arestas (média por imagem), precisão das arestas em g+, na faixa de g- e no restante (na escala de `--align-to`), e divergência de Jensen-Shannon entre os predicados das 20 melhores arestas e os da referência.
- **Controle**: as mesmas medidas com as arestas da imagem seguinte da amostra, o que dá o acerto ao acaso.
- **Imagens**: só entram as válidas, com arestas e com ao menos uma tripla de referência expressível. As imagens do GQA fora de train e val não têm grafo anotado.
- **Executado em 17/12/2026**: VG (RelTR, EGTR e Pix2Grp) e GQA (RelTR e EGTR), com `tau+` de 0,80, 0,70 e 0,60. Os resultados estão em `analysis/relatorio_analises.md`. Os números da seção "Verificação por classe dos grafos gerados no VG" vieram de outro procedimento (com `vg150_cache.json`) e não devem ser comparados diretamente com estes.

## Comparações e análise estatística (18/12/2026)

Comparações da proposta (`sg_soft_triple`) previstas para a tese e o que o repositório calcula para cada uma:

| Comparação | Variantes | Métricas |
|---|---|---|
| Contagens atualizadas a cada imagem contra contagens estáticas | `sg_soft_triple` e `sg_soft_static` | AULC, repetição dentro do lote (`intra_repeat_rate`) e cobertura |
| Penalização suave contra regra dura | `sg_soft_triple` e `sg_hard_triple` | AULC, curvas dos últimos ciclos e fração do lote por preenchimento (`fill_frac`) |
| Assinatura de tripla contra assinatura com vizinhança de 1 salto | `sg_soft_triple` e `sg_soft_nbr` | AULC e curvas de aprendizado |
| Proposta contra a seleção aleatória | `sg_soft_triple` e `random` | ΔAULC e desempenho final |

- **Contagens estáticas restabelecidas**: `SceneGraphStrategy(counts="static")`, variante `sg_soft_static`. O escore de cada candidata é calculado uma única vez com as contagens da base (`n = n_R`), e o lote é formado pelas candidatas de maior escore, com o mesmo desempate e o mesmo preenchimento (`pseudo-algoritmo.md`, variante `counts = static`). Reverte a remoção de 03/12/2026 para essa variante, a pedido do usuário. A variante passa a rodar por padrão em `run_experiment.py`.
- **AULC**: área sob a curva da métrica em função das imagens rotuladas, pela regra do trapézio e dividida pela extensão do eixo (`sgal.plots.aulc`). Fica na unidade da métrica, como a altura média da curva, e inclui a base inicial. Nas métricas por lote (`intra_repeat_rate`, `fill_frac`), que não existem no ciclo 0, a curva começa no ciclo 1.
- **Comparação pareada**: `sgal.plots.paired_comparison` compara a proposta com cada alternativa, semente a semente, na AULC e no último ciclo. Reporta a média e o desvio da proposta, da alternativa e da diferença, e em quantas sementes a proposta é melhor (maior, ou menor em `repeat_rate`, `intra_repeat_rate`, `fill_frac` e `redundancy`). Saídas: `figuras/comparacao_pareada.csv` em cada execução de `run_experiment.py` (cobertura, cobertura de g+ e de g-, `F_coverage`, repetição dentro do lote e preenchimento) e `comparacao_pareada.csv` em `plot_training.py` (métrica principal, por dataset, modelo e gerador). ΔAULC é a coluna `delta_mean` com `stat = aulc`.
- **Desvio padrão**: passou a ser o amostral (`ddof = 1`) em todas as figuras e tabelas. Antes era o populacional, cerca de 18% menor com três sementes.
- **Últimos ciclos**: `figuras/cobertura_ultimos_ciclos.png` mostra cobertura, cobertura de g+, `F_coverage` e `fill_frac` só nos ciclos acima da metade do total, com o eixo vertical ajustado aos dados.
- **Pendentes**: a eficiência de anotação, que precisa de definição (por exemplo, imagens necessárias para atingir o desempenho final do aleatório), o bootstrap sobre as consultas de teste, que exige gravar o resultado de cada consulta no treino, e as estratégias de incerteza, diversidade, representatividade e híbridas, previstas para uma etapa posterior.

## Outras decisões de implementação

1. **Legendas do Visual Genome**: descrições de região, pois o dataset não possui legenda de imagem inteira.
2. **GQA sem legendas**: o dataset `gqa` (`sgal/datasets/gqa.py`) lê apenas as imagens e devolve legendas vazias, salvo com `questions_files`, em que os pares pergunta e resposta viram o texto (ver "Treino e avaliação por ciclo"). Os grafos de cena anotados do GQA não são carregados.
3. **Itens adicionados além do pedido**: controle aleatório, métricas de cobertura de assinaturas e gancho de balanceamento do lote.

## Correção do método (03/12/2026)

O `pseudo-algoritmo.md` passou a ser a referência do método, e o código foi ajustado a ele. Os grafos gerados e os relatórios de `analysis/` continuam válidos. Resultados de `run_experiment.py` anteriores a essa data devem ser refeitos.

- **Contagens por massa**: antes, cada imagem somava 1 por assinatura. Agora `n_R` e `n_B` somam as massas, e o ganho usa o número harmônico interpolado. No GQA com RelTR, a versão anterior tinha cerca de 80% das imagens em comum com a corrigida em 10 ciclos de 500.
- **Empate em g-**: sorteio fixo por imagem com `tie_seed = 42`, separado das sementes de execução, para que as assinaturas sejam constantes.
- **Regra dura**: o preenchimento usa apenas imagens inelegíveis, e o lote pode ficar menor que o orçamento.
- **Ablação e diagnósticos acrescentados**: `sg_soft_mean`, `F_coverage`, `repeat_rate`, `intra_repeat_rate`, `fill_frac`, `ineligible_frac_pool` e `select_seconds`.
- **Sementes**: o padrão de `run_experiment.py` passou a ser 42, 43 e 44.
- **`tau_low`**: arredondado, de modo que uma confiança igual a 0,60 pertence à faixa.
- **Observação sobre a saturação**: no GQA com RelTR há 1.161 assinaturas distintas, e com orçamento de 500 a `sg_soft_triple` cobre quase todas no ciclo 2. A partir daí `cov_all` não separa as variantes que chegam a 100%, e `F_coverage` continua informativa.

## Pendências que dependem de decisão

- **Efeitos de g- sem faixa (confirmar se são desejados)**: no GQA com RelTR, com `--band-width 0.8` e em comparação com a faixa padrão, as imagens elegíveis passam de 30,8% para 100%, as imagens com g- de 43.896 para 148.854, as assinaturas distintas de 1.161 para 26.786 e a mediana da confiança de g- de 0,64 para 0,000008. Na prática, g- passa a ser a pior aresta mantida pelo gerador e depende do `--topk` e do próprio gerador. Todo grafo de uma única aresta vira g+. Com a vizinhança de 1 salto são 155.039 assinaturas, 99,2% presentes em uma única imagem, e a assinatura deixa de agrupar relações.
- **Referência das métricas entre faixas**: o índice de referência usa os mesmos limiares e a mesma faixa da execução, então `cov_all` e `F_coverage` de execuções com faixas diferentes não estão na mesma régua.
- **Contagem própria por base** (seção 11 do pseudo-algoritmo): não se aplica enquanto o repositório mantiver uma única base, sem pseudo-rótulos.
- **Rótulos do grafo de referência do VG**: o `scene_graphs.json` traz os rótulos do Visual Genome original (por exemplo `wears`, `has`), em minúsculas e sem restrição ao VG150. Eles podem não coincidir com o vocabulário dos grafos gerados por RelTR e EGTR. O `vg150_cache.json` usa outra lista de 150 classes, que coincide com a dos modelos em apenas 108 objetos e 33 predicados.
- **`weights_only` no carregamento de pesos**: `safe_torch_load` (`sgal/sgg/base.py`) chama `torch.load` com `weights_only=False` já na primeira tentativa, provavelmente para carregar o checkpoint do Lightning no PyTorch 2.x. O docstring e o teste `test_safe_torch_load` esperam `weights_only=True` por padrão, e esse teste falha. Confirmar a decisão e alinhar documentação e teste.

## Limitações conhecidas

- **RelTR**: os grafos reais foram gerados, mas não houve avaliação com o protocolo do repositório do RelTR. Só foi feita a verificação por classe descrita em Resultados.
- **Retomada da geração**: a checagem de consistência compara SGG, dataset, número de imagens, `shard_size` e índices. Não compara `--topk`, checkpoint nem `min_triplet_score`. Mudou algum deles? Usar uma pasta `--out` nova.
- **Geração por imagem**: guarda apenas as `--topk` melhores tripletas, a classe e o predicado de maior probabilidade, e os nós que participam de arestas. As caixas não são gravadas. Por isso as distribuições de confiança descrevem apenas as arestas mantidas (100 por imagem no EGTR e cerca de 74 em média no RelTR), e a avaliação contra anotações com caixas exige novas inferências.
- **Download automático do artefato do EGTR**: o formato do arquivo no Google Drive (zip ou tar com `config.json` e `checkpoints/epoch=*.ckpt`) continua não verificado. Os pesos usados foram obtidos manualmente. O modo por arquivo (`--checkpoint` com o `.ckpt` e `--egtr-config` com o `config.json`) dispensa a pasta de artefato, e o download automático só se aplica a esse caso.
- **Compatibilidade do EGTR**: o repositório oficial fixa `transformers==4.18.0`, `torch==1.12.1`, `pytorch-lightning==1.6.4` e `timm==0.5.4`. O código em `egtr/` foi adaptado ao `transformers` 5.x (uso de `DetrImageProcessor` e `PreTrainedConfig` em `model/deformable_detr.py`). Essa alteração é local e não está no controle de versão, pois a pasta `egtr/` é um clone. Se a pasta for apagada e clonada de novo, a adaptação se perde, e convém guardar um patch. O RelTR é incompatível com `torchvision` 1.x por uma verificação de versão em `util/misc.py`.
- **Ambiente do EGTR**: a geração e a avaliação usam Python 3.12.4, PyTorch 2.15.0 com CUDA 13.4 e `transformers` 5.24.1, e não as versões fixadas pelo repositório. O ambiente de avaliação `egtr-eval` (`C:\Users\Gabriel\.conda\envs\egtr-eval`, depois recriado para o Pix2Grp, ver Ambiente local) foi criado de forma isolada, pois o ambiente `eg` em `C:\Anaconda\envs` estava vazio e sem permissão de escrita. A diferença de versões não alterou as métricas publicadas (ver Resultados).
- **Atenção deformável do EGTR**: o kernel CUDA customizado do repositório não está compilado. Faltam o CUDA Toolkit 13.x (só há o 12.8, e o PyTorch exige a mesma versão principal) e o `ninja`. O adaptador `sgal/sgg/egtr.py` usa diretamente a implementação em PyTorch que o próprio repositório adota como alternativa, com o mesmo resultado e sem a mensagem repetida `it is running on cpu!`. Os tensores permanecem na GPU. O custo é velocidade e memória.
- **GPU**: a inferência do SGG roda na GPU (`--device cuda` é o padrão e o script falha se ela não existir). Em uma placa de 8 GB, o EGTR usa `--batch-size 2` (cerca de 0,3 s por imagem e 3 GB). Com lote de 4 ou mais a memória estoura e o desempenho cai bastante. Sem `--amp` nem `pin_memory` (possíveis melhorias, com cuidado, pois fp16 pode alterar as confianças). A etapa de seleção continua em NumPy e na CPU.
- **Segurança**: os repositórios de SGG são clonados do ramo padrão, sem versão fixa, e executam código de terceiros. Fixar `ref` em `SGG_ASSETS` (`sgal/sgg/assets.py`) com o commit revisado. Os pesos são pickles de origem externa. Ver a pendência sobre `weights_only`.
- **Visual Genome**: a pasta deve conter `VG_100K/`, `VG_100K_2/` e `region_descriptions.json`. A primeira leitura gera um cache em `<root>/.sgal_cache` e usa cerca de 5 GB de RAM sem o pacote `ijson`.

## Resultados

Os números dos testes de unidade vêm de dados sintéticos e não têm valor científico. Os resultados abaixo vêm de dados reais.

### Grafos gerados

Os quatro conjuntos foram gerados em `F:/GRAFOS` e passaram nas verificações de integridade: número de imagens igual ao do `meta.json`, chaves únicas, `dataset_index` crescente, rótulos dentro do vocabulário, e RelTR e EGTR cobrindo as mesmas imagens na mesma ordem.

| conjunto | imagens |
|---|---|
| `coco_reltr`, `coco_egtr` | 118.287 |
| `vg_reltr`, `vg_egtr` | 108.077 |

### Distribuição das confianças (modo `triplet`)

| conjunto | arestas p50 / p95 / p99 | máximo por imagem (mediana) | g+ | g- | elegíveis |
|---|---|---|---|---|---|
| COCO, RelTR | 0,001 / 0,294 / 0,576 | 0,48 | 5,0% | 29,3% | 30,5% |
| COCO, EGTR | 0,000 / 0,001 / 0,014 | 0,011 | 0% | 0% | 0% |
| VG, RelTR | 0,001 / 0,301 / 0,580 | 0,49 | 5,2% | 29,7% | 31,1% |
| VG, EGTR | 0,000 / 0,001 / 0,014 | 0,011 | 0% | 0% | 0% |

Com `tau_plus = 0,80` e faixa de 0,20. O COCO e o VG ficam quase iguais para o mesmo gerador. A diferença de escala vem do escore do predicado do EGTR (produto de duas sigmoides, `pred_rel` e conectividade), com mediana de 0,0001 e p99 de 0,06, contra 0,07 e 0,80 no RelTR. Os escores de sujeito e objeto do EGTR têm escala comparável.

### Verificação do EGTR com o protocolo do repositório oficial

Foi executado o `evaluate_egtr.py` do repositório, com os argumentos padrão do README e o split de teste do Visual Genome (26.446 imagens, restrição de grafo), por um script de execução fora do repositório. Esse script só ajusta o ambiente: aceita o checkpoint do Lightning no `torch.load`, descarta `persistent_workers` com `--num_workers 0` e repõe `pad_and_create_pixel_mask`, removido do `transformers` 5.x. A extensão `bbox` do repositório foi compilada com `np.float64` no lugar de `np.float`, que o NumPy removeu.

| métrica | execução (teste) | artigo, Tabela 1 (teste) | execução (val, 5.000 imagens) |
|---|---|---|---|
| AP50 do detector | 30,83 | 30,8 | 27,83 |
| R@20 / R@50 / R@100 | 23,55 / 30,23 / 34,36 | 23,5 / 30,2 / 34,3 | 22,17 / 28,09 / 31,87 |
| mR@20 / mR@50 / mR@100 | 5,46 / 7,96 / 10,09 | 5,5 / 7,9 / 10,1 | 5,35 / 7,44 / 9,16 |
| parâmetros | 42,51 M | 42,5 M | 42,51 M |

No teste, as métricas coincidem com as do artigo dentro de 0,1 ponto. O split `val` é mais difícil e fica de 1 a 3 pontos abaixo, sem relação com o ambiente. Os valores do artigo foram lidos do arXiv v5 por um agente de leitura, e a coincidência das sete métricas é, por si só, uma confirmação. Isso valida os pesos, o carregamento, o pré-processamento do `transformers` 5.x e a atenção deformável em PyTorch.

Não valida diretamente o adaptador `sgal/sgg/egtr.py`, pois a avaliação usou o código oficial. Para o adaptador há apenas a verificação abaixo.

### Verificação por classe dos grafos gerados no VG

Comparação com a anotação do `vg150_cache.json`, restrita às triplas expressíveis no vocabulário dos modelos (108 objetos e 33 predicados em comum), em 3.000 imagens, sem caixas. O controle usa as predições de outra imagem.

| K | EGTR | RelTR | controle (EGTR) |
|---|---|---|---|
| 20 | 37,0% | 41,4% | 2,4% |
| 50 | 46,9% | 50,4% | 3,4% |
| 100 | 52,7% | 52,8% | 4,2% |

Recall de triplas por classe. Parte das imagens do VG pode ter sido vista no treino dos dois modelos, o que infla os valores absolutos, mas não o contraste com o controle. Os números não são comparáveis com o R@K do artigo.

### Validade do mapeamento de quantis

O mapeamento `T = F_ref^-1(F_origem(c))` é uma transformação monótona padrão (normalização por quantis). Preserva a ordem das arestas e, em amostra grande (cerca de 10 milhões de arestas), leva a distribuição do gerador de origem à da referência. Duas verificações no VG, com a anotação VG150 do split de teste, por classe e sem caixas:

1. **Efeito do número de arestas por imagem**: ver "Escala das confianças entre geradores". O ajuste com todas as arestas inflava g+ do EGTR (6,9% contra 5,2%), e o ajuste com as 50 melhores por imagem corrige (5,3%).
2. **Significado da confiança alinhada**: precisão das arestas (tripla por classe presente na anotação) por faixa de confiança, na escala do RelTR.

| faixa | RelTR | EGTR alinhado (50 melhores) |
|---|---|---|
| [0, 0,0001) | 2,6% | 9,4% |
| [0,001, 0,01) | 4,8% | 13,9% |
| [0,05, 0,1) | 8,8% | 15,9% |
| [0,2, 0,4) | 17,4% | 20,0% |
| [0,4, 0,6) | 26,1% | 25,8% |
| [0,6, 1] | 35,5% | 35,6% |

Na faixa alta (acima de 0,4), que contém os limiares `tau_plus` e a faixa de g- usuais, a precisão coincide, e o alinhamento tem sentido. Na faixa baixa o EGTR é bem mais plano (a precisão sobe pouco com a confiança), então comparar os dois geradores com limiares baixos não é equivalente. A medida de precisão é uma aproximação (acerto por classe, sem caixas, sem unicidade de instância), igual nos dois geradores. O alinhamento é feito por dataset (COCO e VG separados), e o ajuste usa os grafos do próprio dataset, sem rótulos.

### Verificação do adaptador `sgal/sgg/egtr.py` e dos shards do EGTR

Foram comparados, em imagens do split de teste do VG, os grafos recalculados pela lógica de `evaluate_batch` do repositório oficial (ramo `single`, restrição de grafo) com os do adaptador e com os shards gravados.

- **Adaptador contra a lógica oficial, com uma imagem por vez**: idênticos. Jaccard de 1,000 nas 20 e nas 100 melhores triplas, com as 10 melhores iguais e na mesma ordem em 60 de 60 imagens, e diferença máxima de escore de 3,6e-9.
- **Efeito do lote**: o grafo de uma imagem depende das outras imagens do lote, porque o preenchimento altera as ativações do modelo. O Jaccard das 20 melhores triplas entre lote de 1 e lote de 2 é de 0,90 em média (mínimo de 0,59). O avaliador oficial usa uma imagem por vez.
- **Shards gravados**: reproduzidos pelo adaptador com lote de 4, que foi o usado na geração (diferença mediana de escore igual a 0 e máxima de 7e-5). Com os lotes 1, 2 e 8 não são reproduzidos. São, portanto, saída fiel do adaptador.
- **Impacto na qualidade**: recall de triplas por classe em 400 imagens do teste, com a anotação VG150 do RelTR. Os shards (lote 4) deram R@20, R@50 e R@100 de 31,54%, 41,20% e 46,34%, e a execução de uma imagem por vez deu 31,60%, 40,91% e 46,51%. O controle com predições de outra imagem ficou em 2,4%, 3,1% e 3,9%. A diferença de até 0,3 ponto está dentro do ruído, e o efeito do lote não afeta a qualidade dos grafos.

Os grafos do EGTR gravados em `F:/GRAFOS` estão, portanto, corretos, e o efeito do lote é uma variação de ordem pequena que não altera as conclusões. Para que cada grafo seja independente do lote e igual ao da avaliação oficial, gerar com `--batch-size 1`, que custa cerca de 10% mais tempo (0,32 s contra 0,29 s por imagem em lote de 2). Isso exigiria uma pasta `--out` nova.
