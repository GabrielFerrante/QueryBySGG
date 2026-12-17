# Contexto do projeto: seleção de amostras por grafos de cena em aprendizado ativo

Repositório de experimentos da tese de doutorado em Visão Computacional (aprendizado ativo para VLMs com seleção de amostras por grafos de cena informativos). O pacote Python chama-se `sgal`.

## Escopo dos experimentos deste repositório

- Os ciclos de aprendizado ativo são **simulados sem treinar nenhum modelo**. O foco é somente a seleção de imagens por ciclo sob um orçamento fixo.
- Existe uma única base incremental. Após cada seleção, o rótulo verdadeiro das imagens escolhidas é revelado (legendas e, quando existir, o grafo de referência) e elas passam a integrar a base rotulada.
- O VLM não participa da seleção. Os modelos da tese (DINOv3 ViT-B/16, Qwen3-Embedding-0.6B e Qwen3-0.6B-Base) pertencem a outra etapa e não são usados aqui.
- Exceção (14/12/2026): `scripts/train_active_learning.py` treina e avalia, em cada ciclo, uma ResNet-50 (NABirds, Dogs vs. Cats) ou um CLIP ViT-B/16 (Visual Genome, GQA) com a base rotulada. O modelo não participa da seleção.
- Os grafos de cena são gerados **uma única vez, antes do aprendizado ativo**, por dois modelos de SGG da literatura (RelTR e EGTR, ambos treinados no VG150). Todos os ciclos e variantes reutilizam o mesmo `SceneGraphStore`.
- Datasets: COCO (imagens e legendas), subconjunto do LAION e Visual Genome 100K.
- Experimentos usam dados reais. Os dados sintéticos de `sgal/testing.py` existem apenas para os testes.

## Regras de escrita

Estas regras valem para texto de tese e de artigos, e também para docstrings, comentários e documentação.

- Português formal, em **voz impessoal**. Não usar primeira pessoa do plural. Escrever "é definido", "é utilizado", "são selecionadas" e nunca "definimos", "usamos", "selecionamos".
- Evitar travessões e evitar ponto e vírgula no meio de parágrafos.
- Manter um estilo pessoal e autêntico, sem frases genéricas de tom promocional.
- Termos técnicos consolidados ficam em inglês quando for o uso corrente da área (por exemplo, scene graph generation, SGG, VLM, lazy greedy), com a tradução na primeira ocorrência.

## Mapa do repositório

```
sgal/graphs.py        SceneGraph e SceneGraphStore (armazenamento CSR, sem pickle)
sgal/subgraphs.py     g+ e g-, assinaturas e elegibilidade (SubgraphConfig, build_subgraph_index)
sgal/strategies.py    SceneGraphStrategy (soft, hard) e RandomStrategy
sgal/cycle.py         CycleConfig, Oracle, ActiveLearningLoop
sgal/tracking.py      LabelLedger: imagens rotuladas e lote por ciclo
sgal/metrics.py       métricas de seleção
sgal/experiments.py   build_variants e run_experiments
sgal/generation.py    geração dos grafos em shards retomáveis
sgal/analysis.py      distribuições dos datasets e das confianças
sgal/plots.py         gráficos dos ciclos
sgal/training.py      treino e métricas de ResNet-50 e CLIP por ciclo
sgal/datasets/        COCO, LAION, Visual Genome, GQA, NABirds, Dogs vs. Cats
sgal/sgg/             RelTR, EGTR e assets.py (clonagem e download automáticos)
scripts/              generate_graphs, analyze_distributions, run_experiment, plot_results, train_active_learning, plot_training
tests/                pytest
```

## Comandos essenciais

```
python scripts/generate_graphs.py --dataset coco --root "G:/BASES/COCO" --sgg reltr --out graphs/coco_reltr --device cuda
python scripts/analyze_distributions.py --graphs graphs/coco_reltr --out analysis --tau-plus 0.8 --band-width 0.2
python scripts/run_experiment.py --graphs graphs/coco_reltr --out runs/coco_reltr --cycles 10 --budget 500 --init-size 500 --seeds 0 1 2 --dataset coco --root "G:/BASES/COCO" --save-labels
python scripts/plot_results.py --runs runs/coco_reltr --out figs/coco_reltr --formats png pdf
python scripts/train_active_learning.py --dataset vg --root G:/BASES/vg --graphs-root F:/GRAFOS --out runs_treino --no-sgg-check
python scripts/plot_training.py --runs runs_treino --out figs/treino --formats png pdf
python -m pytest tests -q
```

Lista completa de comandos e parâmetros em `docs/pipeline-e-comandos.md`.

## Convenções de código

- Python com PyTorch e NumPy. Bibliotecas adicionais devem ser informadas ao usuário antes de serem introduzidas.
- Grafos armazenados em formato CSR, em arrays NumPy, salvos em `.npz` com `allow_pickle=False`.
- Todo o sorteio usa `numpy.random.default_rng` com semente explícita. A base inicial é idêntica entre as estratégias para cada semente. O resultado de uma execução deve ser reprodutível.
- A estratégia por grafos de cena não conhece o oráculo. O rótulo só é revelado depois da seleção.
- Novos modelos de SGG implementam `SceneGraphGenerator` (`sgal/sgg/base.py`) e devolvem `SceneGraph` com pontuações de sujeito, predicado e objeto por aresta.
- Todo comportamento novo vem com teste. A suíte atual deve continuar passando.
- Não gravar resultados, checkpoints, shards nem a pasta `sgg_models/` no controle de versão.

## O que evitar

- Não alterar shards já gerados. Mudou `--topk`, checkpoint ou o limiar `min_triplet_score`? Gerar em uma pasta `--out` nova (a retomada não compara esses parâmetros).
- Não executar nem modificar código de terceiros clonado em `sgg_models/` sem revisão. Os repositórios são clonados do ramo padrão, sem versão fixa.
- Não inferir resultados de desempenho a partir de dados sintéticos.
- Não trocar silenciosamente uma decisão listada em `docs/decisoes-e-pendencias.md`. Registrar a mudança ali.

## Documentos de apoio (ler sob demanda)

- `docs/metodo.md`: especificação do método de seleção.
- `docs/arquitetura.md`: módulos, formatos de dados e fluxo.
- `docs/pipeline-e-comandos.md`: execução passo a passo e parâmetros.
- `docs/decisoes-e-pendencias.md`: hipóteses adotadas, pontos a confirmar e limitações conhecidas.
