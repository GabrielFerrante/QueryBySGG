# Arquitetura e fluxo de dados

## Fluxo

```
dataset (imagens, legendas)
   |  generate_graphs.py  (RelTR, EGTR, Pix2Grp ou Graph R-CNN, congelado, uma vez)
   v
shards .npz  ->  SceneGraphStore (CSR)
   |  analyze_distributions.py  (distribuições e confianças, escolha de limiares)
   |  run_experiment.py  (build_variants -> ActiveLearningLoop por variante e semente)
   v
metrics.csv + ledger_<variante>_seed<s>.json
   |  plot_results.py
   v
figuras e tabelas CSV
```

## Grafos de cena (`sgal/graphs.py`)

- `SceneGraph`: por imagem, `obj_labels`, `obj_scores`, `rel_subj`, `rel_obj`, `rel_pred`, `rel_s_score`, `rel_p_score`, `rel_o_score` e `valid`.
- `SceneGraphStore`: concatenação CSR de todas as imagens (`obj_ptr`, `rel_ptr`), mais `image_keys`, `dataset_index` e `valid`. Salvo em `.npz` sem pickle. `confidences(mode)` devolve a confiança por aresta.
- `graph_from_triplets`: converte as tripletas independentes do RelTR em grafo. Funde extremos da mesma classe com IoU >= 0,7, descarta autolaços e mantém, entre tripletas repetidas, a de maior pontuação de predicado.

## Geração (`sgal/generation.py`)

- Percorre o dataset inteiro, ou um subconjunto reprodutível com `--subset-size`, em blocos de `--shard-size` imagens (2048).
- Cada shard é gravado de forma atômica. Shards existentes são pulados ao retomar.
- Por imagem: as `--topk` (100) melhores tripletas por sujeito x predicado x objeto, uma classe por extremo, um predicado por aresta. As caixas não são gravadas. Imagens ilegíveis recebem grafo vazio com `valid=False`.
- `meta.json` registra o SGG, o dataset, o número de imagens, o `shard_size` e o hash dos índices, e a retomada exige que coincidam.

## SGG (`sgal/sgg/`)

- `RelTR` (Cong et al., TPAMI 2023) e `EGTR` (Im et al., CVPR 2024), ambos VG150. Carregados a partir dos repositórios originais.
- `assets.py` clona o repositório e baixa os pesos quando faltam (ver `docs/pipeline-e-comandos.md`).
- `isolated_repo_import` evita colisão dos módulos `util` e `lib` entre os dois repositórios. `safe_torch_load` usa `weights_only=True`, salvo com `--trust-checkpoint`.

## Seleção e ciclos

- `build_subgraph_index` produz o `SubgraphIndex`, com assinaturas por imagem em CSR, pesos e elegibilidade.
- `ActiveLearningLoop` mantém o pool não rotulado, chama a estratégia, revela o rótulo pelo `Oracle`, atualiza a estratégia por `commit` e registra o ciclo em `LabelLedger`.
- `LabelLedger` guarda a base inicial e o lote de cada ciclo. Funções: `labeled_images(ledger, upto_cycle)` e `cycle_batch(ledger, ciclo)`.
- A RNG de cada ciclo é `default_rng([seed, 1, k])`. A base inicial é idêntica entre as estratégias para a mesma semente.

## Datasets (`sgal/datasets/`)

- `ImageCaptionDataset` é a interface comum. COCO usa `captions_<split>.json`. LAION usa um manifesto (csv, tsv, jsonl ou parquet). Visual Genome usa as descrições de região como legendas.
- `build_dataset_from_spec` interpreta `rótulo=tipo,raiz[,chave=valor]` para analisar vários datasets de uma vez.
- O dataset deve ser criado com `transform=None` na geração de grafos, pois o pré-processamento pertence ao SGG.

## Diferença para os rótulos

`compare_with_labels` (`sgal/analysis.py`) compara as arestas de um `SceneGraphStore` com `dataset.reference_triples` (VG e GQA). `compare_label_reports` e `plot_label_comparison` organizam vários pares (dataset, SGG).

## Treino (`sgal/training.py`, `scripts/train_active_learning.py`)

- O pool é o store recortado (`SceneGraphStore.subset`) sem a divisão de teste. `run_experiments` recebe `strata` (classes) para a base inicial balanceada (`balanced_sample` em `sgal/cycle.py`).
- Após a seleção, `train_resnet50` ou `train_clip` treina, para cada ciclo `k`, com `ledger.labeled_indices(upto_cycle=k)` e avalia no teste. `classification_metrics` e `retrieval_metrics` calculam as métricas clássicas.
- `plot_training_comparison` (`sgal/plots.py`) junta os `results.csv` de várias execuções.

## GPU e CPU

Somente a inferência do SGG e o treino da etapa final usam GPU. Leitura de imagens, seleção, análise e gráficos rodam em CPU. A geração usa precisão total e não usa `pin_memory`.
