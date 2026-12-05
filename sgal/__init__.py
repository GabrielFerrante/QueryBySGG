"""sgal: seleção de amostras por grafos de cena em ciclos de aprendizado ativo (somente seleção)."""
from .graphs import SceneGraph, SceneGraphStore, edge_confidence
from .subgraphs import SubgraphConfig, SubgraphIndex, build_subgraph_index
from .strategies import RandomStrategy, SceneGraphStrategy, SelectionResult, SelectionStrategy
from .tracking import CycleRecord, LabelLedger, LabelRecord, cycle_batch, labeled_images
from .metrics import CoverageMetrics
from .cycle import ActiveLearningLoop, CycleConfig, Oracle
from .experiments import build_variants, run_experiments

__version__ = "0.1.0"
