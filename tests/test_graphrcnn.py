import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torchvision
from PIL import Image

from sgal.sgg import assets as A
from sgal.sgg import load_sgg
from sgal.sgg import graphrcnn as G
from sgal.sgg.assets import SGGAssetError, ensure_sgg
from sgal.vocab import VG150_OBJECTS as O, VG150_PREDICATES as P

ROOT = Path(__file__).resolve().parents[1]


def test_remap_state_dict_strips_dataparallel_and_renames_relation_head():
    sd = {"module.backbone.body.conv1.weight": 1,
          "module.roi_heads.relation.feature_extractor.head.layer4.0.conv1.weight": 2,
          "module.roi_heads.relation.predictor.cls_score.bias": 3,
          "module.roi_heads.box.predictor.cls_score.bias": 4}
    assert G.remap_state_dict(sd) == {
        "backbone.body.conv1.weight": 1,
        "rel_heads.rel_predictor.pred_feature_extractor.head.layer4.0.conv1.weight": 2,
        "rel_heads.rel_predictor.predictor.cls_score.bias": 3,
        "roi_heads.box.predictor.cls_score.bias": 4}


def test_resized_hw_follows_the_repository_rule():
    assert G._resized_hw(480, 640) == (768, 1024)          # o lado maior passaria de 1024 com o menor em 800
    assert G._resized_hw(600, 400) == (1024, 683)
    assert G._resized_hw(800, 1000) == (800, 1000)         # já tem o lado menor em 800
    assert G._resized_hw(100, 100) == (800, 800)


def test_preprocess_is_bgr_255_minus_mean_and_picklable():
    import pickle
    x = G._Preprocess()(Image.new("RGB", (800, 800), (10, 20, 30)))
    assert x.shape == (3, 800, 800)
    assert np.allclose(x[:, 0, 0].numpy(), [30 - 102.9801, 20 - 115.9465, 10 - 122.7717], atol=1e-3)   # canais B, G, R
    assert pickle.loads(pickle.dumps(G._Preprocess())) is not None


def test_pad_batch_completes_with_zeros_to_multiples_of_32():
    a, b = torch.ones(3, 40, 70), torch.ones(3, 64, 33)
    x, sizes = G.pad_batch([a, b])
    assert x.shape == (2, 3, 64, 96) and sizes == [(40, 70), (64, 33)]
    assert x[0, :, :40, :70].min() == 1 and x[0, :, 40:, :].abs().sum() == 0 and x[1, :, :, 33:].abs().sum() == 0


def test_graph_from_outputs_ignores_background_and_orders_by_triplet_product():
    labels = torch.tensor([O.index("man") + 1, O.index("horse") + 1, O.index("hat") + 1])
    scores = torch.tensor([0.9, 0.8, 0.5])
    pairs = torch.tensor([[0, 1], [0, 2], [1, 2]])
    probs = torch.zeros(3, 51)
    probs[0, 0], probs[0, 1 + P.index("riding")] = 0.99, 0.30              # o fundo domina, mas não conta
    probs[1, 1 + P.index("wearing")] = 0.90
    probs[2, 1 + P.index("on")] = 0.10
    g = G.graph_from_outputs(labels, scores, pairs, probs, topk=2)
    g.validate()
    assert g.n_rel == 2
    assert [P[p] for p in g.rel_pred] == ["wearing", "riding"]               # 0,9*0,5*0,9 > 0,9*0,8*0,3 > 0,8*0,5*0,1
    assert sorted(O[l] for l in g.obj_labels) == ["hat", "horse", "man"]
    assert np.allclose(g.rel_p_score, [0.9, 0.3]) and np.allclose(g.rel_s_score, [0.9, 0.9])
    assert G.graph_from_outputs(labels[:1], scores[:1], torch.zeros(0, 2, dtype=torch.long), torch.zeros(0, 51)).n_rel == 0


def test_compat_ops_match_torchvision(monkeypatch):
    monkeypatch.setitem(sys.modules, "lib.scene_parser.rcnn._C", None)    # restaurado ao fim do teste
    G._install_compat()
    ops = sys.modules["lib.scene_parser.rcnn._C"]
    x = torch.rand(1, 4, 16, 16)
    rois = torch.tensor([[0, 2.0, 2.0, 10.0, 12.0]])
    assert torch.equal(ops.roi_align_forward(x, rois, 0.5, 7, 7, 2), torchvision.ops.roi_align(x, rois, (7, 7), 0.5, 2, aligned=False))
    out, _ = ops.roi_pool_forward(x, rois, 0.5, 3, 3)
    assert out.shape == (1, 4, 3, 3)
    boxes = torch.tensor([[0.0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]])
    assert ops.nms(boxes, torch.tensor([0.9, 0.8, 0.7]), 0.5).tolist() == [0, 2]


def test_numpy_aliases_are_scoped():
    before = hasattr(np, "float")
    with G._numpy_aliases():
        assert np.float is float
    assert hasattr(np, "float") == before


def test_predict_with_stub_model_pads_batch_and_builds_graphs():
    class Box:
        def __init__(self, d):
            self.d = d

        def get_field(self, k):
            return self.d[k]

    seen = {}

    class Stub:
        def __call__(self, images):
            seen["images"] = images
            det = Box({"labels": torch.tensor([O.index("zebra") + 1, O.index("head") + 1]), "scores": torch.tensor([0.9, 0.8])})
            probs = torch.zeros(2, 51)
            probs[:, 1 + P.index("has")] = torch.tensor([0.4, 0.2])
            rel = Box({"idx_pairs": torch.tensor([[0, 1], [1, 0]]), "scores": probs})
            return [det, det], [rel, rel]

    g = object.__new__(G.GraphRCNNGenerator)
    g.device, g.topk, g.model = torch.device("cpu"), 100, Stub()
    g._image_list = lambda tensors, sizes: (tensors, sizes)
    graphs = g.predict([torch.zeros(3, 40, 70), torch.zeros(3, 64, 33)])
    assert [x.n_rel for x in graphs] == [2, 2] and [P[p] for p in graphs[0].rel_pred] == ["has", "has"]
    tensors, sizes = seen["images"]
    assert tuple(tensors.shape) == (2, 3, 64, 96) and sizes == [(40, 70), (64, 33)]


def test_graphrcnn_is_registered_and_weights_are_manual(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="graphrcnn"):
        load_sgg("nao_existe")
    monkeypatch.delenv(A.SKIP_ENV, raising=False)
    spec = A.SGG_ASSETS["graphrcnn"]
    repo = tmp_path / "Graph-RCNN"
    for s in spec["repo_sentinels"]:
        (repo / s).parent.mkdir(parents=True, exist_ok=True)
        (repo / s).write_text("# stub")
    with pytest.raises(SGGAssetError, match="--checkpoint"):                      # sem download automático
        ensure_sgg(["graphrcnn"], str(tmp_path), log=lambda m: None)
    ck = repo / "ckpt" / "sg_baseline_ckpt.pth"
    ck.parent.mkdir()
    ck.write_bytes(b"\0" * spec["weights"]["min_bytes"])
    got = ensure_sgg(["graphrcnn"], str(tmp_path), log=lambda m: None)["graphrcnn"]
    assert got == {"repo_path": str(repo.resolve()), "checkpoint": str(ck.resolve())}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="precisa de GPU")
@pytest.mark.skipif(not (ROOT / "Graph-RCNN" / "main.py").exists() or not (ROOT / "ckpt" / "sg_baseline_ckpt.pth").exists(),
                    reason="repositório e pesos do Graph R-CNN ausentes")
def test_real_model_runs_end_to_end():
    pytest.importorskip("yacs")
    pytest.importorskip("easydict")
    g = load_sgg("graphrcnn", repo_path=str(ROOT / "Graph-RCNN"), checkpoint=str(ROOT / "ckpt" / "sg_baseline_ckpt.pth"),
                 device="cuda", topk=20)
    x = g.preprocess_fn()(Image.new("RGB", (320, 240), (128, 128, 128)))
    out = g.predict([x])
    assert len(out) == 1
    out[0].validate()
    assert out[0].n_rel <= 20
