import pickle
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from sgal.sgg import assets as A
from sgal.sgg import load_sgg
from sgal.sgg.assets import ensure_sgg
from sgal.sgg.pix2grp import Pix2GrpGenerator, _Preprocess, graph_from_prediction
from sgal.vocab import VG150_OBJECTS as O, VG150_PREDICATES as P

SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")


def test_graph_from_prediction_drops_selfloops_and_duplicates_and_keeps_used_nodes():
    labels, scores = [O.index("man"), O.index("horse"), O.index("hat"), O.index("tree")], [0.9, 0.8, 0.5, 0.7]
    pairs = [[0, 1], [0, 1], [2, 2], [0, 2], [0, 1]]
    preds = [P.index("riding"), P.index("riding"), P.index("on"), P.index("wearing"), P.index("near")]
    g = graph_from_prediction(labels, scores, pairs, preds, [1.5, 1.2, 1.0, 0.4, 0.3], topk=10)
    g.validate()
    assert [P[p] for p in g.rel_pred] == ["riding", "wearing", "near"]          # repetição e autolaço saem, a ordem fica
    assert sorted(O[l] for l in g.obj_labels) == ["hat", "horse", "man"]       # 'tree' não participa de nenhuma relação
    assert np.allclose(g.rel_s_score, [0.9, 0.9, 0.9]) and np.allclose(g.rel_o_score, [0.8, 0.5, 0.8])
    assert np.allclose(g.rel_p_score, [1.5, 0.4, 0.3])                          # escores do modelo, sem reescala
    assert graph_from_prediction(labels, scores, pairs, preds, [1.5, 1.2, 1.0, 0.4, 0.3], topk=2).n_rel == 2
    assert graph_from_prediction(labels, scores, [[0, 0]], [0], [0.0], topk=5).n_rel == 0     # predição de preenchimento


def test_predict_with_stub_model_builds_targets_and_graphs():
    class Field:
        def __init__(self, d):
            self.d = d

        def get_field(self, k):
            return torch.as_tensor(self.d[k])

    seen = {}

    class Stub:
        def generate(self, samples, **kw):
            seen["samples"], seen["kw"] = samples, kw
            one = Field({"pred_labels": [O.index("man"), O.index("horse")], "pred_scores": [0.9, 0.8],
                         "rel_pair_idxs": [[0, 1]], "pred_rel_label": [P.index("riding")], "pred_rel_score": [1.4]})
            return [one, one], None, None

    g = object.__new__(Pix2GrpGenerator)
    g.device, g.topk, g.max_len, g.min_len, g.seed, g.half, g.model = torch.device("cpu"), 100, 1024, 768, 0, False, Stub()
    graphs = g.predict([(torch.zeros(3, 8, 8), (480, 640)), (torch.zeros(3, 8, 8), (300, 200))])
    assert [x.n_rel for x in graphs] == [1, 1] and P[graphs[0].rel_pred[0]] == "riding"
    s = seen["samples"]
    assert s["image"].shape == (2, 3, 8, 8) and s["targets"][1]["orig_size"].tolist() == [300, 200]
    assert seen["kw"]["num_beams"] == 1 and seen["kw"]["max_length"] == 1024 and seen["kw"]["min_length"] == 768


def test_half_model_keeps_heads_nms_and_scores_in_fp32(monkeypatch):
    class Ops:
        marker = 7

        def batched_nms(self, boxes, scores, idxs, thr):
            return boxes.dtype, scores.dtype

    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dense, self.ent_hs_input_proj = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)

        def generate_from_encoder(self):
            return SimpleNamespace(scores=(torch.ones(2, dtype=torch.float16),))

        def pos_adapter(self, hs):
            return hs[0].dtype

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.text_decoder = Decoder()

        def _postprocess(self, x):
            return x["s"].dtype

    this = sys.modules[__name__]
    monkeypatch.setattr(this, "box_ops", Ops(), raising=False)
    g = object.__new__(Pix2GrpGenerator)
    g.model = Model()
    g._half_model()
    d, half = g.model.text_decoder, torch.ones(1, dtype=torch.float16)
    assert d.dense.weight.dtype == torch.float16 and d.ent_hs_input_proj.weight.dtype == torch.float32
    assert d.generate_from_encoder().scores[0].dtype == torch.float32          # escores seguem para a CPU em fp32
    assert d.pos_adapter([half]) == torch.float32 and g.model._postprocess({"s": half}) == torch.float32
    assert this.box_ops.batched_nms(half, half, None, 0.5) == (torch.float32, torch.float32) and this.box_ops.marker == 7


def test_preprocess_keeps_original_size_and_is_picklable():
    pre = _Preprocess(32)
    x, size = pre(Image.new("RGB", (64, 48)))
    assert x.shape == (3, 32, 32) and size == (48, 64)                          # (altura, largura) originais
    assert pickle.loads(pickle.dumps(pre)).tf is not None                       # vai aos workers sem o modelo


def test_pix2grp_is_registered_and_downloads_by_url(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="pix2grp"):
        load_sgg("nao_existe")
    monkeypatch.delenv(A.SKIP_ENV, raising=False)
    spec = A.SGG_ASSETS["pix2grp"]
    monkeypatch.setattr(A, "SGG_ASSETS", {"pix2grp": {**spec, "weights": {**spec["weights"], "min_bytes": 100}}})
    got = []

    def clone(url, dest, ref=None):
        for s in spec["repo_sentinels"]:
            f = Path(dest) / s
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("# stub")

    def download(url, out):
        got.append(url)
        Path(out).write_bytes(b"\x80" * 500)

    monkeypatch.setattr(A, "git_clone", clone)
    monkeypatch.setattr(A, "url_download", download)
    paths = ensure_sgg(["pix2grp"], str(tmp_path / "m"), log=lambda m: None)
    assert got == [spec["weights"]["url"]]
    assert Path(paths["pix2grp"]["checkpoint"]).is_file() and paths["pix2grp"]["checkpoint"].endswith("vg_sgg.pth")


def test_scripts_without_sgg_only_check_the_original_models(monkeypatch):
    sys.path.insert(0, SCRIPTS)
    try:
        import _common as C
        asked = []
        monkeypatch.setattr(A, "ensure_sgg", lambda names, base, **kw: asked.append(names[0]) or {}, raising=False)
        C.ensure_sgg_assets(type("Args", (), {"sgg_dir": "x", "no_sgg_check": False})())
        assert asked == ["reltr", "egtr"]
    finally:
        sys.path.remove(SCRIPTS)
