import sys
import types

import numpy as np
import pytest
import torch

from sgal.graphs import graph_from_triplets
from sgal.sgg.base import isolated_repo_import, safe_torch_load
from sgal.sgg.egtr import EGTRGenerator
from sgal.sgg.reltr import RelTRGenerator
from sgal.vocab import VG150_OBJECTS as O, VG150_PREDICATES as P


# ----------------------------------------------------------------------------- graph_from_triplets
def test_graph_from_triplets_merges_nodes_by_class_and_iou():
    box = lambda x0, y0, x1, y1: np.asarray([x0, y0, x1, y1], dtype=np.float64)
    man, horse, hat = O.index("man"), O.index("horse"), O.index("hat")
    g = graph_from_triplets(
        sub_label=np.array([man, man, man]), sub_score=np.array([.9, .8, .7]),
        sub_box=np.stack([box(.1, .1, .4, .8), box(.11, .1, .41, .8), box(.6, .1, .9, .8)]),   # 3a é outro homem
        obj_label=np.array([horse, hat, horse]), obj_score=np.array([.95, .6, .5]),
        obj_box=np.stack([box(.0, .5, .5, 1.), box(.15, .0, .3, .15), box(.5, .5, 1., 1.)]),
        pred=np.array([P.index("riding"), P.index("wearing"), P.index("riding")]),
        pred_score=np.array([.9, .7, .6]))
    g.validate()
    assert g.n_rel == 3 and g.n_obj == 5                  # os dois primeiros 'man' foram fundidos: 2 homens, 2 cavalos, 1 chapéu
    assert g.rel_subj[0] == g.rel_subj[1] and g.rel_subj[2] != g.rel_subj[0]
    assert sorted(g.obj_labels.tolist()) == sorted([man, man, horse, horse, hat])


def test_graph_from_triplets_drops_selfloops_and_duplicates():
    b = np.asarray([0, 0, .5, .5], dtype=np.float64)
    boxes = np.stack([b, b])
    g = graph_from_triplets(np.array([1, 1]), np.array([.9, .9]), boxes, np.array([1, 1]), np.array([.9, .9]), boxes,
                            np.array([2, 2]), np.array([.5, .6]))
    assert g.n_rel == 0                                    # mesmo nó nos dois extremos: autolaço
    b2 = np.asarray([.6, .6, 1, 1], dtype=np.float64)
    g = graph_from_triplets(np.array([1, 1]), np.array([.9, .9]), np.stack([b, b]), np.array([3, 3]), np.array([.9, .9]),
                            np.stack([b2, b2]), np.array([2, 2]), np.array([.5, .6]))
    assert g.n_rel == 1 and abs(g.rel_p_score[0] - 0.6) < 1e-6   # duplicata: fica a de maior escore de predicado
    assert graph_from_triplets([], [], np.zeros((0, 4)), [], [], np.zeros((0, 4)), [], []).n_rel == 0


# ----------------------------------------------------------------------------- RelTR com modelo substituto
def test_reltr_postprocessing_with_stub_model():
    man, horse, hat = O.index("man"), O.index("horse"), O.index("hat")
    riding, wearing = P.index("riding"), P.index("wearing")
    Q, C, R = 3, 152, 52                                    # 150 classes + N/A + sem-objeto; 50 predicados + fundo + sem-objeto

    def logits(spec):
        out = torch.full((1, Q, spec["C"]), -10.0)
        for q, (col, val) in spec["rows"].items():
            out[0, q, col] = val
        return out
    sub = logits({"C": C, "rows": {0: (man + 1, 12.0), 1: (man + 1, 12.0), 2: (C - 1, 12.0)}})
    obj = logits({"C": C, "rows": {0: (horse + 1, 12.0), 1: (hat + 1, 2.1), 2: (C - 1, 12.0)}})
    obj[0, 1, O.index("cap") + 1] = 2.0                      # concorrente próxima: escore do 'hat' fica perto de 0,5
    rel = logits({"C": R, "rows": {0: (riding + 1, 12.0), 1: (wearing + 1, 12.0), 2: (R - 1, 12.0)}})
    same = torch.tensor([[0.25, 0.5, 0.2, 0.6]]).repeat(Q, 1).unsqueeze(0)          # cxcywh dos sujeitos
    sbox = torch.tensor([[[0.25, 0.5, 0.2, 0.6]] * Q])
    obox = torch.tensor([[[0.5, 0.8, 0.4, 0.3], [0.25, 0.1, 0.1, 0.1], [0.9, 0.9, 0.1, 0.1]]])

    class Stub:
        def __call__(self, xs):
            assert isinstance(xs, list) and xs[0].dim() == 3
            return {"sub_logits": sub, "obj_logits": obj, "rel_logits": rel, "sub_boxes": sbox, "obj_boxes": obox}

    g = object.__new__(RelTRGenerator)
    g.device, g.topk, g.min_triplet_score, g.merge_iou, g.model = torch.device("cpu"), 100, 0.05, 0.7, Stub()
    graph, = g.predict([torch.zeros(3, 8, 8)])
    graph.validate()
    assert graph.n_rel == 2                                  # a consulta 2 ("sem objeto") fica abaixo do mínimo
    assert [P[p] for p in graph.rel_pred] == ["riding", "wearing"]          # ordenado pelo produto dos escores
    labels = [O[l] for l in graph.obj_labels]
    assert sorted(labels) == ["hat", "horse", "man"]         # os dois sujeitos 'man' (mesma caixa) foram fundidos
    assert graph.rel_subj[0] == graph.rel_subj[1]
    assert graph.rel_p_score[0] > 0.99 and graph.rel_o_score[0] > 0.99
    assert 0.45 < graph.rel_o_score[1] < 0.6                 # escore do objeto 'hat' (disputado com 'cap')


def test_reltr_topk_limits_edges():
    Q = 6
    z = lambda c: torch.zeros(1, Q, c)
    class Stub:
        def __call__(self, xs):
            boxes = torch.rand(1, Q, 4) * 0.4 + 0.3
            return {"sub_logits": z(152), "obj_logits": z(152), "rel_logits": z(52), "sub_boxes": boxes, "obj_boxes": boxes.flip(1)}
    g = object.__new__(RelTRGenerator)
    g.device, g.topk, g.min_triplet_score, g.merge_iou, g.model = torch.device("cpu"), 2, 0.0, 0.7, Stub()
    graph, = g.predict([torch.zeros(3, 8, 8)])
    assert graph.n_rel <= 2


# ----------------------------------------------------------------------------- EGTR com modelo substituto
def test_egtr_postprocessing_with_stub_model():
    man, horse, hat = O.index("man"), O.index("horse"), O.index("hat")
    riding, wearing = P.index("riding"), P.index("wearing")
    Q, C = 5, 151
    logits = torch.full((1, Q, C), -10.0)
    for q, c in ((0, man), (1, horse), (2, hat)):
        logits[0, q, c] = 12.0
    logits[0, 3:, C - 1] = 12.0                              # consultas 3 e 4: "sem objeto"
    pred_rel = torch.zeros(1, Q, Q, 50)
    pred_rel[0, 0, 1, riding], pred_rel[0, 0, 2, wearing], pred_rel[0, 2, 1, P.index("on")] = 0.9, 0.8, 0.4
    conn = torch.zeros(1, Q, Q, 1)
    conn[0, 0, 1], conn[0, 0, 2], conn[0, 2, 1] = 0.9, 0.7, 0.5

    class FE:
        def pad_and_create_pixel_mask(self, xs, return_tensors=None):
            px = torch.stack(xs)
            return {"pixel_values": px, "pixel_mask": torch.ones(px.shape[0], *px.shape[2:], dtype=torch.long)}

    class Stub:
        def __call__(self, pixel_values, pixel_mask, output_attentions, output_attention_states, output_hidden_states):
            assert pixel_values.shape[0] == pixel_mask.shape[0] == 2
            return {"logits": logits.repeat(2, 1, 1), "pred_rel": pred_rel.repeat(2, 1, 1, 1),
                    "pred_connectivity": conn.repeat(2, 1, 1, 1)}

    g = object.__new__(EGTRGenerator)
    g.device, g.object_names, g.predicate_names = torch.device("cpu"), list(O), list(P)
    g.topk, g.single, g.fe, g.model = 10, True, FE(), Stub()
    graphs = g.predict([torch.zeros(3, 8, 8), torch.zeros(3, 8, 8)])
    assert len(graphs) == 2
    gr = graphs[0]
    gr.validate()
    assert gr.n_obj == 3 and sorted(O[l] for l in gr.obj_labels) == ["hat", "horse", "man"]
    triples = sorted(((O[gr.obj_labels[s]], P[p], O[gr.obj_labels[o]]) for s, p, o in zip(gr.rel_subj, gr.rel_pred, gr.rel_obj)))
    assert ("man", "riding", "horse") in triples and ("man", "wearing", "hat") in triples
    by_pred = {P[p]: sc for p, sc in zip(gr.rel_pred, gr.rel_p_score)}
    assert abs(by_pred["riding"] - 0.81) < 1e-5 and abs(by_pred["wearing"] - 0.56) < 1e-5   # rel * conectividade
    assert gr.rel_s_score.min() > 0.99 and gr.rel_o_score.min() > 0.99
    assert (np.diff(gr.confidence()) <= 1e-9).all()      # ordenado por escore da tripleta


def test_egtr_multiple_predicates_per_pair():
    Q, C = 3, 151
    logits = torch.full((1, Q, C), -10.0); logits[0, :, 0] = 12.0
    pred_rel = torch.zeros(1, Q, Q, 50); pred_rel[0, 0, 1, 3], pred_rel[0, 0, 1, 4] = 0.9, 0.7
    class FE:
        def pad_and_create_pixel_mask(self, xs, return_tensors=None):
            return {"pixel_values": torch.stack(xs), "pixel_mask": torch.ones(len(xs), 8, 8)}
    class Stub:
        def __call__(self, **kw):
            return {"logits": logits, "pred_rel": pred_rel}
    g = object.__new__(EGTRGenerator)
    g.device, g.object_names, g.predicate_names, g.topk, g.fe, g.model = torch.device("cpu"), list(O), list(P), 10, FE(), Stub()
    g.single = True
    assert g.predict([torch.zeros(3, 8, 8)])[0].n_rel == 1
    g.single = False
    assert sorted(g.predict([torch.zeros(3, 8, 8)])[0].rel_pred.tolist()) == [3, 4]


class _Arbitrary:
    pass


# ----------------------------------------------------------------------------- utilidades
def test_isolated_repo_import_avoids_collisions(tmp_path):
    for name in ("A", "B"):
        d = tmp_path / name / "util"
        d.mkdir(parents=True)
        (d / "__init__.py").write_text(f"NAME = {name!r}\n")
    sentinel = types.ModuleType("util"); sentinel.NAME = "original"
    sys.modules["util"] = sentinel
    path_before = list(sys.path)
    try:
        with isolated_repo_import(str(tmp_path / "A"), ("util",)):
            import util
            assert util.NAME == "A"
        assert sys.modules["util"] is sentinel and sys.path == path_before
        with isolated_repo_import(str(tmp_path / "B"), ("util",)):
            import util as util_b
            assert util_b.NAME == "B"
        assert sys.modules["util"] is sentinel
    finally:
        sys.modules.pop("util", None)
    with pytest.raises(FileNotFoundError):
        with isolated_repo_import(str(tmp_path / "nao_existe"), ("util",)):
            pass


def test_safe_torch_load(tmp_path):
    p = tmp_path / "ok.pt"
    torch.save({"model": {"w": torch.ones(2)}}, p)
    assert torch.equal(safe_torch_load(str(p))["model"]["w"], torch.ones(2))
    q = tmp_path / "obj.pt"
    torch.save({"model": {}, "args": _Arbitrary()}, q)       # objeto arbitrário: exige confiança explícita
    with pytest.raises(RuntimeError, match="trust_checkpoint"):
        safe_torch_load(str(q))
    assert "args" in safe_torch_load(str(q), trust_checkpoint=True)


def test_egtr_config_found_next_to_checkpoint(tmp_path):
    from sgal.sgg.egtr import _find_config
    ck = tmp_path / "egtr-epoch=03.ckpt"
    ck.write_bytes(b"x")
    with pytest.raises(FileNotFoundError, match="config"):
        _find_config(str(ck))
    (tmp_path / "config.json").write_text("{}")
    assert _find_config(str(ck)).endswith("config.json")
    (tmp_path / "config_egtr.json").write_text("{}")
    assert _find_config(str(ck)).endswith("config_egtr.json")        # tem prioridade
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        EGTRGenerator(repo_path=str(tmp_path), checkpoint=str(tmp_path / "nao_existe.ckpt"))
    with pytest.raises(ValueError):
        EGTRGenerator(repo_path=str(tmp_path))


def test_egtr_preprocess_is_picklable_and_rebuilds_extractor_in_worker(tmp_path, monkeypatch):
    import pickle
    from sgal.sgg import egtr as E

    class FE:                                                    # simula a classe do repositório, impossível de serializar
        def __reduce__(self):
            raise pickle.PicklingError("classe do repositório não serializável")

        def __call__(self, images, return_tensors):
            return {"pixel_values": torch.zeros(1, 3, 4, 4)}

    pre = E._FeatureExtractorPre(FE(), str(tmp_path), "SenseTime/deformable-detr", 800, 1333)
    clone = pickle.loads(pickle.dumps(pre))                      # o extrator não segue para o worker
    assert clone.fe is None and clone.args == pre.args
    built = []
    monkeypatch.setattr(E, "_build_feature_extractor", lambda *a: built.append(a) or FE())
    assert clone("img").shape == (3, 4, 4) and clone("img").shape == (3, 4, 4)
    assert built == [pre.args]                                   # reconstruído uma única vez


def test_egtr_pad_without_legacy_method_matches_padding_and_mask():
    g = object.__new__(EGTRGenerator)
    g.fe = object()                                              # sem pad_and_create_pixel_mask (transformers 5.x)
    a, b = torch.ones(3, 4, 6), torch.full((3, 5, 3), 2.0)
    enc = g._pad([a, b])
    assert enc["pixel_values"].shape == (2, 3, 5, 6) and enc["pixel_mask"].dtype == torch.long
    assert enc["pixel_mask"][0].sum() == 4 * 6 and enc["pixel_mask"][1].sum() == 5 * 3
    assert enc["pixel_values"][0, :, 4:].eq(0).all() and enc["pixel_values"][1, :, :, 3:].eq(0).all()
    assert torch.equal(enc["pixel_values"][1, :, :5, :3], b)


def test_egtr_deformable_attention_shim_calls_pytorch_core_without_kernel():
    from sgal.sgg.egtr import _use_pytorch_deformable_attention
    calls = []
    mod = types.SimpleNamespace(MultiScaleDeformableAttention=None,
                                ms_deform_attn_core_pytorch=lambda *a: calls.append(a) or "saida")
    assert _use_pytorch_deformable_attention(mod)
    out = mod.MultiScaleDeformableAttentionFunction.apply("v", "shapes", "start", "loc", "w", 64)
    assert out == "saida" and calls == [("v", "shapes", "loc", "w")]       # o mesmo que o fallback do repositório
    kernel = object()
    mod2 = types.SimpleNamespace(MultiScaleDeformableAttention=kernel)       # com kernel compilado, nada muda
    assert not _use_pytorch_deformable_attention(mod2) and not hasattr(mod2, "MultiScaleDeformableAttentionFunction")


def test_model_summary_lists_layers_params_and_collapses_module_lists():
    from sgal.sgg.base import model_summary
    net = torch.nn.Sequential()
    net.add_module("backbone", torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.ReLU()))
    net.add_module("heads", torch.nn.ModuleList([torch.nn.Linear(3, 2) for _ in range(5)]))
    txt = model_summary(net, depth=2)
    assert "backbone" in txt and "heads" in txt and "x5" in txt
    assert txt.count("Linear") == 2                              # backbone.0 e heads.0; os demais elementos são omitidos
    assert "heads.3" not in txt
    assert f"total: {sum(p.numel() for p in net.parameters())}" in txt.replace(".", "")
    assert "cpu" in txt
    assert "backbone.0" in model_summary(net, depth=2) and "backbone.0" not in model_summary(net, depth=1)
