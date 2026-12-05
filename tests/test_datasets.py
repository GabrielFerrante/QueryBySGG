import csv
import json
import os

import numpy as np
import pytest
import torch
from PIL import Image

from sgal.datasets import (CocoCaptions, LaionSubset, VisualGenomeCaptions, build_dataset, collate_image_captions,
                           make_dataloader, make_pool_dataloader)
from sgal.graphs import SceneGraphStore
from sgal.testing import SyntheticImageCaptionDataset, make_synthetic_store


def jpg(path, size=(40, 30), color=(10, 20, 30)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, color).save(path)


@pytest.fixture
def coco_root(tmp_path):
    root = tmp_path / "coco"
    imgs = [{"id": 30, "file_name": "c.jpg", "width": 40, "height": 30},
            {"id": 10, "file_name": "a.jpg", "width": 40, "height": 30},
            {"id": 20, "file_name": "b.jpg", "width": 40, "height": 30}]
    anns = [{"image_id": 10, "id": 1, "caption": "A  dog\n running."}, {"image_id": 10, "id": 2, "caption": "a dog"},
            {"image_id": 20, "id": 3, "caption": "two cats"}]
    os.makedirs(root / "annotations")
    json.dump({"images": imgs, "annotations": anns}, open(root / "annotations" / "captions_train2017.json", "w"))
    for f in ("a.jpg", "b.jpg"):
        jpg(str(root / "train2017" / f))
    (root / "train2017" / "c.jpg").write_bytes(b"not an image")          # corrompida
    return str(root)


def test_coco(coco_root):
    ds = CocoCaptions(coco_root)
    assert len(ds) == 3 and ds.image_keys == ["10", "20", "30"]            # ordenado por id
    assert ds.captions(0) == ["A dog running.", "a dog"] and ds.captions(2) == []
    item = ds[0]
    assert item["valid"] and item["image"].size == (40, 30) and item["index"] == 0 and item["image_key"] == "10"
    assert not ds[2]["valid"]                                              # corrompida: marcada, sem exceção
    assert CocoCaptions(coco_root, max_images=2).image_keys == ["10", "20"]
    assert ds.image_size(0) == (40, 30)
    assert build_dataset("coco", coco_root).name == "coco"


def test_collate_and_dataloaders(coco_root):
    import torchvision.transforms as T
    ds = CocoCaptions(coco_root)
    dl = make_dataloader(ds, batch_size=2, num_workers=0)
    b = next(iter(dl))
    assert isinstance(b["image"], list) and b["index"].tolist() == [0, 1] and b["valid"].tolist() == [True, True]
    assert b["captions"][0] == ["A dog running.", "a dog"]
    tf = T.Compose([T.Resize((16, 16)), T.ToTensor()])
    dl = make_dataloader(ds, indices=[1, 0], batch_size=2, num_workers=0, image_transform=tf)
    b = next(iter(dl))
    assert b["image"].shape == (2, 3, 16, 16) and b["index"].tolist() == [1, 0] and b["position"] == [0, 1]
    ds_t = CocoCaptions(coco_root, transform=tf)                           # transform direto no dataset
    assert next(iter(make_dataloader(ds_t, batch_size=3, num_workers=0)))["valid"].tolist() == [True, True, False]
    dl = make_dataloader(ds, batch_size=3, num_workers=0, shuffle=True, seed=1)
    order1 = next(iter(dl))["index"].tolist()
    order2 = next(iter(make_dataloader(ds, batch_size=3, num_workers=0, shuffle=True, seed=1)))["index"].tolist()
    assert order1 == order2


def test_pool_dataloader_maps_pool_to_dataset_indices():
    ds = SyntheticImageCaptionDataset(n=10)
    store = make_synthetic_store(5)
    store.a["dataset_index"][:] = [9, 8, 7, 6, 5]
    dl = make_pool_dataloader(ds, store, [0, 3], batch_size=2, num_workers=0)
    assert next(iter(dl))["index"].tolist() == [9, 6]


def test_vg(tmp_path):
    root = tmp_path / "vg"
    jpg(str(root / "VG_100K" / "2.jpg")); jpg(str(root / "VG_100K" / "1.jpg")); jpg(str(root / "VG_100K_2" / "3.jpg"))
    jpg(str(root / "VG_100K_2" / "4.jpg"))
    (root / "VG_100K" / "notes.txt").write_text("x")
    regions = [{"id": 1, "regions": [{"phrase": "a  red car"}, {"phrase": "A red car"}, {"phrase": "tree"}]},
               {"id": 2, "regions": [{"phrase": "man"}]}, {"id": 3, "regions": []}]       # id 4 sem regiões
    json.dump(regions, open(root / "region_descriptions.json", "w"))
    rels = [{"image_id": 1, "relationships": [{"predicate": "ON", "subject": {"name": "Car"}, "object": {"names": ["Road"]}}]},
            {"image_id": 2, "relationships": []}]
    json.dump(rels, open(root / "relationships.json", "w"))
    ds = VisualGenomeCaptions(str(root), relationships_file="relationships.json")
    assert ds.image_keys == ["1", "2", "3"]                                # união das partes, só com regiões
    assert ds.captions(0) == ["a red car", "tree"] and ds.captions(2) == []
    assert ds.reference_triples(0) == [("car", "on", "road")] and ds.reference_triples(1) == []
    assert ds[0]["valid"] and os.path.isdir(root / ".sgal_cache")
    assert VisualGenomeCaptions(str(root), max_captions=1).captions(0) == ["a red car"]
    again = VisualGenomeCaptions(str(root))                                # segunda leitura usa o cache
    assert again.captions(0) == ["a red car", "tree"] and again.reference_triples(0) is None
    with pytest.raises(FileNotFoundError):
        VisualGenomeCaptions(str(tmp_path / "vazio"))


def test_vg_scene_graphs_json_resolves_ids_to_names(tmp_path):
    root = tmp_path / "vg"
    jpg(str(root / "VG_100K" / "1.jpg")); jpg(str(root / "VG_100K_2" / "2.jpg"))
    json.dump([{"id": 1, "regions": [{"phrase": "a man"}]}, {"id": 2, "regions": [{"phrase": "a dog"}]}],
              open(root / "region_descriptions.json", "w"))
    sg = [{"image_id": 1,
           "objects": [{"object_id": 10, "names": ["Man"]}, {"object_id": 11, "names": ["Hat"]}],
           "relationships": [{"predicate": "Wearing  A", "subject_id": 10, "object_id": 11},
                             {"predicate": "on", "subject_id": 10, "object_id": 99}]},       # objeto inexistente: descartada
          {"image_id": 2, "objects": [], "relationships": []}]
    json.dump(sg, open(root / "scene_graphs.json", "w"))
    ds = VisualGenomeCaptions(str(root), relationships_file="scene_graphs.json")
    assert ds.reference_triples(0) == [("man", "wearing a", "hat")] and ds.reference_triples(1) == []


def test_gqa_nested_and_flat_layout(tmp_path):
    for sub in ("a/images/images", "b/images"):
        root = tmp_path / sub.split("/")[0]
        jpg(str(tmp_path / sub / "n2.jpg")); jpg(str(tmp_path / sub / "10.jpg"))
        ds = build_dataset("gqa", str(root))
        assert len(ds) == 2 and ds.image_keys == ["10", "n2"] and ds.captions(0) == []
        assert ds[1]["valid"] and ds[1]["image"].size == (40, 30)
        assert len(build_dataset("gqa", str(root), max_images=1)) == 1
    with pytest.raises(FileNotFoundError):
        build_dataset("gqa", str(tmp_path / "vazio"))


def test_laion_manifest_csv_jsonl_and_scan(tmp_path):
    root = tmp_path / "laion"
    for n in ("s0/a.jpg", "s0/b.png", "s1/c.jpg"):
        jpg(str(root / n))
    with open(root / "meta.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "TEXT"]); w.writerow(["s0/a.jpg", "a  photo"]); w.writerow(["s1/c.jpg", ""])
    ds = LaionSubset(str(root), manifest="meta.csv")
    assert len(ds) == 2 and ds.image_keys == ["s0/a", "s1/c"] and ds.captions(0) == ["a photo"] and ds.captions(1) == []
    with open(root / "meta.jsonl", "w") as f:
        f.write(json.dumps({"image_path": "s0/b.png", "caption": "png one"}) + "\n")
    assert LaionSubset(str(root), manifest="meta.jsonl", caption_col="caption").captions(0) == ["png one"]
    with pytest.raises(KeyError):
        LaionSubset(str(root), manifest="meta.jsonl", caption_col="nope")
    (root / "s0" / "a.txt").write_text("from txt\n"); (root / "s1" / "c.json").write_text(json.dumps({"TEXT": "from json"}))
    os.remove(root / "meta.csv"); os.remove(root / "meta.jsonl")
    ds = LaionSubset(str(root))                                            # varredura de pasta
    assert ds.image_keys == ["s0/a", "s0/b", "s1/c"]
    assert [ds.captions(i) for i in range(3)] == [["from txt"], [], ["from json"]]
    assert ds[1]["valid"]
    with pytest.raises(FileNotFoundError):
        LaionSubset(str(tmp_path / "nada"))


def test_laion_missing_file_is_invalid_not_crash(tmp_path):
    root = tmp_path / "l"
    os.makedirs(root)
    with open(root / "m.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "caption"]); w.writerow(["ghost.jpg", "x"])
    ds = LaionSubset(str(root), manifest="m.csv")
    assert ds[0]["valid"] is False
    batch = collate_image_captions([ds[0]])
    assert batch["valid"].tolist() == [False]


def test_build_dataset_from_spec(coco_root, tmp_path):
    from sgal.datasets import build_dataset_from_spec
    lab, ds = build_dataset_from_spec(f"treino=coco,{coco_root},split=train2017,max_images=2")
    assert lab == "treino" and isinstance(ds, CocoCaptions) and len(ds) == 2
    lab, ds = build_dataset_from_spec(f"coco={coco_root}")                      # forma curta
    assert lab == "coco" and len(ds) == 3
    lab, ds = build_dataset_from_spec(f"coco={coco_root}", defaults={"coco": {"split": "train2017", "image_dir": None}})
    assert len(ds) == 3
    with pytest.raises(ValueError, match="inexistente"):
        build_dataset_from_spec(f"x=coco,{coco_root},foo=1")
    with pytest.raises(ValueError, match="tipo desconhecido"):
        build_dataset_from_spec("x=ucf101")
    with pytest.raises(ValueError, match="chave=valor"):
        build_dataset_from_spec(f"x=coco,{coco_root},split")
