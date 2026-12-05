import json
import os
import sys
import zipfile
from pathlib import Path

import pytest

from sgal.sgg import assets as A
from sgal.sgg.assets import SGGAssetError, ensure_sgg


@pytest.fixture(autouse=True)
def _no_skip(monkeypatch):
    monkeypatch.delenv(A.SKIP_ENV, raising=False)
    monkeypatch.setattr(A, "SGG_ASSETS", {k: {**v, "weights": {**v["weights"], "min_bytes": 100}} for k, v in A.SGG_ASSETS.items()})


class Calls:
    def __init__(self):
        self.clone, self.dl = [], []


@pytest.fixture
def fake(monkeypatch):
    calls = Calls()

    def clone(url, dest, ref=None):
        calls.clone.append(url)
        sentinels = next(v["repo_sentinels"] for v in A.SGG_ASSETS.values() if v["repo_url"] == url)
        for s in sentinels:
            f = Path(dest) / s
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("# stub")

    def download(file_id, out):
        calls.dl.append(file_id)
        if file_id == A.SGG_ASSETS["reltr"]["weights"]["gdrive_id"]:
            Path(out).write_bytes(b"\x80" * 500)
        else:                                                         # artefato do EGTR em zip, com uma pasta no topo
            with zipfile.ZipFile(out, "w") as z:
                z.writestr("egtr_vg/config.json", "{}")
                z.writestr("egtr_vg/checkpoints/epoch=3.ckpt", b"\x00" * 300)

    monkeypatch.setattr(A, "git_clone", clone)
    monkeypatch.setattr(A, "gdrive_download", download)
    return calls


def test_clone_and_download_when_missing_then_idempotent(tmp_path, fake):
    base = tmp_path / "models"
    paths = ensure_sgg(["reltr", "egtr"], str(base), log=lambda m: None)
    assert len(fake.clone) == 2 and len(fake.dl) == 2
    assert (base / "RelTR" / "inference.py").is_file() and (base / "RelTR" / "ckpt" / "checkpoint0149.pth").is_file()
    assert paths["reltr"]["checkpoint"] == str((base / "RelTR" / "ckpt" / "checkpoint0149.pth").resolve())
    art = Path(paths["egtr"]["artifact_path"])
    assert (art / "config.json").is_file() and list((art / "checkpoints").glob("epoch=*.ckpt"))
    meta = json.loads((art / ".sgal_asset.json").read_text())
    assert len(meta["sha256"]) == 64
    assert not [p for p in base.rglob("*") if p.name.startswith((".clone_", ".dl_"))]      # sem restos temporários
    ensure_sgg(["reltr", "egtr"], str(base), log=lambda m: None)                           # segunda vez: nada a fazer
    assert len(fake.clone) == 2 and len(fake.dl) == 2


def test_removed_folder_is_recloned_and_redownloaded(tmp_path, fake):
    import shutil
    base = tmp_path / "m"
    ensure_sgg(["reltr"], str(base), log=lambda m: None)
    shutil.rmtree(base / "RelTR")                                   # o usuário apagou a pasta do modelo
    ensure_sgg(["reltr"], str(base), log=lambda m: None)
    assert len(fake.clone) == 2 and len(fake.dl) == 2
    assert (base / "RelTR" / "ckpt" / "checkpoint0149.pth").is_file()


def test_only_missing_part_is_fetched(tmp_path, fake):
    import shutil
    base = tmp_path / "m"
    ensure_sgg(["egtr"], str(base), log=lambda m: None)
    shutil.rmtree(base / "egtr")                                    # só o repositório some, os pesos ficam fora dele
    ensure_sgg(["egtr"], str(base), log=lambda m: None)
    assert len(fake.clone) == 2 and len(fake.dl) == 1
    shutil.rmtree(base / "artifacts")                               # só os pesos somem
    ensure_sgg(["egtr"], str(base), log=lambda m: None)
    assert len(fake.clone) == 2 and len(fake.dl) == 2


def test_weights_present_before_clone_are_kept(tmp_path, fake):
    base = tmp_path / "m"
    ck = base / "RelTR" / "ckpt"
    ck.mkdir(parents=True)
    (ck / "checkpoint0149.pth").write_bytes(b"\x80" * 500)
    ensure_sgg(["reltr"], str(base), log=lambda m: None)
    assert len(fake.clone) == 1 and fake.dl == []                    # clonou, não baixou de novo
    assert (base / "RelTR" / "inference.py").is_file() and (ck / "checkpoint0149.pth").stat().st_size == 500


def test_incomplete_nonempty_folder_is_never_deleted(tmp_path, fake):
    base = tmp_path / "m"
    (base / "RelTR").mkdir(parents=True)
    (base / "RelTR" / "meu_arquivo.py").write_text("trabalho do usuário")
    with pytest.raises(SGGAssetError, match="Nada foi apagado"):
        ensure_sgg(["reltr"], str(base), log=lambda m: None)
    assert (base / "RelTR" / "meu_arquivo.py").read_text() == "trabalho do usuário" and fake.clone == []


def test_download_failures_leave_no_partial_file(tmp_path, monkeypatch, fake):
    base = tmp_path / "m"

    def html_page(file_id, out):
        Path(out).write_bytes(b"<!DOCTYPE html><html>quota exceeded</html>" + b" " * 400)

    monkeypatch.setattr(A, "gdrive_download", html_page)
    with pytest.raises(SGGAssetError, match="inválido"):
        ensure_sgg(["reltr"], str(base), log=lambda m: None)
    assert not (base / "RelTR" / "ckpt" / "checkpoint0149.pth").exists()
    assert not [p for p in base.rglob(".dl_*")]

    def refuse(file_id, out):
        raise SGGAssetError("o Google Drive recusou o download")

    monkeypatch.setattr(A, "gdrive_download", refuse)
    with pytest.raises(SGGAssetError, match="recusou"):
        ensure_sgg(["reltr"], str(base), log=lambda m: None)


def test_clone_with_unexpected_structure_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "git_clone", lambda url, dest, ref=None: Path(dest).mkdir(parents=True))
    monkeypatch.setattr(A, "gdrive_download", lambda *a: None)
    with pytest.raises(SGGAssetError, match="não contém os arquivos esperados"):
        ensure_sgg(["reltr"], str(tmp_path / "m"), log=lambda m: None)
    assert not (tmp_path / "m" / "RelTR").exists()


def test_archive_with_path_traversal_is_rejected(tmp_path, monkeypatch, fake):
    def evil(file_id, out):
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("../../escapou.txt", "x" * 300)
            z.writestr("config.json", "{}")
    monkeypatch.setattr(A, "gdrive_download", evil)
    with pytest.raises(SGGAssetError, match="caminho inseguro"):
        ensure_sgg(["egtr"], str(tmp_path / "m"), log=lambda m: None)
    assert not (tmp_path / "escapou.txt").exists()


def test_archive_without_config_is_rejected(tmp_path, monkeypatch, fake):
    def only_ckpt(file_id, out):
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("data.pkl", b"\x00" * 400)
    monkeypatch.setattr(A, "gdrive_download", only_ckpt)
    with pytest.raises(SGGAssetError, match="config.json"):
        ensure_sgg(["egtr"], str(tmp_path / "m"), log=lambda m: None)
    assert not (tmp_path / "m" / "artifacts" / "egtr_vg").exists()


def test_check_only_mode_and_skip_env(tmp_path, fake, monkeypatch):
    with pytest.raises(SGGAssetError):
        ensure_sgg(["reltr"], str(tmp_path / "m"), download=False)
    assert fake.clone == [] and fake.dl == []
    monkeypatch.setenv(A.SKIP_ENV, "1")
    paths = ensure_sgg(["reltr"], str(tmp_path / "m"))               # ignora a verificação
    assert paths["reltr"]["repo_path"].endswith("RelTR") and fake.clone == []
    with pytest.raises(ValueError):
        ensure_sgg(["detr"], str(tmp_path))


def test_script_helper_required_vs_optional(tmp_path, fake, monkeypatch, capsys):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import argparse
    import _common as C
    p = argparse.ArgumentParser(); C.add_sgg_assets_args(p)
    a = p.parse_args(["--sgg-dir", str(tmp_path / "m")])
    out = C.ensure_sgg_assets(a)                                     # verifica ambos
    assert set(out) == {"reltr", "egtr"} and len(fake.clone) == 2
    # falha em modelo opcional vira aviso, em obrigatório interrompe
    fake_dl = A.gdrive_download
    monkeypatch.setattr(A, "gdrive_download", lambda *x: (_ for _ in ()).throw(SGGAssetError("sem rede")))
    a2 = p.parse_args(["--sgg-dir", str(tmp_path / "m2")])
    assert C.ensure_sgg_assets(a2) == {}
    assert "[aviso]" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        C.ensure_sgg_assets(a2, required=("reltr",))
    a4 = p.parse_args(["--sgg-dir", str(tmp_path / "m4")])
    monkeypatch.setattr(A, "gdrive_download", fake_dl)
    assert set(C.ensure_sgg_assets(a4, only=("reltr",))) == {"reltr"}        # só o modelo pedido
    assert not (tmp_path / "m4" / "egtr").exists()
    a3 = p.parse_args(["--sgg-dir", str(tmp_path / "m3"), "--no-sgg-check"])
    assert set(C.ensure_sgg_assets(a3)) == {"reltr", "egtr"} and not (tmp_path / "m3").exists()
    monkeypatch.delenv(A.SKIP_ENV, raising=False)


def test_explicit_paths_are_created_where_requested(tmp_path, fake, monkeypatch):
    """--repo RelTR --checkpoint ckpt/checkpoint0149.pth (relativos à pasta atual)."""
    monkeypatch.chdir(tmp_path)
    out = ensure_sgg(["reltr"], str(tmp_path / "unused"), log=lambda m: None,
                     overrides={"reltr": {"repo_path": "RelTR", "weights_path": "ckpt/checkpoint0149.pth"}})
    assert (tmp_path / "RelTR" / "inference.py").is_file() and (tmp_path / "ckpt" / "checkpoint0149.pth").is_file()
    assert out["reltr"] == {"repo_path": str(tmp_path / "RelTR"), "checkpoint": str(tmp_path / "ckpt" / "checkpoint0149.pth")}
    assert not (tmp_path / "unused").exists() and len(fake.clone) == 1 and len(fake.dl) == 1
    ensure_sgg(["reltr"], str(tmp_path / "unused"), log=lambda m: None,
               overrides={"reltr": {"repo_path": "RelTR", "weights_path": "ckpt/checkpoint0149.pth"}})
    assert len(fake.clone) == 1 and len(fake.dl) == 1                 # já existem: nada a refazer


def test_only_repo_override_puts_reltr_weights_inside_repo(tmp_path, fake):
    out = ensure_sgg(["reltr"], str(tmp_path / "b"), log=lambda m: None,
                     overrides={"reltr": {"repo_path": str(tmp_path / "meu" / "RelTR")}})
    assert out["reltr"]["checkpoint"] == str(tmp_path / "meu" / "RelTR" / "ckpt" / "checkpoint0149.pth")
    assert Path(out["reltr"]["checkpoint"]).is_file()


def test_egtr_single_ckpt_file_skips_artifact_download(tmp_path, fake):
    ck = tmp_path / "ckpt" / "egtr-epoch=03-validation_loss=1.71.ckpt"
    ck.parent.mkdir()
    ck.write_bytes(b"\x00" * 300)
    base = tmp_path / "m"
    out = ensure_sgg(["egtr"], str(base), log=lambda m: None, overrides={"egtr": {"weights_path": str(ck)}})
    assert out["egtr"]["checkpoint"] == str(ck.resolve()) and "artifact_path" not in out["egtr"]
    assert fake.clone == [A.SGG_ASSETS["egtr"]["repo_url"]] and fake.dl == []      # só o repositório, sem baixar pesos
    assert not (base / "artifacts").exists()


def test_egtr_single_ckpt_missing_file_is_an_error_without_download(tmp_path, fake):
    with pytest.raises(SGGAssetError, match="checkpoint não encontrado"):
        ensure_sgg(["egtr"], str(tmp_path / "m"), log=lambda m: None,
                   overrides={"egtr": {"weights_path": str(tmp_path / "falta.ckpt")}})
    assert fake.dl == []
