"""Obtenção automática dos repositórios e dos pesos dos modelos de SGG (RelTR e EGTR).

``ensure_sgg`` verifica se a pasta de cada modelo existe e está completa. Quando falta o repositório,
ele é clonado novamente (``git``). Quando faltam os pesos, são baixados do Google Drive (``gdown``).
Nada é apagado: uma pasta existente porém incompleta e não vazia gera erro, para não destruir arquivos
do usuário. Os downloads são feitos em pasta temporária e movidos ao destino só ao final, de modo que uma
interrupção não deixa um arquivo parcial passando por válido.

Disposição em ``base_dir``::

    <base_dir>/RelTR/                      repositório (yrcong/RelTR)
    <base_dir>/RelTR/ckpt/checkpoint0149.pth
    <base_dir>/egtr/                       repositório (naver-ai/egtr)
    <base_dir>/artifacts/egtr_vg/          config.json e checkpoints/epoch=*.ckpt
    <base_dir>/Pix2Grp_CVPR2024/           repositório (SHTUPLUS/Pix2Grp_CVPR2024)
    <base_dir>/Pix2Grp_CVPR2024/ckpt/vg_sgg.pth    pesos (Hugging Face, cerca de 920 MB)
    <base_dir>/Graph-RCNN/                 repositório (jayden118/Graph-RCNN)
    <base_dir>/Graph-RCNN/ckpt/sg_baseline_ckpt.pth    pesos fornecidos pelo usuário (sem download automático)

Segurança: os repositórios clonados contêm código que será executado e os pesos são pickles. Os
repositórios são clonados do ramo padrão, sem versão fixa. Para fixar uma versão, preencher ``ref`` em
``SGG_ASSETS`` com o hash do commit revisado. Os arquivos baixados são registrados com SHA-256 em
``.sgal_asset.json`` para rastreabilidade. O carregamento dos pesos usa ``weights_only=True`` por padrão.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

SKIP_ENV = "SGAL_SKIP_SGG_CHECK"


class SGGAssetError(RuntimeError):
    """Falha ao obter repositório ou pesos de um modelo de SGG."""


SGG_ASSETS: Dict[str, dict] = {
    "reltr": {
        "repo_url": "https://github.com/yrcong/RelTR.git",
        "repo_dir": "RelTR",
        "ref": None,
        "repo_sentinels": ("inference.py", "models/reltr.py", "util/misc.py"),
        "weights": {
            "kind": "file",
            "gdrive_id": "1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD",
            "dest": "RelTR/ckpt/checkpoint0149.pth",          # relativo a base_dir
            "min_bytes": 10_000_000,
            "page": "https://drive.google.com/file/d/1id6oD_iwiNDD6HyCn2ORgRTIKkPD3tUD/view",
        },
    },
    "egtr": {
        "repo_url": "https://github.com/naver-ai/egtr.git",
        "repo_dir": "egtr",
        "ref": None,
        "repo_sentinels": ("evaluate_egtr.py", "model/egtr.py"),
        "weights": {
            "kind": "artifact",
            "gdrive_id": "18phcRxbrEI7HqIuM2OLAPuwAF5k3pUC2",
            "dest": "artifacts/egtr_vg",
            "min_bytes": 10_000_000,
            "page": "https://drive.google.com/file/d/18phcRxbrEI7HqIuM2OLAPuwAF5k3pUC2/view",
        },
    },
    "pix2grp": {
        "repo_url": "https://github.com/SHTUPLUS/Pix2Grp_CVPR2024.git",
        "repo_dir": "Pix2Grp_CVPR2024",
        "ref": None,
        "repo_sentinels": ("evaluate.py", "lavis/models/blip_models/blip_rel_det_pgsg.py",
                           "all_categories_dict/vg/vg_motif_anno/categories_dict.json"),
        "weights": {
            "kind": "file",
            "url": "https://huggingface.co/rj979797/PGSG-CVPR2024/resolve/main/vg_sgg.pth",     # 967.644.081 bytes
            "dest": "Pix2Grp_CVPR2024/ckpt/vg_sgg.pth",
            "min_bytes": 900_000_000,
            "page": "https://huggingface.co/rj979797/PGSG-CVPR2024/tree/main",
        },
    },
    "graphrcnn": {
        "repo_url": "https://github.com/jayden118/Graph-RCNN.git",
        "repo_dir": "Graph-RCNN",
        "ref": None,
        "repo_sentinels": ("main.py", "lib/scene_parser/parser.py", "configs/sgg_res101_step.yaml"),
        "weights": {
            "kind": "file",
            "manual": True,                                     # sem download automático: o usuário fornece o arquivo
            "dest": "Graph-RCNN/ckpt/sg_baseline_ckpt.pth",
            "min_bytes": 500_000_000,                           # o arquivo tem 548.324.606 bytes
            "page": "https://github.com/jayden118/Graph-RCNN",
        },
    },
}


# ----------------------------------------------------------------------------- operações externas
def git_clone(url: str, dest: str, ref: Optional[str] = None) -> None:
    """Clona ``url`` em ``dest`` (que ainda não existe). Com ``ref``, faz checkout dessa revisão."""
    if shutil.which("git") is None:
        raise SGGAssetError("o programa 'git' não foi encontrado no PATH. Instale o git para clonar o repositório.")
    cmd = ["git", "clone", url, dest] if ref else ["git", "clone", "--depth", "1", url, dest]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SGGAssetError(f"falha ao clonar {url}: {r.stderr.strip()[-400:]}")
    if ref:
        r = subprocess.run(["git", "-C", dest, "checkout", ref], capture_output=True, text=True)
        if r.returncode != 0:
            raise SGGAssetError(f"falha ao selecionar a revisão {ref!r} de {url}: {r.stderr.strip()[-400:]}")


def url_download(url: str, out_path: str) -> None:
    """Baixa ``url`` (HTTPS) para ``out_path`` com a biblioteca padrão, em blocos."""
    import urllib.error
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(out_path, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
    except (urllib.error.URLError, OSError) as e:
        raise SGGAssetError(f"falha ao baixar {url}: {e}") from e


def gdrive_download(file_id: str, out_path: str) -> None:
    """Baixa um arquivo público do Google Drive para ``out_path`` usando o pacote ``gdown``."""
    try:
        import gdown  # type: ignore
    except ImportError as e:
        raise SGGAssetError("o pacote 'gdown' é necessário para baixar os pesos. Instale com: pip install gdown") from e
    got = gdown.download(id=file_id, output=out_path, quiet=False)
    if not got or not os.path.exists(out_path):
        raise SGGAssetError("o Google Drive recusou o download (cota excedida ou arquivo indisponível)")


# ----------------------------------------------------------------------------- validações
def repo_ok(path: Path, sentinels: Sequence[str]) -> bool:
    return path.is_dir() and all((path / s).is_file() for s in sentinels)


def _has_ckpt(art: Path) -> bool:
    return (art / "config.json").is_file() and any((art / "checkpoints").glob("epoch=*.ckpt"))


def weights_ok(name: str, dest: Path) -> bool:
    w = SGG_ASSETS[name]["weights"]
    if w["kind"] == "file":
        return dest.is_file() and dest.stat().st_size >= w["min_bytes"]
    return dest.is_dir() and _has_ckpt(dest)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _looks_like_html(path: str) -> bool:
    with open(path, "rb") as f:
        head = f.read(512).lstrip().lower()
    return head.startswith(b"<!doctype html") or head.startswith(b"<html")


def _safe_extract(archive: str, out_dir: str) -> None:
    """Extrai zip ou tar rejeitando caminhos absolutos, ``..`` e vínculos simbólicos."""
    root = os.path.realpath(out_dir)

    def check(name: str):
        target = os.path.realpath(os.path.join(out_dir, name))
        if os.path.isabs(name) or not (target == root or target.startswith(root + os.sep)):
            raise SGGAssetError(f"arquivo compactado rejeitado: caminho inseguro {name!r}")

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                check(n)
            z.extractall(out_dir)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as t:
            for m in t.getmembers():
                check(m.name)
                if m.issym() or m.islnk() or m.isdev():
                    raise SGGAssetError(f"arquivo compactado rejeitado: membro especial {m.name!r}")
            t.extractall(out_dir)
    else:
        raise SGGAssetError("o arquivo baixado não é um zip nem um tar. Formato do artefato não reconhecido.")


def _find_artifact_dir(root: Path) -> Optional[Path]:
    for cfg in sorted(root.rglob("config.json"), key=lambda p: len(p.parts)):
        if _has_ckpt(cfg.parent):
            return cfg.parent
    return None


# ----------------------------------------------------------------------------- etapas
def _ensure_repo(name: str, path: Path, log: Callable[[str], None]) -> Path:
    spec = SGG_ASSETS[name]
    base_dir = path.parent
    if repo_ok(path, spec["repo_sentinels"]):
        return path
    only_weights = path.is_dir() and {c.name for c in path.iterdir()} <= {"ckpt"}   # pesos baixados antes do clone
    if path.exists() and not only_weights and (not path.is_dir() or any(path.iterdir())):
        raise SGGAssetError(
            f"a pasta {path} existe, mas está incompleta (faltam {list(spec['repo_sentinels'])}). Nada foi apagado. "
            f"Remova ou renomeie a pasta para que o repositório seja clonado novamente.")
    log(f"[sgg] repositório de {name} ausente em {path}. Clonando {spec['repo_url']}")
    base_dir.mkdir(parents=True, exist_ok=True)
    if path.is_dir() and not any(path.iterdir()):       # pasta vazia criada antes
        path.rmdir()
    tmp = Path(tempfile.mkdtemp(prefix=f".clone_{name}_", dir=base_dir)) / path.name
    try:
        git_clone(spec["repo_url"], str(tmp), spec.get("ref"))
        if not repo_ok(tmp, spec["repo_sentinels"]):
            raise SGGAssetError(f"o repositório clonado de {name} não contém os arquivos esperados "
                                f"{list(spec['repo_sentinels'])}. O repositório pode ter mudado de estrutura.")
        if path.exists():                               # só há ckpt/: o clone completa sem sobrescrever
            def keep_existing(src, dst, *, follow_symlinks=True):
                if not os.path.exists(dst):
                    shutil.copy2(src, dst, follow_symlinks=follow_symlinks)
            shutil.copytree(tmp, path, dirs_exist_ok=True, copy_function=keep_existing)
        else:
            shutil.move(str(tmp), str(path))
    finally:
        shutil.rmtree(tmp.parent, ignore_errors=True)   # pasta temporária criada por esta função
    return path


def _ensure_weights(name: str, dest: Path, log: Callable[[str], None]) -> Path:
    spec = SGG_ASSETS[name]["weights"]
    if weights_ok(name, dest):
        return dest
    if dest.exists() and (dest.is_file() or any(dest.iterdir())):
        raise SGGAssetError(f"{dest} existe, mas parece incompleto ou corrompido. Nada foi apagado. "
                            f"Remova ou renomeie para baixar novamente.")
    if spec.get("manual"):
        raise SGGAssetError(f"pesos de {name} ausentes em {dest}. Não há download automático: obtenha o arquivo "
                            f"(ver {spec['page']}) e informe o caminho com --checkpoint.")
    log(f"[sgg] pesos de {name} ausentes em {dest}. Baixando ({spec['page']})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmpdir = Path(tempfile.mkdtemp(prefix=f".dl_{name}_", dir=dest.parent))
    try:
        raw = str(tmpdir / "download.bin")
        if "url" in spec:
            url_download(spec["url"], raw)
        else:
            gdrive_download(spec["gdrive_id"], raw)
        size = os.path.getsize(raw)
        if _looks_like_html(raw) or size < spec["min_bytes"]:
            raise SGGAssetError(f"o arquivo baixado é inválido ({size} bytes, possivelmente uma página de erro do "
                                f"Google Drive). Baixe manualmente em {spec['page']} e salve em {dest}.")
        digest = _sha256(raw)
        if spec["kind"] == "file":
            if dest.exists():
                dest.rmdir() if dest.is_dir() else dest.unlink()
            shutil.move(raw, str(dest))
            Path(str(dest) + ".sgal_asset.json").write_text(json.dumps({"sha256": digest, "bytes": size,
                                                                        "source": spec["page"]}))
        else:
            ex = tmpdir / "extracted"
            ex.mkdir()
            _safe_extract(raw, str(ex))
            art = _find_artifact_dir(ex)
            if art is None:
                raise SGGAssetError("o arquivo do EGTR não contém 'config.json' junto de 'checkpoints/epoch=*.ckpt'. "
                                    f"Baixe manualmente em {spec['page']} e organize em {dest}.")
            if dest.exists():
                dest.rmdir()
            shutil.move(str(art), str(dest))
            (dest / ".sgal_asset.json").write_text(json.dumps({"sha256": digest, "bytes": size, "source": spec["page"]}))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)       # pasta temporária criada por esta função
    return dest


def _absolute(path) -> Path:
    """Caminho absoluto e normalizado, mesmo se inexistente (``Path.resolve`` não o faz no Python 3.8 do Windows)."""
    return Path(os.path.abspath(Path(path).expanduser()))


def _resolve_paths(name: str, base: Path, override: Optional[dict]) -> tuple:
    """Caminhos de repositório e pesos: os informados em ``override`` ou os padrões sob ``base``."""
    spec = SGG_ASSETS[name]
    ov = override or {}
    repo = _absolute(ov["repo_path"]) if ov.get("repo_path") else base / spec["repo_dir"]
    if ov.get("weights_path"):
        wdest = _absolute(ov["weights_path"])
    else:
        rel = spec["weights"]["dest"]
        prefix = spec["repo_dir"] + "/"
        wdest = repo / rel[len(prefix):] if rel.startswith(prefix) else base / rel   # pesos dentro do repositório
    return repo, wdest


def ensure_sgg(names: Sequence[str] = ("reltr", "egtr"), base_dir: str = "sgg_models", download: bool = True,
               log: Callable[[str], None] = print, overrides: Optional[Dict[str, dict]] = None) -> Dict[str, dict]:
    """Garante repositório e pesos de cada modelo.

    Por padrão os caminhos ficam sob ``base_dir``. ``overrides[nome]`` aceita ``repo_path`` e ``weights_path``
    para usar locais próprios, e o que estiver ausente nesses locais é clonado ou baixado exatamente ali
    (caminhos relativos valem a partir da pasta atual). Se só ``repo_path`` for dado, os pesos do RelTR ficam
    em ``<repo_path>/ckpt/``. Para o EGTR, se ``weights_path`` terminar em ``.ckpt``, é usado esse arquivo
    diretamente (sem a pasta de artefato) e só o repositório é clonado se faltar.

    Devolve ``{nome: argumentos para load_sgg}``: ``{"repo_path", "checkpoint"}`` para o RelTR e
    ``{"repo_path", "artifact_path"}`` para o EGTR (``{"repo_path", "checkpoint"}`` no modo por arquivo). Com ``download=False`` apenas verifica e levanta
    ``SGGAssetError`` se algo faltar. A variável de ambiente ``SGAL_SKIP_SGG_CHECK=1`` desativa a verificação
    (devolve os caminhos esperados sem checar). Levanta ``SGGAssetError`` em qualquer falha.
    """
    base = _absolute(base_dir)
    out: Dict[str, dict] = {}
    for n in names:
        if n not in SGG_ASSETS:
            raise ValueError(f"SGG desconhecido: {n!r}. Opções: {list(SGG_ASSETS)}")
        spec = SGG_ASSETS[n]
        repo, wdest = _resolve_paths(n, base, (overrides or {}).get(n))
        single_ckpt = n == "egtr" and wdest.suffix.lower() == ".ckpt"     # EGTR por arquivo .ckpt, sem pasta de artefato
        if os.environ.get(SKIP_ENV) != "1":
            if single_ckpt:
                if download:
                    _ensure_repo(n, repo, log)
                elif not repo_ok(repo, spec["repo_sentinels"]):
                    raise SGGAssetError(f"{n}: repositório ausente ({repo})")
                if not wdest.is_file():
                    raise SGGAssetError(f"{n}: checkpoint não encontrado em {wdest}. Os pesos indicados por arquivo "
                                        f"não são baixados automaticamente.")
            elif not download:
                if not repo_ok(repo, spec["repo_sentinels"]) or not weights_ok(n, wdest):
                    raise SGGAssetError(f"{n}: repositório ou pesos ausentes ({repo}, {wdest})")
            else:
                _ensure_repo(n, repo, log)
                _ensure_weights(n, wdest, log)
        key = "checkpoint" if (spec["weights"]["kind"] == "file" or single_ckpt) else "artifact_path"
        out[n] = {"repo_path": str(repo), key: str(wdest)}
    return out
