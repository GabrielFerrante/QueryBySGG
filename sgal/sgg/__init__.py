from .base import SceneGraphGenerator


def load_sgg(name: str, **kwargs) -> SceneGraphGenerator:
    """Instancia um gerador pelo nome ('reltr', 'egtr', 'pix2grp' ou 'graphrcnn')."""
    name = name.lower()
    if name == "reltr":
        from .reltr import RelTRGenerator
        return RelTRGenerator(**kwargs)
    if name == "egtr":
        from .egtr import EGTRGenerator
        return EGTRGenerator(**kwargs)
    if name == "pix2grp":
        from .pix2grp import Pix2GrpGenerator
        return Pix2GrpGenerator(**kwargs)
    if name == "graphrcnn":
        from .graphrcnn import GraphRCNNGenerator
        return GraphRCNNGenerator(**kwargs)
    raise ValueError(f"SGG desconhecido: {name!r}. Opções: 'reltr', 'egtr', 'pix2grp', 'graphrcnn'")
