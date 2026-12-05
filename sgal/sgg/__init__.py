from .base import SceneGraphGenerator


def load_sgg(name: str, **kwargs) -> SceneGraphGenerator:
    """Instancia um gerador pelo nome ('reltr' ou 'egtr')."""
    name = name.lower()
    if name == "reltr":
        from .reltr import RelTRGenerator
        return RelTRGenerator(**kwargs)
    if name == "egtr":
        from .egtr import EGTRGenerator
        return EGTRGenerator(**kwargs)
    raise ValueError(f"SGG desconhecido: {name!r}. Opções: 'reltr', 'egtr'")
