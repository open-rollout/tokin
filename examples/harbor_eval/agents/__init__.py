from . import codex, hermes, mini_swe_agent, opencode, pi
from .codex import PrebuiltCodex
from .hermes import PrebuiltHermes
from .mini_swe_agent import PrebuiltMiniSweAgent
from .opencode import PrebuiltOpenCode
from .pi import PrebuiltPi
from .prebuilt import Prebuilt

PREBUILT: dict[str, Prebuilt] = {m.PREBUILT.name: m.PREBUILT for m in (mini_swe_agent, pi, opencode, codex, hermes)}

__all__ = [
    "PREBUILT",
    "Prebuilt",
    "PrebuiltCodex",
    "PrebuiltHermes",
    "PrebuiltMiniSweAgent",
    "PrebuiltOpenCode",
    "PrebuiltPi",
]
