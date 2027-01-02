"""kgirl.camp — enhancement camp: drills for a loop that compresses, expresses and learns from its miss.

    loop      the compression loop (batched, optionally stacked, optionally self-modelling) and its worlds
    renewal   the renewal law, its hyperbolic rival, and the exact link to the Life Equation's organization term
    drills    seven drills, each with a gate fixed in code; a failed gate is reported as FAIL

Run `python -m kgirl.camp`. Findings, limits and evidence levels: docs/camp/README.md. Needs numpy.
"""

from .drills import DRILLS, Result, run_camp
from .flash_world import (
    ArtifactProvenance,
    MFlashConfig,
    ObliterationOverlay,
    RatePerturbationSignature,
    extract_m_flash,
    integrate_flash1214_as_camp_world,
    load_obliteration_delta,
    measure_obliteration_perturbation,
    seal_obliteration_block,
    stage_flash_vessel_candidate,
)
from .loop import CampParams, Trace, run
from .renewal import fit, life_rates, renew

__all__ = [
    "ArtifactProvenance",
    "MFlashConfig",
    "ObliterationOverlay",
    "RatePerturbationSignature",
    "CampParams",
    "DRILLS",
    "Result",
    "Trace",
    "extract_m_flash",
    "fit",
    "integrate_flash1214_as_camp_world",
    "life_rates",
    "load_obliteration_delta",
    "measure_obliteration_perturbation",
    "renew",
    "seal_obliteration_block",
    "run",
    "run_camp",
    "stage_flash_vessel_candidate",
]
