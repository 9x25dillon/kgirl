"""Gated, prequentially scored session experts for kgirl.

The package is deliberately inert by default. Set KGIRL_GUILD=record or on, or
write $KGIRL_HOME/guild/mode, to opt into recording or resolution.
"""
from .mode import GuildMode, current_mode
from .identity import mint_session_id, validate_session_id
from .contracts import ExpertManifest
from .ledger import GuildLedger

__all__ = ["GuildMode", "current_mode", "mint_session_id", "validate_session_id",
           "ExpertManifest", "GuildLedger"]
