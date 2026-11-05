"""Agent 13: pathway and network context for a gene (contract 18.0, 18.1-18.5).

Two rules hold this package together and both are enforced in code, not in prose:

1. **A pathway membership is not a mechanism.** "Reactome v98 lists APP in R-HSA-114608" is allowed;
   "APP drives platelet degranulation" is not. Membership is tier `database`, enrichment is
   `computational_prediction`.
2. **A STRING combined score never travels without its channel scores.** An edge carried mainly by text
   mining says so, because text mining measures co-mention in papers, not biology.

Submodules are imported directly (`from bioagents.pathways.string_db import network`); this file stays an
empty package marker so the pieces of wave 7 can land independently.
"""
from __future__ import annotations
