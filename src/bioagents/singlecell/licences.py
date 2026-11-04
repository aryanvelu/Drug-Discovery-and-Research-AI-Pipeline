"""Licence gate for single-cell collections (contract 15.5).

CELLxGENE dataset and collection records carry no licence field (checked live 2026-11-03 on
`/curation/v1/collections/{id}` and `/curation/v1/datasets`). So the licence is not read from the API: it
comes from this owner-approved allow-list keyed by `collection_id`. A collection that is not listed has
licence "unknown", and every load or download path refuses it until the owner adds it here.

Owner's decision 2026-11-03: research-only use for now, so non-commercial terms are allowed, but every result
carries `licence` and `commercial_use_ok` so commercial use can be switched off in one place.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

UNKNOWN_LICENCE = "unknown"

SEA_AD_COLLECTION_ID = "1ca90a2d-2943-483d-b678-b809bf464c30"


class LicenceEntry(BaseModel):
    """One owner-approved collection: its licence text and whether commercial use is allowed."""

    model_config = ConfigDict(frozen=True)

    collection_id: str
    name: str
    licence: str
    commercial_use_ok: bool
    terms_url: str
    approved_on: str
    note: str = ""


APPROVED_COLLECTIONS: dict[str, LicenceEntry] = {
    SEA_AD_COLLECTION_ID: LicenceEntry(
        collection_id=SEA_AD_COLLECTION_ID,
        name="SEA-AD: Seattle Alzheimer's Disease Brain Cell Atlas",
        licence="Allen Institute terms, noncommercial",
        commercial_use_ok=False,
        terms_url="https://alleninstitute.org/legal/terms-use/",
        approved_on="2026-11-03",
        note="Allowed under the owner's research-only decision; use must be noncommercial.",
    ),
}


class LicenceRefused(PermissionError):
    """A collection's licence has not been approved by the owner, so its data may not be downloaded or loaded."""


def licence_for(collection_id: str) -> tuple[str, bool]:
    """(licence text, commercial_use_ok) for a collection; ("unknown", False) when it is not on the allow-list."""
    entry = APPROVED_COLLECTIONS.get(collection_id or "")
    if entry is None:
        return UNKNOWN_LICENCE, False
    return entry.licence, entry.commercial_use_ok


def is_approved(collection_id: str) -> bool:
    """True only for a collection the owner has put on the allow-list."""
    return (collection_id or "") in APPROVED_COLLECTIONS


def refusal_message(collection_id: str) -> str:
    """The text every refusal uses, telling the owner what to do."""
    return (
        f"Refused: collection {collection_id or '(none)'} has licence '{UNKNOWN_LICENCE}'. CELLxGENE does not "
        "publish a licence field, so a collection can only be used after the owner checks its terms and adds it "
        "to the allow-list in bioagents/singlecell/licences.py. Ask the owner to approve it."
    )


def require_approved(collection_id: str) -> LicenceEntry:
    """The allow-list entry for a collection; raises LicenceRefused when it is not listed."""
    entry = APPROVED_COLLECTIONS.get(collection_id or "")
    if entry is None:
        raise LicenceRefused(refusal_message(collection_id))
    return entry
