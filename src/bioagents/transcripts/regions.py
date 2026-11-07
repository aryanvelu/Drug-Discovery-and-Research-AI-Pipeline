"""A gene's transcripts and one transcript's 5' UTR / CDS / 3' UTR, with the translation guard (contract 15.3).

MANE status is read from the MANE v1.5 summary, never from Ensembl (its lookup carries no MANE flag), and
only when the Ensembl transcript version equals the one MANE names: a different version is a different
sequence, so it is reported in `checks` and not called MANE Select.

The translation guard is not negotiable: the CDS is translated here with the standard genetic code and must
equal Ensembl's protein, allowing only a terminal stop `*` that Ensembl leaves off and the two exceptions of
contract 15.9 (TGA where Ensembl's protein has U, read as selenocysteine; a near-cognate first codon where
Ensembl's protein starts with M). Anything else raises `TranslationMismatchError`, because a mismatch means
our region boundaries or the sequences disagree and every statistic built on them would be wrong.
"""
from __future__ import annotations

import logging
from typing import Any

from bioagents.genomics.cache import GenomicsHTTPClient
from bioagents.genomics.ids import GeneIdentity
from bioagents.transcripts.ensembl import (
    cds_length_from_record,
    ensembl_release,
    fetch_sequence,
    lookup_gene,
    lookup_transcript,
)
from bioagents.transcripts.mane import (
    MANE_SELECT,
    MANE_VERSION,
    ManeRecord,
    fetch_summary,
    fetch_versions,
    records_by_transcript,
)
from bioagents.transcripts.models import (
    Transcript,
    TranscriptError,
    TranscriptNotFoundError,
    TranscriptRegions,
    TranslationCheck,
    TranslationMismatchError,
    split_transcript_id,
)
from bioagents.transcripts.seqstats import STOP_CODONS, clean_sequence, codons, translate

logger = logging.getLogger(__name__)


def gene_model_version(http: GenomicsHTTPClient) -> str:
    """The gene models in use: the live Ensembl release and the MANE release (with the Ensembl release it used)."""
    release = ensembl_release(http)
    mane_ensembl = fetch_versions(http).get("Ensembl Release", "unknown")
    return f"Ensembl release {release}; MANE v{MANE_VERSION} (built on Ensembl release {mane_ensembl})"


def _int(value: Any, default: int = 0) -> int:
    """An integer JSON field, or `default` when missing or not an integer."""
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _protein_id(record: dict[str, Any]) -> str | None:
    """The versioned ENSP id of a transcript's translation, or None for a non-coding transcript."""
    translation = record.get("Translation")
    if not isinstance(translation, dict) or not isinstance(translation.get("id"), str):
        return None
    version = translation.get("version")
    return f"{translation['id']}.{version}" if isinstance(version, int) else translation["id"]


def _protein_length(record: dict[str, Any]) -> int | None:
    """Ensembl's translation length in amino acids (stop not counted), or None for a non-coding transcript."""
    translation = record.get("Translation")
    if not isinstance(translation, dict):
        return None
    length = translation.get("length")
    return length if isinstance(length, int) and not isinstance(length, bool) and length > 0 else None


def _mane_match(record: dict[str, Any], mane: dict[str, ManeRecord]) -> ManeRecord | None:
    """The MANE row naming exactly this transcript version, or None."""
    row = mane.get(str(record.get("id", "")))
    if row is None or row.transcript_version != _int(record.get("version"), -1):
        return None
    return row


def transcript_from_record(record: dict[str, Any], mane: dict[str, ManeRecord]) -> Transcript:
    """One Ensembl transcript record as a `Transcript`, with MANE status from the MANE summary."""
    row = _mane_match(record, mane)
    return Transcript(
        transcript_id=str(record.get("id", "")),
        version=_int(record.get("version")),
        biotype=str(record.get("biotype") or "unknown"),
        is_mane_select=row is not None and row.status == MANE_SELECT,
        is_canonical=_int(record.get("is_canonical")) == 1,
        refseq_match=row.refseq_nuc if row is not None else None,
        length_nt=_int(record.get("length")),
        cds_length_nt=cds_length_from_record(record),
        protein_id=_protein_id(record),
        protein_length_aa=_protein_length(record),
    )


def list_transcripts_with_gene(
    http: GenomicsHTTPClient, identity: GeneIdentity
) -> tuple[list[Transcript], dict[str, Any] | None]:
    """`list_transcripts` plus the raw Ensembl gene record it was built from (None when Ensembl does not list it).

    The record carries each transcript's exons, which contract 17.8 compares with GTEx's exon models.
    """
    if not identity.ensembl_id:
        raise TranscriptError(f"HGNC lists no Ensembl gene id for {identity.hgnc_id}; transcripts cannot be looked up")
    gene = lookup_gene(http, identity.ensembl_id)
    if gene is None:
        return [], None
    mane = records_by_transcript(fetch_summary(http))
    records = [t for t in gene.get("Transcript") or [] if isinstance(t, dict) and isinstance(t.get("id"), str)]
    transcripts = [transcript_from_record(record, mane) for record in records]
    transcripts.sort(key=lambda t: (not t.is_mane_select, not t.is_canonical, t.transcript_id))
    return transcripts, gene


def list_transcripts(http: GenomicsHTTPClient, identity: GeneIdentity) -> list[Transcript]:
    """Every Ensembl transcript of the gene, MANE Select first; [] means "not found in this source".

    Call `gene_model_version(http)` (or `ensembl_release`) first, so a release-keyed cache serves this release.
    """
    return list_transcripts_with_gene(http, identity)[0]


def _sequence(http: GenomicsHTTPClient, stable_id: str, seq_type: str, expected_version: int) -> dict[str, Any]:
    """One Ensembl sequence; raises when it is missing or belongs to another transcript version."""
    payload = fetch_sequence(http, stable_id, seq_type)  # type: ignore[arg-type]
    if payload is None:
        raise TranscriptError(f"Ensembl returned no {seq_type} sequence for {stable_id}")
    version = payload.get("version")
    if seq_type != "protein" and isinstance(version, int) and version != expected_version:
        raise TranscriptError(
            f"Ensembl's {seq_type} sequence is version {version} but the lookup reported {expected_version}"
        )
    return payload


def _split_regions(cdna: str, cds: str, transcript_id: str) -> tuple[str, str, str]:
    """5' UTR, CDS, 3' UTR by locating the CDS inside the cDNA; it must occur exactly once."""
    at = cdna.find(cds)
    if not cds or at < 0:
        raise TranscriptError(f"the CDS of {transcript_id} is not contained in its cDNA; regions are undefined")
    if cdna.find(cds, at + 1) >= 0:
        raise TranscriptError(f"the CDS of {transcript_id} occurs more than once in its cDNA; regions are ambiguous")
    return cdna[:at], cds, cdna[at + len(cds) :]


def is_near_cognate_start(codon: str) -> bool:
    """True for a codon one substitution away from ATG (CTG, GTG, TTG, ACG, ...), never ATG itself."""
    return len(codon) == 3 and codon != "ATG" and sum(a != b for a, b in zip(codon, "ATG")) == 1


def translation_check(cds: str, protein: str, transcript_id: str) -> TranslationCheck:
    """The translation guard with the two exceptions of contract 15.9; raises TranslationMismatchError otherwise.

    Accepted beyond the standard code, and only these: a TGA codon (translated `*`) where Ensembl's protein
    has `U` (selenocysteine), and a near-cognate first codon where Ensembl's protein starts with `M` (a non-AUG
    initiator, verified live for MYC CTG and EIF4G2 GTG on 2026-11-03). Every other difference is a mismatch.
    """
    ours = translate(cds)
    theirs = protein.strip().upper()
    if ours.endswith("*"):
        ours = ours[:-1]
    if theirs.endswith("*"):
        theirs = theirs[:-1]
    split = codons(clean_sequence(cds))
    if len(ours) != len(theirs):
        raise TranslationMismatchError(_mismatch_message(ours, theirs, split, transcript_id))
    sec: list[int] = []
    non_atg = False
    for index, (a, b) in enumerate(zip(ours, theirs)):
        if a == b:
            continue
        if not _accepted(index, a, b, split):
            raise TranslationMismatchError(_mismatch_message(ours, theirs, split, transcript_id))
        if index == 0 and b == "M":
            non_atg = True
        else:
            sec.append(index)
    return TranslationCheck(line=_check_line(len(theirs), sec, split[0] if non_atg else None), sec_codons=sec,
                            non_atg_start=non_atg)


def _check_line(length_aa: int, sec: list[int], start_codon: str | None) -> str:
    """The plain-language line of a passed translation check, naming any accepted exception."""
    line = f"translation check passed: our standard-code translation equals Ensembl's protein ({length_aa} aa)"
    extras: list[str] = []
    if sec:
        shown = ", ".join(str(i + 1) for i in sec[:10]) + (f" and {len(sec) - 10} more" if len(sec) > 10 else "")
        extras.append(f"{len(sec)} TGA codon(s) read as selenocysteine where Ensembl's protein has U (residue {shown})")
    if start_codon is not None:
        extras.append(f"near-cognate start codon {start_codon} accepted as the initiator (Ensembl's protein starts with M)")
    return line + ("; except " + "; ".join(extras) if extras else "")


def check_translation(cds: str, protein: str, transcript_id: str) -> str:
    """Translate the CDS and require it to equal Ensembl's protein (contract 15.3 and 15.9); returns a check line."""
    return translation_check(cds, protein, transcript_id).line


def _accepted(index: int, ours_aa: str, theirs_aa: str, split: list[str]) -> bool:
    """True for the two accepted differences: TGA read as Sec (U), or a near-cognate first codon read as M."""
    if ours_aa == "*" and theirs_aa == "U" and index < len(split) and split[index] == "TGA":
        return True
    return index == 0 and theirs_aa == "M" and bool(split) and is_near_cognate_start(split[0])


def _mismatch_message(ours: str, theirs: str, split: list[str], transcript_id: str) -> str:
    """Where and how our translation and Ensembl's protein differ (first unaccepted residue), in one sentence."""
    first = next(
        (i for i, (a, b) in enumerate(zip(ours, theirs)) if a != b and not _accepted(i, a, b, split)),
        min(len(ours), len(theirs)),
    )
    ours_at = ours[first] if first < len(ours) else "(end)"
    theirs_at = theirs[first] if first < len(theirs) else "(end)"
    return (
        f"translation mismatch for {transcript_id}: our standard-code translation ({len(ours)} aa) differs from "
        f"Ensembl's protein ({len(theirs)} aa) first at residue {first + 1} ({ours_at} vs {theirs_at}). "
        "Selenocysteine (TGA where Ensembl's protein has U) and a near-cognate start codon where Ensembl's protein "
        "starts with M are accepted; this difference is neither, so possible reasons include an incomplete start "
        "or a sequence update. Regions and statistics are refused for this transcript."
    )


def _cds_checks(cds: str) -> list[str]:
    """Plain-language notes on the CDS ends (informative, the translation check is the guard)."""
    notes: list[str] = []
    if not cds.startswith("ATG"):
        notes.append(f"CDS starts with {cds[:3] or '(nothing)'}, not ATG")
    if cds[-3:] not in STOP_CODONS:
        notes.append("CDS does not end in a stop codon (3' end incomplete in this annotation)")
    return notes


def transcript_regions(http: GenomicsHTTPClient, transcript_id: str) -> TranscriptRegions:
    """Fetch one transcript's cDNA, CDS and protein, split it into regions, and run the translation guard."""
    stable, requested_version = split_transcript_id(transcript_id)
    # Read the live release first: it points a release-keyed cache at that release, so the cached lookups
    # below and the reported gene_model_version always belong to the same Ensembl release.
    model_version = gene_model_version(http)
    record = lookup_transcript(http, stable)
    if record is None:
        raise TranscriptNotFoundError(f"Ensembl does not list {stable}.")
    version = _int(record.get("version"), -1)
    if requested_version is not None and requested_version != version:
        raise TranscriptError(
            f"{stable}.{requested_version} was requested but Ensembl now serves version {version}; "
            "the sequences differ between versions, so the request is refused"
        )
    if not isinstance(record.get("Translation"), dict):
        raise TranscriptError(
            f"{stable}.{version} has no annotated CDS (biotype {record.get('biotype')!r}); "
            "UTR and CDS regions are not defined for it"
        )
    cdna = clean_sequence(_sequence(http, stable, "cdna", version)["seq"])
    cds = clean_sequence(_sequence(http, stable, "cds", version)["seq"])
    protein = _sequence(http, stable, "protein", version)["seq"]
    utr5, cds, utr3 = _split_regions(cdna, cds, stable)
    checks = [f"CDS located once in the cDNA at nt {len(utr5) + 1}-{len(utr5) + len(cds)}"]
    length = _int(record.get("length"), -1)
    if length != len(cdna):
        raise TranscriptError(f"cDNA length {len(cdna)} differs from the {length} nt Ensembl's lookup reports")
    checks.append(f"cDNA length {len(cdna)} nt equals Ensembl's transcript length")
    expected_cds = cds_length_from_record(record)
    if expected_cds is not None and expected_cds != len(cds):
        raise TranscriptError(f"CDS length {len(cds)} differs from the {expected_cds} nt spanned by the translation")
    guard = translation_check(cds, protein, stable)
    checks.append(guard.line)
    checks.extend(_cds_checks(cds))
    return TranscriptRegions(
        transcript_id=f"{stable}.{version}",
        utr5=utr5,
        cds=cds,
        utr3=utr3,
        protein=protein,
        gene_model_version=model_version,
        checks=checks,
        selenoprotein=bool(guard.sec_codons),
        sec_codons=guard.sec_codons,
        non_atg_start=guard.non_atg_start,
    )
