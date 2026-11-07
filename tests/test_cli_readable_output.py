"""Tests for commit 4ceba7b: the CLI's default output is readable, not JSON (contract 19.16).

What is pinned here:
  * `_print_result` on a `PipelineResult`: a verified claim reads "statement [1][2]" with its internal ids
    hidden, a reference reads "[n] text" with its url on the next line, a dropped claim shows its statement
    and its reason, the dropped block comes after the references, and the nested answer does not repeat the
    question / run id when they equal the outer result's (and does when they differ);
  * control characters in model text are removed, newlines are kept;
  * generic records print as `key: value` lines, `False` and `0` included, `None` and empties left out;
  * `--json` is unchanged and still carries the ids the readable view hides;
  * `main`'s logging level per verbosity, and the one-line progress note on stderr;
  * `_llm` passes the CLI's own settings key to `AnthropicClient`, never the current directory's .env.

Every "is hidden / removed" assertion has an accepted twin beside it: the legitimate neighbour that must
survive (a `[` in a statement, the word "dropped", a url, a `0` or `False` field).

No real LLM, network or database: `_print_result` is fed hand-built models, `main` runs with every
subcommand's function replaced by a recorder, and `AnthropicClient` is replaced by a capturing fake.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from bioagents import cli
from bioagents.agents.claims import (
    Citation,
    CitedAnswer,
    Claim,
    DroppedClaim,
    Reference,
    VerifiedClaim,
)
from bioagents.agents.pipeline import PipelineResult
from bioagents.config import Settings

# Distinctive values, so "not printed" cannot pass by accident and "printed" cannot match something else.
CITATION_ID = 987654321
DOCUMENT_ID = 424242424
GENE_ID = "HGNC:61399"
REF_DOC_ID = 135791113
RUN_ID = "run-7f3c2a"
QUESTION = "Does APOE ε4 change β-amyloid clearance?"


def _answer(**overrides: Any) -> CitedAnswer:
    fields: dict[str, Any] = {
        "run_id": RUN_ID,
        "question": QUESTION,
        "status": "answered",
        "message": "",
        "claims": [
            VerifiedClaim(
                statement="APOE ε4 [allele] slows β-amyloid clearance",
                ref_numbers=[1, 2],
                citation_ids=[CITATION_ID],
                document_ids=[DOCUMENT_ID],
                gene_ids=[GENE_ID],
            )
        ],
        "dropped": [
            DroppedClaim(
                claim=Claim(
                    statement="The earlier dropped result was confirmed in mice",
                    citations=[Citation(kind="quote", chunk_id=55, quote="some quote")],
                ),
                reason="quote not verbatim in chunk 55",
            )
        ],
        "references": [
            Reference(
                number=1,
                document_id=REF_DOC_ID,
                text="Smith, J. et al. APOE and amyloid. Nat. Neurosci. 12, 1-9 (2021).",
                url="https://doi.org/10.1000/xyz123",
            ),
            Reference(number=2, document_id=REF_DOC_ID + 1, text="Doe, A. et al. Second paper. Cell (2022)."),
        ],
    }
    fields.update(overrides)
    return CitedAnswer(**fields)


def _result(answer: CitedAnswer | None = None, **overrides: Any) -> PipelineResult:
    fields: dict[str, Any] = {
        "run_id": RUN_ID,
        "question": QUESTION,
        "answer": answer if answer is not None else _answer(),
        "status": "ok",
    }
    fields.update(overrides)
    return PipelineResult(**fields)


def _readable(result: Any, capsys: pytest.CaptureFixture[str]) -> str:
    cli._print_result(result, as_json=False)
    return capsys.readouterr().out


def _lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines()]


# ------------------------------------------------------------------------------- claims and references


def test_verified_claim_prints_statement_then_ref_markers(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    # Accepted twin: the `[allele]` inside the statement itself is printed intact.
    assert "APOE ε4 [allele] slows β-amyloid clearance [1][2]" in out


def test_claim_internal_ids_are_not_printed(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    assert str(CITATION_ID) not in out
    assert str(DOCUMENT_ID) not in out
    assert GENE_ID not in out
    for key in ("citation_ids", "document_ids", "gene_ids", "ref_numbers"):
        assert key not in out
    # Twin: the claim itself and its markers are still there.
    assert "slows β-amyloid clearance [1][2]" in out


def test_claim_fields_other_than_internal_ids_are_printed(capsys: pytest.CaptureFixture[str]) -> None:
    # Only the four internal keys are hidden; any other field a claim-like record carries is shown.
    record = {"statement": "TREM2 R47H raises risk", "ref_numbers": [3], "citation_ids": [CITATION_ID],
              "evidence_tier": "literature", "count": 0}
    cli._print_result([record], as_json=False)
    out = capsys.readouterr().out
    assert "TREM2 R47H raises risk [3]" in out
    assert "evidence_tier: literature" in out
    assert "count: 0" in out
    assert str(CITATION_ID) not in out


def test_reference_prints_number_text_then_url_on_next_line(capsys: pytest.CaptureFixture[str]) -> None:
    lines = _lines(_readable(_result(), capsys))
    first = [i for i, line in enumerate(lines)
             if line.endswith("[1] Smith, J. et al. APOE and amyloid. Nat. Neurosci. 12, 1-9 (2021).")]
    assert len(first) == 1
    assert lines[first[0] + 1] == "https://doi.org/10.1000/xyz123"
    # A reference with no url: its own line, followed by nothing url-like.
    second = [i for i, line in enumerate(lines) if line.endswith("[2] Doe, A. et al. Second paper. Cell (2022).")]
    assert len(second) == 1
    following = lines[second[0] + 1:second[0] + 2]
    assert not any(line.startswith("http") for line in following)


def test_reference_document_id_is_not_printed(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    assert str(REF_DOC_ID) not in out
    assert "https://doi.org/10.1000/xyz123" in out  # twin: the url is printed


def test_dropped_claim_prints_statement_and_reason(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    # Twin: a statement containing the word "dropped" is printed whole, not mistaken for a label.
    assert "The earlier dropped result was confirmed in mice" in out
    assert "dropped: quote not verbatim in chunk 55" in out
    lines = _lines(out)
    stmt = next(i for i, line in enumerate(lines) if "The earlier dropped result was confirmed in mice" in line)
    assert lines[stmt + 1] == "dropped: quote not verbatim in chunk 55"


def test_dropped_block_comes_after_references(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    claims_at = out.index("claims (1):")
    refs_at = out.index("references (2):")
    dropped_at = out.index("dropped (1):")
    assert claims_at < refs_at < dropped_at
    assert out.index("quote not verbatim") > out.index("https://doi.org/10.1000/xyz123")


def test_dropped_is_last_although_the_model_declares_it_earlier(capsys: pytest.CaptureFixture[str]) -> None:
    # CitedAnswer declares `dropped` before `references`; the printer must still put it last.
    fields = list(CitedAnswer.model_fields)
    assert fields.index("dropped") < fields.index("references")
    out = _readable(_answer(), capsys)
    assert out.index("references (2):") < out.index("dropped (1):")


# ------------------------------------------------------------------- the nested answer's repeated fields


def test_nested_answer_does_not_repeat_equal_question_and_run_id(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    assert out.count(QUESTION) == 1
    assert out.count(RUN_ID) == 1
    assert out.count("question:") == 1
    assert out.count("run_id:") == 1
    # Twin: the answer's own status (a head field) is still printed inside the answer block.
    assert "status: answered" in out
    assert "status: ok" in out


def test_nested_answer_prints_question_and_run_id_when_they_differ(capsys: pytest.CaptureFixture[str]) -> None:
    other_q = "What does TREM2 do in microglia?"
    other_run = "run-different-99"
    out = _readable(_result(_answer(question=other_q, run_id=other_run)), capsys)
    assert QUESTION in out and other_q in out
    assert RUN_ID in out and other_run in out
    assert out.count("question:") == 2
    assert out.count("run_id:") == 2


def test_nested_answer_differs_in_one_field_only(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(_answer(run_id="run-other")), capsys)
    assert out.count("run_id:") == 2
    assert out.count("question:") == 1


# ------------------------------------------------------------------------------- no JSON, non-ASCII


def test_readable_output_is_not_json(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable(_result(), capsys)
    assert '{"' not in out
    assert "\\u" not in out
    assert "ε" in out and "β" in out


def test_generic_record_output_is_not_json(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_result({"gene": "SNCA", "note": "α-synuclein", "rows": [{"k": "v"}]}, as_json=False)
    out = capsys.readouterr().out
    assert '{"' not in out
    assert "\\u" not in out
    assert "note: α-synuclein" in out


# ------------------------------------------------------------------------------- control characters


def test_escape_sequences_in_statement_and_reason_are_removed(capsys: pytest.CaptureFixture[str]) -> None:
    answer = _answer(
        claims=[VerifiedClaim(statement="Red \x1b[31malert\x1b[0m here\x07", ref_numbers=[1],
                              citation_ids=[CITATION_ID])],
        dropped=[DroppedClaim(
            claim=Claim(statement="Bad \x1b]0;title\x07 claim",
                        citations=[Citation(kind="quote", chunk_id=1, quote="q")]),
            reason="reason \x1b[2J with clear\r screen",
        )],
    )
    out = _readable(_result(answer), capsys)
    assert "\x1b" not in out
    assert "\x07" not in out
    assert "\r" not in out
    # Twins: the printable text around the removed bytes survives, as do the ref markers.
    assert "Red [31malert[0m here [1]" in out
    assert "Bad ]0;title claim" in out
    assert "dropped: reason [2J with clear screen" in out


def test_escape_sequences_in_message_and_reference_are_removed(capsys: pytest.CaptureFixture[str]) -> None:
    answer = _answer(
        message="note \x1b[1mbold\x1b[0m",
        references=[Reference(number=1, document_id=1, text="Ref \x1b[4mtext\x1b[0m",
                              url="https://doi.org/10.1/a\x1b[0m")],
    )
    out = _readable(_result(answer), capsys)
    assert "\x1b" not in out
    assert "note [1mbold[0m" in out
    assert "[1] Ref [4mtext[0m" in out
    assert "https://doi.org/10.1/a[0m" in out


def test_escape_sequences_in_generic_records_are_removed(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_result({"ke\x1by": "val\x1b[31mue", "rows": [{"a": "\x1bb"}], "tags": ["x\x1by"]}, as_json=False)
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "key: val[31mue" in out
    assert "a: b" in out
    assert "tags: xy" in out


def test_newlines_in_a_multiline_message_survive(capsys: pytest.CaptureFixture[str]) -> None:
    answer = _answer(message="first line of the note\nsecond line of the note")
    lines = _lines(_readable(_result(answer), capsys))
    assert "first line of the note" in lines
    assert "second line of the note" in lines


def test_tab_is_kept(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_result({"cell": "a\tb"}, as_json=False)
    assert "cell: a\tb" in capsys.readouterr().out


# ------------------------------------------------------------------------------- generic records


def test_dict_prints_as_key_value_lines_with_false_and_zero(capsys: pytest.CaptureFixture[str]) -> None:
    record = {
        "gene": "APOE",
        "commercial_use_ok": False,
        "datasets_analysed": 0,
        "score": 0.0,
        "missing": None,
        "blank": "   ",
        "empty_list": [],
        "empty_dict": {},
    }
    lines = _lines(_readable(record, capsys))
    assert "gene: APOE" in lines
    assert "commercial_use_ok: False" in lines
    assert "datasets_analysed: 0" in lines
    assert "score: 0.0" in lines
    joined = "\n".join(lines)
    for key in ("missing", "blank", "empty_list", "empty_dict"):
        assert key not in joined


def test_nested_dict_is_indented_under_its_key(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable({"source": {"name": "GTEx", "version": 8, "public": True, "skip": None}}, capsys)
    lines = out.splitlines()
    head = next(i for i, line in enumerate(lines) if line.strip() == "source:")
    indent = len(lines[head]) - len(lines[head].lstrip())
    children = lines[head + 1: head + 4]
    assert [c.strip() for c in children] == ["name: GTEx", "version: 8", "public: True"]
    for child in children:
        assert len(child) - len(child.lstrip()) > indent
    assert "skip" not in out


def test_list_of_dicts_prints_as_bulleted_records(capsys: pytest.CaptureFixture[str]) -> None:
    out = _readable({"rows": [{"tissue": "brain", "tpm": 0}, {"tissue": "liver", "flag": False}]}, capsys)
    lines = _lines(out)
    assert "rows:" in lines
    assert "- tissue: brain" in lines
    assert "tpm: 0" in lines
    assert "- tissue: liver" in lines
    assert "flag: False" in lines


def test_top_level_list_of_dicts(capsys: pytest.CaptureFixture[str]) -> None:
    lines = _lines(_readable([{"a": 1}, {"b": False}, {"c": None, "d": 0}], capsys))
    assert "- a: 1" in lines
    assert "- b: False" in lines
    assert "- d: 0" in lines
    assert not any(line.startswith("c:") or "c: None" in line for line in lines)


def test_list_of_scalars_is_comma_joined(capsys: pytest.CaptureFixture[str]) -> None:
    lines = _lines(_readable({"genes": ["APOE", "TREM2"], "flags": [False, 0]}, capsys))
    assert "genes: APOE, TREM2" in lines
    assert "flags: False, 0" in lines


def test_model_field_with_false_and_zero_is_printed(capsys: pytest.CaptureFixture[str]) -> None:
    # A model held in a list is turned into its readable form, and its 0 number is kept.
    out = _readable({"refs": [Reference(number=0, document_id=1, text="zero ref")]}, capsys)
    assert "[0] zero ref" in out


def test_large_list_is_capped_with_a_pointer_to_json(capsys: pytest.CaptureFixture[str]) -> None:
    claims = [VerifiedClaim(statement=f"claim number {i}", ref_numbers=[1], citation_ids=[i]) for i in range(25)]
    out = _readable(_result(_answer(claims=claims)), capsys)
    assert "claims (25):" in out
    assert "claim number 9 [1]" in out
    assert "claim number 10 [1]" not in out
    assert "15 more item(s); --json prints all" in out


def test_empty_answer_prints_without_error(capsys: pytest.CaptureFixture[str]) -> None:
    answer = CitedAnswer(run_id=RUN_ID, question=QUESTION, status="not_found",
                         message="Nothing relevant was retrieved.")
    out = _readable(_result(answer, status="not_found"), capsys)
    assert "status: not_found" in out
    assert "Nothing relevant was retrieved." in out
    assert "claims (" not in out and "dropped (" not in out


# ------------------------------------------------------------------------------- --json is complete


def test_json_output_is_unchanged_and_carries_hidden_ids(capsys: pytest.CaptureFixture[str]) -> None:
    result = _result()
    cli._print_result(result, as_json=True)
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert parsed == result.model_dump(mode="json")
    claim = parsed["answer"]["claims"][0]
    assert claim["citation_ids"] == [CITATION_ID]
    assert claim["document_ids"] == [DOCUMENT_ID]
    assert claim["gene_ids"] == [GENE_ID]
    assert parsed["answer"]["references"][0]["document_id"] == REF_DOC_ID


def test_json_output_keeps_control_characters_escaped_not_stripped(capsys: pytest.CaptureFixture[str]) -> None:
    # --json is the exact output: the value round-trips, and the raw byte is escaped, never emitted.
    answer = _answer(message="a\x1b[31mb")
    cli._print_result(_result(answer), as_json=True)
    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert json.loads(out)["answer"]["message"] == "a\x1b[31mb"


# ------------------------------------------------------------------------------- main: logging, progress

_QUIET_ENV = ("TQDM_DISABLE", "HF_HUB_DISABLE_PROGRESS_BARS", "TRANSFORMERS_VERBOSITY", "TORCH_CPP_LOG_LEVEL")
_TORCH_LOGGER = "torch.distributed.elastic.multiprocessing.redirects"


def _subparsers() -> dict[str, Any]:
    parser = cli.build_parser()
    for action in parser._actions:  # noqa: SLF001 - argparse has no public list of subcommands
        choices = getattr(action, "choices", None)
        if isinstance(choices, dict) and choices:
            return dict(choices)
    raise AssertionError("no subcommands")


SUBCOMMANDS = _subparsers()


@pytest.fixture
def run_main(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Call `cli.main` with every subcommand stubbed, logging config captured, env and logger restored."""
    for name in _QUIET_ENV:
        # setenv first so monkeypatch records the original state (absent or set) and restores it afterwards.
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)
    torch_logger = logging.getLogger(_TORCH_LOGGER)
    old_level = torch_logger.level

    levels: list[Any] = []
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: levels.append(kw.get("level")))

    calls: list[str] = []
    for sub_name, sub in SUBCOMMANDS.items():
        func = sub.get_default("func")
        assert getattr(cli, func.__name__) is func, f"{sub_name}: {func.__name__} is not a cli attribute"

        def fake(args: Any, deps: Any, _name: str = sub_name) -> int:
            calls.append(_name)
            return 0

        monkeypatch.setattr(cli, func.__name__, fake)

    env_file = tmp_path / "test.env"
    env_file.write_text("")  # an existing, empty file: no real .env is read, no "no .env" note

    def go(*argv: str) -> dict[str, Any]:
        command = next(a for a in argv if a in SUBCOMMANDS)
        positionals = [a for a in SUBCOMMANDS[command]._actions  # noqa: SLF001
                       if not a.option_strings and a.dest != "help"]
        full = ["--env-file", str(env_file), "--cache-dir", str(tmp_path / "cache"),
                "--work-dir", str(tmp_path / "work"), *argv, *(["X"] * len(positionals))]
        code = cli.main(full)
        return {"code": code, "levels": list(levels), "calls": list(calls)}

    yield go
    torch_logger.setLevel(old_level)


@pytest.mark.parametrize(("flags", "level"), [
    ((), logging.WARNING),
    (("-v",), logging.INFO),
    (("-vv",), logging.DEBUG),
    (("-v", "-v"), logging.DEBUG),
    (("-vvv",), logging.DEBUG),
    (("--verbose",), logging.INFO),
])
def test_logging_level_follows_verbosity(run_main, flags: tuple[str, ...], level: int,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    got = run_main(*flags, "ask")
    assert got["code"] == 0
    assert got["calls"] == ["ask"]  # the stub ran, not the real agent
    assert got["levels"] == [level]


def test_quiet_keeps_warning_level(run_main) -> None:
    assert run_main("--quiet", "ask")["levels"] == [logging.WARNING]


def test_default_prints_one_progress_line_to_stderr(run_main, capsys: pytest.CaptureFixture[str]) -> None:
    run_main("ask")
    captured = capsys.readouterr()
    progress = [line for line in captured.err.splitlines() if line.startswith("running ")]
    assert len(progress) == 1
    assert progress[0].startswith("running ask ...")
    assert "running" not in captured.out


@pytest.mark.parametrize("command", sorted(set(SUBCOMMANDS) - cli._NO_PROGRESS_NOTE))
def test_every_agent_command_gets_a_progress_line(run_main, command: str,
                                                  capsys: pytest.CaptureFixture[str]) -> None:
    got = run_main(command)
    assert got["calls"] == [command]
    progress = [line for line in capsys.readouterr().err.splitlines() if line.startswith("running ")]
    assert progress == [line for line in progress if line.startswith(f"running {command} ...")]
    assert len(progress) == 1


@pytest.mark.parametrize("command", ["doctor", "tools"])
def test_no_progress_line_for_doctor_and_tools(run_main, command: str,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    got = run_main(command)
    assert got["calls"] == [command]
    assert "running" not in capsys.readouterr().err


def test_no_progress_note_set_matches_the_spec() -> None:
    assert cli._NO_PROGRESS_NOTE == {"doctor", "tools"}


@pytest.mark.parametrize("flags", [("--quiet",), ("-v",), ("-vv",)])
def test_no_progress_line_with_quiet_or_verbose(run_main, flags: tuple[str, ...],
                                                capsys: pytest.CaptureFixture[str]) -> None:
    run_main(*flags, "ask")
    assert "running ask" not in capsys.readouterr().err


def test_default_verbosity_silences_progress_bars_and_torch(run_main) -> None:
    import os

    run_main("ask")
    assert os.environ.get("TQDM_DISABLE") == "1"
    assert os.environ.get("HF_HUB_DISABLE_PROGRESS_BARS") == "1"
    assert os.environ.get("TRANSFORMERS_VERBOSITY") == "error"
    assert os.environ.get("TORCH_CPP_LOG_LEVEL") == "ERROR"
    assert logging.getLogger(_TORCH_LOGGER).level == logging.ERROR


def test_verbose_leaves_progress_bar_env_alone(run_main) -> None:
    import os

    run_main("-v", "ask")
    for name in _QUIET_ENV:
        assert name not in os.environ


def test_user_env_setting_is_not_overridden(run_main, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    monkeypatch.setenv("TQDM_DISABLE", "0")
    run_main("ask")
    assert os.environ["TQDM_DISABLE"] == "0"


# ------------------------------------------------------------------------------- _llm uses the settings key


class _FakeAnthropic:
    instances: list[_FakeAnthropic] = []

    def __init__(self, api_key: str | None = None, **kwargs: Any) -> None:
        self.api_key = api_key
        self.kwargs = kwargs
        _FakeAnthropic.instances.append(self)


@pytest.fixture
def fake_anthropic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    import bioagents.llm.anthropic_client as anthropic_client

    _FakeAnthropic.instances = []
    monkeypatch.setattr(anthropic_client, "AnthropicClient", _FakeAnthropic)
    # A different key in the current directory's .env, which `_llm` must NOT use.
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=cwd-dotenv-placeholder\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return _FakeAnthropic


def test_llm_passes_the_settings_key(fake_anthropic) -> None:
    settings = Settings(anthropic_api_key=SecretStr("settings-key-placeholder"))
    client = cli._llm(settings)
    assert len(fake_anthropic.instances) == 1
    passed = fake_anthropic.instances[0].api_key
    # Compare without echoing values into the failure message.
    assert passed == settings.anthropic_api_key.get_secret_value(), "api_key is not the settings' key"
    assert passed != "cwd-dotenv-placeholder", "api_key came from the current directory's .env"
    assert client._inner is fake_anthropic.instances[0]  # wrapped in the retry policy


def test_llm_passes_none_when_the_setting_is_absent(fake_anthropic) -> None:
    cli._llm(Settings(anthropic_api_key=None))
    assert len(fake_anthropic.instances) == 1
    assert fake_anthropic.instances[0].api_key is None, "api_key should be None when the setting is absent"


# ------------------------------------------------- a record held directly under a dict key (fixed after review)


def test_a_reference_or_claim_under_a_dict_key_gets_its_readable_form(capsys: pytest.CaptureFixture[str]) -> None:
    """Found by the test-writer: `_key_values` printed a dict value as raw `key: value` lines, so a single
    Reference or VerifiedClaim held under a key leaked `document_id` / `citation_ids`. Twin: the text survives."""
    ref = Reference(number=0, document_id=9876, text="zero ref", url="https://doi.org/10.1/zero")
    claim = VerifiedClaim(statement="Nested claim text", ref_numbers=[3], citation_ids=[5551],
                          gene_ids=["HGNC:613"], document_ids=[5552])
    cli._print_result({"ref": ref, "claim": claim}, as_json=False)
    out = capsys.readouterr().out
    assert "[0] zero ref" in out and "https://doi.org/10.1/zero" in out
    assert "Nested claim text [3]" in out
    for hidden in ("9876", "5551", "5552", "HGNC:613", "document_id", "citation_ids"):
        assert hidden not in out, out


# ------------------------------------------------- code-review fixes (findings 2, 3, 8, 9)


def test_a_record_with_a_statement_but_no_ref_numbers_keeps_its_ids(capsys: pytest.CaptureFixture[str]) -> None:
    """Only a verified claim (it has `ref_numbers`) hides its citation-guard ids. A finding or a rejection
    with a statement prints every field. Twin: a verified claim still hides them."""
    cli._print_result({"findings": [{"statement": "A finding", "citation_ids": [7771], "kind": "expression"}]},
                      as_json=False)
    out = capsys.readouterr().out
    assert "A finding" in out and "citation_ids: 7771" in out and "kind: expression" in out
    cli._print_result({"claims": [{"statement": "A claim", "ref_numbers": [1], "citation_ids": [7772]}]},
                      as_json=False)
    out = capsys.readouterr().out
    assert "A claim [1]" in out and "7772" not in out


def test_a_dropped_claim_shows_the_quote_its_reason_is_about(capsys: pytest.CaptureFixture[str]) -> None:
    dropped = {"claim": {"statement": "Said too much", "citations": [{"kind": "quote", "chunk_id": 440,
                                                                     "quote": "the exact source words"}]},
               "reason": "quote does not support the statement"}
    cli._print_result({"dropped": [dropped]}, as_json=False)
    out = capsys.readouterr().out
    assert "Said too much" in out and "dropped: quote does not support the statement" in out
    assert "the exact source words" in out and "chunk_id: 440" in out


def test_a_reference_like_record_shows_keys_beyond_number_text_url(capsys: pytest.CaptureFixture[str]) -> None:
    cli._print_result({"refs": [{"number": 1, "text": "Ref text", "url": "https://x.org/1", "document_id": 5,
                                 "licence": "CC-BY"}]}, as_json=False)
    out = capsys.readouterr().out
    assert "[1] Ref text" in out and "https://x.org/1" in out and "licence: CC-BY" in out
    assert "document_id" not in out


def test_a_multiline_value_cannot_fake_a_top_level_line(capsys: pytest.CaptureFixture[str]) -> None:
    """Model text with a newline keeps its indentation under its key. Twin: both lines are still printed."""
    cli._print_result({"outer": {"note": "first line\nstatus: forged"}}, as_json=False)
    lines = capsys.readouterr().out.splitlines()
    forged = [line for line in lines if "status: forged" in line]
    assert forged and all(line.startswith("    ") for line in forged), lines
    assert any("note: first line" in line for line in lines)


def test_curation_rejections_and_review_items_have_control_characters_removed(
        capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    finding = SimpleNamespace(kind="expr\x1b[2J", hgnc_id="HGNC:613", statement="Statement\x1b]0;x\x07 text")
    cli.print_curation(SimpleNamespace(accepted=[], rejected=[(finding, "reason\x1b[31m here")]))
    item = {"severity": "major", "check": "wording", "statement_index": 1,
            "finding": "Finding\x1b[2J text", "required_fix": "Fix\x1b[0m it"}
    cli._print_review_items("items", [item])
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\x07" not in out
    for kept in ("Statement", "text", "reason", "here", "Finding", "Fix", "it", "HGNC:613"):
        assert kept in out, out


def test_a_nested_field_that_cannot_be_compared_does_not_crash_printing() -> None:
    class Weird:
        def __eq__(self, other: object) -> bool:
            raise ValueError("the truth value of an array is ambiguous")

    assert cli._same(Weird(), Weird()) is False
    assert cli._same("q", "q") is True
