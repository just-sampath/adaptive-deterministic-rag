from __future__ import annotations

import pytest

from models.domain import MAX_CITATION_OCCURRENCES, Chunk, Citation
from services.citations import (
    CitationRenderer,
    citation_occurrences,
    has_material_text,
    sources_from_chunks,
)
from tests.fakes import make_chunk


def _chunk(
    chunk_id: str,
    *,
    document_id: str = "doc-a",
    title: str = "Guide",
    heading: tuple[str, ...] = ("Test",),
    version: int = 1,
) -> Chunk:
    return make_chunk(chunk_id, document_id=document_id).model_copy(
        update={
            "document_title": title,
            "heading_path": heading,
            "document_version": version,
        }
    )


def test_citations_are_numbered_by_first_appearance_and_sorted_within_a_marker() -> None:
    evidence = {"E1": _chunk("chunk-1"), "E2": _chunk("chunk-2", title="Manual")}

    rendered = CitationRenderer(inline=True).render(
        "Second fact [E2]. First fact [E1, E2].",
        evidence=evidence,
        verified_chunk_ids={"chunk-1", "chunk-2"},
    )

    assert rendered.text == "Second fact [1]. First fact [1, 2]."
    assert rendered.citations == (
        Citation(number=1, document_id="doc-a", title="Manual", section="Test", version=1),
        Citation(number=2, document_id="doc-a", title="Guide", section="Test", version=1),
    )


def test_unknown_unverified_and_disallowed_labels_are_removed_with_their_leading_space() -> None:
    evidence = {
        "E1": _chunk("chunk-1"),
        "E2": _chunk("chunk-2"),
        # E3 was verified earlier but is absent from the authorized chunk mapping.
    }

    rendered = CitationRenderer(inline=True).render(
        "Kept [E1]. Unknown [E9] here. Unverified [E2]. Blocked [E3] .",
        evidence=evidence,
        verified_chunk_ids={"chunk-1", "chunk-3"},
    )

    assert rendered.text == "Kept [1]. Unknown here. Unverified. Blocked."
    assert [item.document_id for item in rendered.citations] == ["doc-a"]


def test_mixed_marker_keeps_only_its_usable_labels() -> None:
    evidence = {"E1": _chunk("chunk-1")}

    rendered = CitationRenderer(inline=True).render(
        "Fact [E1, E9].",
        evidence=evidence,
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == "Fact [1]."


def test_removed_marker_leaves_no_space_before_following_punctuation_or_double_gap() -> None:
    rendered = CitationRenderer(inline=True).render(
        "Fact [E9] . Next [E9], then  kept spacing  here. Gap [E9]  here.",
        evidence={},
        verified_chunk_ids=set(),
    )

    assert rendered.text == "Fact. Next, then  kept spacing  here. Gap here."
    assert rendered.citations == ()


def test_removed_marker_at_the_start_leaves_no_leading_space() -> None:
    rendered = CitationRenderer(inline=True).render(
        "[E9] Yes, it is. [E1] Next.",
        evidence={"E1": _chunk("chunk-1")},
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == "Yes, it is. [1] Next."


def test_inline_disabled_removes_every_marker_and_returns_no_citations() -> None:
    evidence = {"E1": _chunk("chunk-1")}

    rendered = CitationRenderer(inline=False).render(
        "Fact [E1] here [E9].",
        evidence=evidence,
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == "Fact here."
    assert rendered.citations == ()


def test_citation_section_joins_heading_path_and_is_none_without_headings() -> None:
    evidence = {
        "E1": _chunk("chunk-1", heading=("Limits", "Quotas"), version=3, title="Policy"),
        "E2": _chunk("chunk-2", heading=()),
    }

    rendered = CitationRenderer(inline=True).render(
        "Quota [E1] and other [E2].",
        evidence=evidence,
        verified_chunk_ids={"chunk-1", "chunk-2"},
    )

    assert rendered.citations == (
        Citation(
            number=1, document_id="doc-a", title="Policy", section="Limits > Quotas", version=3
        ),
        Citation(number=2, document_id="doc-a", title="Guide", section=None, version=1),
    )
    assert rendered.text == "Quota [1] and other [2]."


def test_text_outside_markers_is_left_unchanged() -> None:
    evidence = {"E1": _chunk("chunk-1")}

    rendered = CitationRenderer(inline=True).render(
        "Indented  text [E1]\n    code ,  kept",
        evidence=evidence,
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == "Indented  text [1]\n    code ,  kept"


def test_adjacent_removed_markers_leave_one_separator_before_punctuation() -> None:
    rendered = CitationRenderer(inline=True).render(
        "The limit is 5 [E9] [E8]. Fact [E9] [E8], next. A [E9] [E8] b.",
        evidence={},
        verified_chunk_ids=set(),
    )

    assert rendered.text == "The limit is 5. Fact, next. A b."


def test_valid_marker_followed_by_removed_marker_keeps_one_space() -> None:
    rendered = CitationRenderer(inline=True).render(
        "Kept [E1] [E9] more.",
        evidence={"E1": _chunk("chunk-1")},
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == "Kept [1] more."


def test_removed_markers_are_settled_when_inline_citations_are_disabled() -> None:
    rendered = CitationRenderer(inline=False).render(
        "Fact [E1] [E2]. Next [E1], then.",
        evidence={"E1": _chunk("chunk-1"), "E2": _chunk("chunk-2")},
        verified_chunk_ids={"chunk-1", "chunk-2"},
    )

    assert rendered.text == "Fact. Next, then."
    assert rendered.citations == ()


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Revenue [E9]'s growth", "Revenue's growth"),
        ("**Revenue [E9]** rose", "**Revenue** rose"),
        ("Kept [E9][E1].", "Kept [1]."),
        ("Unknown [E9] here", "Unknown here"),
        ("[E9] Yes, it is.", "Yes, it is."),
        ("  [E9] indented", "  indented"),
        ("Fact.[E9] Next", "Fact. Next"),
    ],
)
def test_removed_marker_spacing_follows_the_text_around_it(answer: str, expected: str) -> None:
    rendered = CitationRenderer(inline=True).render(
        answer,
        evidence={"E1": _chunk("chunk-1")},
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == expected


def test_bracketed_numbers_and_code_indexing_are_text_and_never_cited() -> None:
    rendered = CitationRenderer(inline=True).render(
        "Use items[0] and arr[1] here [E1].",
        evidence={"E1": _chunk("chunk-1")},
        verified_chunk_ids={"chunk-1"},
    )

    assert rendered.text == "Use items[0] and arr[1] here [1]."
    assert rendered.citations == (
        Citation(number=1, document_id="doc-a", title="Guide", section="Test", version=1),
    )


def test_without_markers_removes_every_marker_for_conversation_history() -> None:
    stripped = CitationRenderer(inline=True).without_markers(
        "Limitations are cost [E2] and latency [E1]. Plain [E3, E4] text. Code arr[1]."
    )

    assert stripped == "Limitations are cost and latency. Plain text. Code arr[1]."


def test_sources_group_verified_sections_in_first_seen_order() -> None:
    beta = _chunk("b", document_id="second", heading=("Start",))
    alpha = _chunk("a", document_id="first", heading=())
    detail = _chunk("c", document_id="second", heading=("Start", "Detail"))
    sources = sources_from_chunks([beta, alpha, detail, beta])
    assert [(s.document_id, s.sections) for s in sources] == [
        ("second", ("Start", "Start > Detail")),
        ("first", ()),
    ]


def test_occurrences_use_the_rendering_grammar_in_reading_order() -> None:
    answer = "Use `items[0]` and [42]. Tea [E1]. Both [E1, E2]; see `[E3]`."

    rows = citation_occurrences(answer)

    assert rows is not None
    assert [
        (row.occurrence_id, answer[row.start : row.end], row.claimed_labels) for row in rows
    ] == [
        (1, "[E1]", ("E1",)),
        (2, "[E1, E2]", ("E1", "E2")),
        # The reserved syntax is a marker even inside a code span, exactly as rendering treats it.
        (3, "[E3]", ("E3",)),
    ]
    assert CitationRenderer(inline=True).without_markers(answer) == (
        "Use `items[0]` and [42]. Tea. Both; see ``."
    )


@pytest.mark.parametrize(
    ("marker", "labels", "rendered"),
    [
        ("[E1; E2]", ("E1", "E2"), "[1, 2]"),
        ("[E2 and E1]", ("E2", "E1"), "[1, 2]"),
        ("[E1, and E3]", ("E1", "E3"), "[1, 2]"),
        ("[E1-E3]", ("E1", "E2", "E3"), "[1, 2, 3]"),
        ("[E3 \N{EN DASH} E1]", ("E1", "E2", "E3"), "[1, 2, 3]"),
        ("[E01, E02-E03]", ("E1", "E2", "E3"), "[1, 2, 3]"),
    ],
    ids=["semicolon", "and", "comma-and", "range", "reversed-en-dash-range", "leading-zeros"],
)
def test_other_label_list_spellings_are_markers(
    marker: str, labels: tuple[str, ...], rendered: str
) -> None:
    answer = f"Fact {marker}."
    evidence = {f"E{number}": _chunk(f"chunk-{number}") for number in (1, 2, 3)}

    rows = citation_occurrences(answer)
    result = CitationRenderer(inline=True).render(
        answer, evidence=evidence, verified_chunk_ids={f"chunk-{n}" for n in (1, 2, 3)}
    )

    assert rows is not None and [row.claimed_labels for row in rows] == [labels]
    assert result.text == f"Fact {rendered}."
    assert CitationRenderer(inline=True).without_markers(answer) == "Fact."


def test_a_range_past_the_occurrence_limit_is_rejected() -> None:
    assert citation_occurrences(f"Fact [E1-E{MAX_CITATION_OCCURRENCES}].") is not None
    assert citation_occurrences(f"Fact [E1-E{MAX_CITATION_OCCURRENCES + 1}].") is None
    assert citation_occurrences("Fact [E1-E999999999].") is None


_LONG = "9" * 4301


@pytest.mark.parametrize(
    ("marker", "claimed"),
    [
        (f"[E1-E{_LONG}]", None),
        (f"[E{_LONG}-E1]", None),
        (f"[E{_LONG}]", [(f"E{_LONG}",)]),
    ],
    ids=["long-upper-bound", "long-lower-bound", "long-single-label"],
)
def test_a_label_too_long_for_any_passage_cites_nothing(
    marker: str, claimed: list[tuple[str, ...]] | None
) -> None:
    answer = f"Fact {marker}."
    renderer = CitationRenderer(inline=True)

    rows = citation_occurrences(answer)
    result = renderer.render(
        answer, evidence={"E1": _chunk("chunk-1")}, verified_chunk_ids={"chunk-1"}
    )

    assert (None if rows is None else [row.claimed_labels for row in rows]) == claimed
    assert result.text == "Fact."
    assert result.citations == ()
    assert renderer.without_markers(answer) == "Fact."


@pytest.mark.parametrize(
    ("answer", "accepted"),
    [
        (" [E1]" * MAX_CITATION_OCCURRENCES, True),
        (" [E1]" * (MAX_CITATION_OCCURRENCES + 1), False),
        ("[" + ", ".join(["E1"] * (MAX_CITATION_OCCURRENCES + 1)) + "]", False),
    ],
    ids=["at-limit", "too-many-markers", "too-many-labels"],
)
def test_occurrence_table_is_bounded(answer: str, accepted: bool) -> None:
    rows = citation_occurrences("Tea" + answer)

    assert (rows is not None) is accepted


@pytest.mark.parametrize(
    ("answer", "material"),
    [
        ("", False),
        ("   ", False),
        ("[E1].", False),
        ("[E1, E2] … !", False),
        ("No [E1].", True),
        ("0 [E1]", True),
        ("`items[0]`", True),
        ("$5 [E1]", True),
        ("```\n[E1]\n```", False),
        ("> [E1]", False),
        ("| [E1] |", False),
        ("+ [E1] = ~", False),
    ],
)
def test_material_text_ignores_markers_whitespace_and_punctuation(
    answer: str, material: bool
) -> None:
    assert has_material_text(answer) is material
