"""The last look at an answer's layout: only when it has a fault, never at the cost of a fact."""

import pytest

from careplan_ai.buddy import self_check
from careplan_ai.buddy.self_check import acceptable, problems

GOOD = (
    "Agnes's records from 07/12/2026 to 09/12/2026 show these areas.\n\n"
    "| Area | What the records show | Last recorded |\n|---|---|---|\n"
    "| Mood | Anxious, needed calming [S3] | 08/12/2026 13:09 |\n\n"
    "[[chart:line:temp:81362]]"
)


def test_a_well_laid_out_answer_has_no_problems() -> None:
    assert problems(GOOD) == []
    assert problems("Agnes has two tasks today.\n\n[[today:81362]]") == []
    # Two short bullets are allowed, and plain points (a refresher's key points) stay bullets.
    assert problems("Key points:\n- one [S1]\n- two [S2]") == []
    points = "- Record every fall promptly.\n- Complete an incident report.\n- Add a body map."
    assert problems(points) == []


def test_the_layout_faults_seen_on_test_are_found() -> None:
    assert "bullets" in problems("- Abhi: overdue [S1]\n- Agnes: overdue [S2]\n- David: due [S3]")
    assert "empty_rows" in problems("| Notes | No notes found in this period. | |")
    assert "empty_rows" in problems("| Assessments | Falls 18/11 [S2] | - |")
    assert "label_range" in problems("Based on traffic lights [S1-S29].")
    assert "token_in_sentence" in problems("The [[today]] card shows your tasks.")


def test_a_fix_that_adds_or_loses_facts_is_not_kept() -> None:
    draft = "- Agnes: MUST 1 on 18/11/2026 [S1]\n- Agnes: weight 52.4 kg [S2]\n- note [S3]"
    table = (
        "| Item | Details |\n|---|---|\n| MUST | 1 on 18/11/2026 [S1] |\n"
        "| Weight | 52.4 kg [S2] |\n| Note | [S3] |"
    )
    assert acceptable(draft, table)
    assert not acceptable(draft, table.replace("52.4", "53.0"))  # a changed figure
    assert not acceptable(draft, table + "\n[S9]")  # a label the draft didn't have
    assert not acceptable(draft + "\n\n[[must:81362]]", table)  # a token lost
    assert not acceptable(draft, "| MUST | 1 [S1] |")  # most of it lost


@pytest.mark.asyncio
async def test_a_good_answer_is_never_sent_to_the_model(
    monkeypatch: pytest.MonkeyPatch, base_env: None
) -> None:
    async def boom(*_: object, **__: object) -> None:
        raise AssertionError("the model was called")

    monkeypatch.setattr(self_check, "_invoke", boom)
    assert await self_check.checked(GOOD, "r1") == GOOD


@pytest.mark.asyncio
async def test_a_failed_fix_keeps_the_draft(
    monkeypatch: pytest.MonkeyPatch, base_env: None
) -> None:
    async def fails(*_: object, **__: object) -> None:
        raise TimeoutError

    monkeypatch.setattr(self_check, "_invoke", fails)
    draft = "- one [S1]\n- two [S2]\n- three [S3]"
    assert await self_check.checked(draft, "r2") == draft
