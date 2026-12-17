"""17/12/2026: one record of ~318,000 tokens went to the reader whole (over GPT-5's 272,000 limit).
Every read of it was refused, the combining levels read it again and again, and the question failed
after minutes of retries that used up the shared rate limit. Records are now cut at every level and
capped in size, and a record a read failed on is not read again."""

from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from careplan_ai.buddy import agent
from careplan_ai.buddy.agent_schemas import Relevant
from careplan_ai.core.config import get_settings


def _huge_assessment(ref: str = "A1") -> dict[str, Any]:
    return {
        "ref": ref,
        "resident": "Devendra Patil",
        "when": "15/12/2026 10:00",
        "type": "Assessment",
        "answers": [{"question": f"Q{i}", "answer": "word " * 200} for i in range(2_000)],
        "image": "iVBORw0KGgo" * 50_000,
    }


def test_long_text_is_cut_inside_lists_and_nested_records() -> None:
    item = {
        "ref": "N1",
        "outer": "a" * 50,
        "nested": {"text": "b" * 2_000},
        "list": ["c" * 2_000, 3],
    }
    out = agent._trim(item, 100)
    assert out["outer"] == "a" * 50
    assert len(out["nested"]["text"]) <= 102
    assert len(out["list"][0]) <= 102
    assert out["list"][1] == 3


def test_an_oversized_record_is_capped_and_keeps_what_identifies_it() -> None:
    capped = agent.cap_record(_huge_assessment(), 2_000)
    assert agent.estimate_tokens(capped) <= 2_100
    assert capped["ref"] == "A1"
    assert capped["resident"] == "Devendra Patil"
    assert capped["when"] == "15/12/2026 10:00"
    assert capped["content"].startswith('{"answers"')
    assert "cut" in capped


def test_a_record_within_the_cap_is_unchanged() -> None:
    small = {"ref": "N2", "note": "Ate well."}
    assert agent.cap_record(small, 2_000) is small


def test_flatten_never_passes_a_record_over_the_cap(base_env: None) -> None:
    result = {"ok": True, "items": [_huge_assessment()]}
    results = [{"name": "assessments", "args": {}, "result": result}]
    get_settings.cache_clear()
    out = agent.flatten(results, 800)
    assert agent.estimate_tokens(out[0]) <= get_settings().buddy_agent_record_tokens + 100


async def test_a_record_a_read_failed_on_is_not_read_again(
    base_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [
        {
            "ref": f"N{i}",
            "resident": "Devendra Patil",
            "when": f"{i:02d}/12/2026",
            "note": "x" * 3_000,
        }
        for i in range(1, 40)
    ]
    reads: dict[str, int] = {}

    async def reader(role: str, schema: type, messages: list[BaseMessage]) -> Relevant:
        records = str(messages[0].content)
        reads["N1"] = reads.get("N1", 0) + ('"N1"' in records)
        if '"N1"' in records:
            raise RuntimeError("refused")
        refs = [f"N{i}" for i in range(2, 40) if f'"N{i}"' in records]
        facts = [Relevant.Fact(refs=[r], fact="long fact " + "y" * 3_000) for r in refs]
        return Relevant(facts=facts)

    get_settings.cache_clear()
    monkeypatch.setattr(agent, "invoke_structured", reader)
    kept = await agent.read_down("Summarise Devendra's last 3 days", entries)

    assert reads["N1"] == 1
    assert any(e.get("ref") == "N1" for e in kept)
