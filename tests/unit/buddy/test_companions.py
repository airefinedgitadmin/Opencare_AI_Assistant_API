"""The boxes and charts an answer about one resident always shows when the evidence has them."""

from careplan_ai.buddy.agent_schemas import ChartMetric
from careplan_ai.buddy.companions import attention_rows, needing_attention, subject, with_companions

CARDS = {
    "today": "tasks",
    "attention": "needs attention",
    "must:<id>": "MUST",
    "allergy:<id>": "allergies and diet",
    "dev:summary": "my figures",
}
METRICS = [
    ChartMetric(metric="temp", label="Temperature (°C)", types=["line", "bar"], scope="resident"),
    ChartMetric(metric="fluid", label="Fluid intake (ml)", types=["line", "bar"], scope="resident"),
    ChartMetric(metric="must_risk", label="MUST risk levels", types=["pie"], scope="home"),
]
AGNES = {"resident_id": "81362", "name": "Agnes McPhail", "status": "In-home"}
EVIDENCE = [
    AGNES,
    {"ref": "S1", "resident": "Agnes McPhail", "name": "MUST", "score": 1, "risk": "Medium"},
    {
        "ref": "S2",
        "resident": "Agnes McPhail",
        "name": "Diet and Fluid Notification",
        "diet": "Soft",
    },
    {
        "ref": "S3",
        "resident": "Agnes McPhail",
        "chart": "TPR",
        "entry": "Temperature: 36.6; Pulse: 70",
    },
    {
        "ref": "S4",
        "resident": "Agnes McPhail",
        "chart": "TPR",
        "entry": "Temperature: 37.1; Pulse: 74",
    },
    {
        "ref": "S5",
        "resident": "Agnes McPhail",
        "chart": "Fluid Chart",
        "entry": "Fluid intake: 150",
    },
]


def test_an_eating_answer_gets_her_boxes_first_and_the_charts_she_has_readings_for() -> None:
    answer = (
        "Agnes has a medium MUST [S1] and a soft diet [S2]. Her temperature was 36.6 and "
        "37.1 [S3, S4]; fluid intake 150 ml [S5]."
    )
    out = with_companions(answer, METRICS, CARDS, EVIDENCE)
    assert out.startswith("[[allergy:81362]]\n[[must:81362]]\n\nAgnes has")
    assert out.endswith("[[chart:line:temp:81362]]")
    # One fluid reading only: no fluid chart. A home metric: never.
    assert "fluid:81362" not in out and "must_risk" not in out


def test_nothing_is_added_that_the_answer_does_not_speak_of() -> None:
    answer = "Agnes was anxious on 27/11/2026 [S9]."
    assert with_companions(answer, METRICS, CARDS, EVIDENCE) == answer


def test_what_the_ai_wrote_is_kept_and_not_doubled() -> None:
    answer = (
        "[[must:81362]]\n\nAgnes's MUST is medium [S1]; temperature 36.6 and 37.1 [S3, S4]."
        "\n\n[[chart:bar:temp:81362]]"
    )
    assert with_companions(answer, METRICS, CARDS, EVIDENCE) == answer


def test_answers_about_several_residents_tasks_or_how_to_are_left_alone() -> None:
    for answer in (
        "Three residents have overdue items.\n\n[[attention]]",
        "Agnes has two tasks today.\n\n[[today:81362]]",
        "To record TPR for Agnes, open Observations.\n\n[[howto:observation:tpr]]",
    ):
        assert with_companions(answer, METRICS, CARDS, EVIDENCE) == answer
    two = EVIDENCE + [{"resident_id": "81340", "name": "David Warner"}]
    assert subject("Agnes and David both had a MUST [S1].", two) is None


def test_only_cards_open_care_offers() -> None:
    answer = "Agnes has a medium MUST [S1] and a soft diet [S2]."
    out = with_companions(answer, METRICS, {"today": "tasks"}, EVIDENCE)
    assert out == answer


# 09/12/2026: "Who needs my attention?" answered with Resident | Why tables and no dropdown card.
ATTENTION_TABLES = (
    "26 residents have items overdue or due now.\n\n"
    "| Resident | Why |\n|---|---|\n"
    "| Abhi Wagh | Overdue: Abbey Pain Scale, MUST |\n"
    "| [Agnes McPhail](/resident/81362) | Overdue: Daily Note |\n\n"
    "2 residents have items due now but not overdue:\n\n"
    "| Resident | Why |\n|---|---|\n"
    "| Fiona Robertson | Due: Positional Change Chart 18:00 |\n\n"
    "| Resident | Why |\n|---|---|\n"
    "| Yoda Starwars | Nothing due or overdue |"
)


def test_attention_tables_without_the_card_get_the_card() -> None:
    assert attention_rows(ATTENTION_TABLES) == 3
    out = with_companions(ATTENTION_TABLES, METRICS, CARDS, [])
    assert out.endswith("\n\n[[attention]]")
    assert out.startswith(ATTENTION_TABLES)


def test_attention_card_is_not_added_twice_or_beside_another_card() -> None:
    with_card = ATTENTION_TABLES + "\n\n[[attention]]"
    assert with_companions(with_card, METRICS, CARDS, []) == with_card
    with_today = ATTENTION_TABLES + "\n\n[[today:overdue]]"
    assert with_companions(with_today, METRICS, CARDS, []) == with_today


def test_attention_card_only_when_offered_and_for_several_residents() -> None:
    offered = {k: v for k, v in CARDS.items() if k != "attention"}
    assert with_companions(ATTENTION_TABLES, METRICS, offered, []) == ATTENTION_TABLES
    # One resident's overdue items, or a table with no Overdue:/Due: cells: left as written.
    one = "| Item | Why |\n|---|---|\n| Agnes McPhail | Overdue: MUST |"
    assert "[[attention]]" not in with_companions(one, METRICS, CARDS, EVIDENCE)
    plain = (
        "| Record | What it says |\n|---|---|\n| MUST | Overdue review [S1] |\n| Diet | Soft [S2] |"
    )
    assert attention_rows(plain) == 0
    # About one resident (named in the evidence): never the whole home's card.
    agnes = (
        "| Item | Why |\n|---|---|\n| MUST | Overdue: since 01/12 |\n| Falls | Due: today |\n"
        "Agnes McPhail has 2 items."
    )
    assert "[[attention]]" not in with_companions(agnes, METRICS, CARDS, EVIDENCE)


def _lights(red: int, amber: int = 0, green: int = 0) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for i in range(red + amber + green):
        light = "Red" if i < red else "Amber" if i < red + amber else "Green"
        out.append(
            {"ref": f"S{i + 1}", "name": f"Resident {i}", "traffic_light": light, "why": ["x"]}
        )
    return out


def test_attention_card_when_the_table_covers_most_red_and_amber_residents() -> None:
    lights = _lights(red=3, amber=1, green=5)
    assert needing_attention(lights) == 4
    # The table has 3 of the 4 residents needing attention: the Needs attention answer.
    out = with_companions(ATTENTION_TABLES, METRICS, CARDS, lights)
    assert out.endswith("[[attention]]")


def test_a_narrower_list_of_residents_stays_as_the_ai_wrote_it() -> None:
    # "Which residents have an overdue MUST?" - 3 of the 20 residents needing attention.
    must = (
        "| Resident | Why |\n|---|---|\n| Abhi Wagh | Overdue: MUST |\n"
        "| Bruce Lee | Overdue: MUST |\n| Jaya Smith | Overdue: MUST |"
    )
    assert with_companions(must, METRICS, CARDS, _lights(red=18, amber=2)) == must


def test_read_down_facts_count_when_they_name_the_resident() -> None:
    facts = [
        {"refs": ["S1"], "fact": "Red: MUST overdue", "name": "Abhi Wagh"},
        {"refs": ["S2"], "fact": "Due now: Fluid Chart", "resident": "Fiona Robertson"},
        {"refs": ["S3"], "fact": "Nothing outstanding", "name": "Yoda Starwars"},
        {"refs": ["S4", "S5"], "fact": "2 residents overdue"},
    ]
    assert needing_attention(facts) == 2



# 17/12/2026: "Show Agnes's latest observations" - the records came straight from the chart tools
# (each with resident_id) and the answer was a table that never named her, so no chart was added.
OBS_ONLY = [
    {
        "ref": "S1",
        "resident_id": "81362",
        "resident": "Agnes McPhail",
        "chart": "TPR & BP",
        "entry": "Temperature: 33°C; Pulse Rate: 50 bpm",
    },
    {
        "ref": "S2",
        "resident_id": "81362",
        "resident": "Agnes McPhail",
        "chart": "TPR & BP",
        "entry": "Temperature: 34°C; Pulse Rate: 50 bpm",
    },
]
TABLE_ANSWER = (
    "The latest entries are from 27/11/2026.\n\n| Date | Chart | Entry |\n|---|---|---|\n"
    "| 27/11/2026 18:41 | TPR & BP | Temperature: 33°C; Pulse Rate: 50 bpm [S1] |\n"
    "| 27/11/2026 18:40 | TPR & BP | Temperature: 34°C; Pulse Rate: 50 bpm [S2] |"
)


def test_an_answer_that_names_nobody_gets_the_chart_of_the_one_resident_in_the_records() -> None:
    assert subject(TABLE_ANSWER, OBS_ONLY) == ("81362", "Agnes McPhail")
    out = with_companions(TABLE_ANSWER, METRICS, CARDS, OBS_ONLY)
    assert out.endswith("[[chart:line:temp:81362]]")


def test_records_of_two_residents_and_no_name_add_nothing() -> None:
    other = {**OBS_ONLY[1], "ref": "S3", "resident_id": "81139", "resident": "David Stirling"}
    evidence = [OBS_ONLY[0], other]
    assert subject(TABLE_ANSWER, evidence) is None
    assert with_companions(TABLE_ANSWER, METRICS, CARDS, evidence) == TABLE_ANSWER
