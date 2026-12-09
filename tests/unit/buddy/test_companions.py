"""The boxes and charts an answer about one resident always shows when the evidence has them."""

from careplan_ai.buddy.agent_schemas import ChartMetric
from careplan_ai.buddy.companions import subject, with_companions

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
