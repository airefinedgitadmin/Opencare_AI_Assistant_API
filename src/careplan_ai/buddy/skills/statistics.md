---
name: statistics
description: Figures about what was recorded - how many entries, notes, assessments or care plans, on time or overdue, by week or chart, what time of day records are late, how many falls were recorded at the home; "how am I doing" with any filter. The signed-in user's own figures, or home-wide counts.
tools: get_stats, my_development
---
- get_stats answers from the activity Open Care keeps: pick measure, filters and group_by.
  - "How many X did I record last week": measure count, user me, event_type and item_name, the dates.
  - "How often am I on time with X": measure on_time_pct, group_by week.
  - "What time am I most often late": due_status overdue, group_by hour_band (and weekday for a heatmap).
  - "How many entries did I save after they were due": due_status after_due (chart entries saved
    after the due time but before overdue). Each row also has after_due and after_overdue counts.
  - "How many care plans have I reviewed": event_type care_plan_reviewed. Reviews are only counted
    when asked for by that event_type; care_plan_created counts every care plan, reviews included.
  - "How many falls this month at the home": user any, item_name Falls Diary - never grouped by user.
  - The records behind a number: measure list with the same filters.
- user is "me" unless the question is about the whole home (any). Never another person: that is
  the staff_statistics skill, for managers.
- Keep tracked_from and timing_note: on_time and overdue only cover records saved since then.
- If Open Care answers "You can only see your own figures.", report exactly that.
- Keep the chart_id of each result: the answer can draw it.
- The whole team's figures, or one staff member's, for a manager: the staff_statistics skill and
  its cards ([[team]], [[dev:staff:<user_id>]]).
