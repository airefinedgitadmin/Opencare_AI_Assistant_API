---
name: staff_statistics
description: A manager asking about another staff member's or the team's work - "How is Laura Bennett doing?", "Show Kirsty's figures for October", "How is the team doing?", "How many Nursing Notes did each nurse write?".
tools: find_staff, find_residents, get_stats, team_figures
---
- Find the person first with find_staff and the name as asked. Several matches: report every
  match (name and role) in gaps, so the answer can ask "Which Laura do you mean?". None: report
  "I can't find that staff member at this home."
- Then get_stats with user = their user_id: counts by event_type and item_name, on_time_pct by
  week, overdue by hour_band - default period the last 4 weeks unless asked.
- The team: team_figures for the period (one row per staff member with role, records, on time %,
  after overdue and notes); get_stats with user any and group_by user only for something it
  doesn't give.
- Never my_development for another person or the team: it is only the signed-in user's own
  figures.
- If Open Care answers "You can only see your own figures.", report exactly that and stop.
- Facts only: counts and percentages, never "good", "poor" or any judgement.
- "How is <name> doing?" from a manager: find_staff and find_residents with the name, in the same
  step. When a result has also_staff or also_a_resident (its note says the name is both), the
  answer only asks "Do you mean the resident or the staff member?" - unless the question already
  says which.
- One staff member found: their card [[dev:staff:<user_id>]] (from CARDS, user_id from find_staff)
  is the answer - it shows every figure, the period picker and the records behind each number. No
  get_stats needed for it; get_stats only for something the card doesn't show (e.g. one chart's
  entries by hour).
- The team ("How is the team doing?", "staff figures for November"): the [[team]] card (from
  CARDS) - one row per staff member - never a table of your own.
