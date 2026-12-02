---
name: staff_statistics
description: A manager asking about another staff member's or the team's work - "How is Laura Bennett doing?", "Show Kirsty's figures for October", "How is the team doing?", "How many Nursing Notes did each nurse write?".
tools: find_staff, get_stats
---
- Find the person first with find_staff and the name as asked. Several matches: report every
  match (name and role) in gaps, so the answer can ask "Which Laura do you mean?". None: report
  "I can't find that staff member at this home."
- Then get_stats with user = their user_id: counts by event_type and item_name, on_time_pct by
  week, overdue by hour_band - default period the last 4 weeks unless asked.
- The team: get_stats with user any and group_by user (and event_type).
- If Open Care answers "You can only see your own figures.", report exactly that and stop.
- Facts only: counts and percentages, never "good", "poor" or any judgement.
