"""Open Care Buddy's orchestrator: the AI is the brain for every answer.

    question -> input guardrails -> planner agent (skills catalog) -> plan of sub-tasks
             -> worker agents, in parallel (each limited to its skill's tools; Open Care runs
                the tools with the user's own token, so Open Care checks every permission)
             -> writer agent (rich Markdown, charts and cards, every record fact cited)
             -> output guardrails (labels, numbers, identifiers) -> answer

Open Care (Java) only gathers evidence, checks permissions and links records; it never decides
what the answer says.
"""
