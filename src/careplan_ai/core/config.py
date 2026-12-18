"""Process settings, sourced from `CAREPLAN_AI_*` env vars (or a `.env` file).

`get_settings()` is the only way settings should be obtained - nothing else
in the codebase should read `os.environ` directly. It is cached for the
life of the process; tests that change env vars must call
`get_settings.cache_clear()` (see `tests/conftest.py`).
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from careplan_ai.core.model_config import get_model_spec
from careplan_ai.memory.dsn import DbSettings, build_dsn

_DB_FIELDS = set(DbSettings.model_fields)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CAREPLAN_AI_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["local", "development", "staging", "production"] = "local"
    log_level: str = "INFO"

    # --- inbound auth: shared secret the Java backend sends as X-Api-Key ---
    api_key: SecretStr

    # --- azure openai ---
    azure_openai_endpoint: str
    azure_openai_api_key: SecretStr
    # The Azure resource's deployment alias - what's actually called over HTTP.
    # This is a human-chosen name, not a reliable indicator of the real model.
    azure_openai_deployment: str
    azure_openai_api_version: str = "2024-08-01-preview"

    # Which entry in core/model_config.py's MODEL_REGISTRY describes the real
    # model behind azure_openai_deployment - deliberately a separate setting
    # from the deployment alias above, since deployment names are arbitrary
    # and can end up pointing at a different model later. Defaults to the
    # deployment name itself, which is correct today (the deployment happens
    # to be named after its model); set this explicitly if that ever diverges.
    # Validated against the registry at startup - see _resolve_model_id below.
    model_id: str | None = None

    # --- llm tuning ---
    llm_temperature: float = 0.2
    llm_max_retries: int = 3
    llm_request_timeout_seconds: float = 30.0

    # --- prompt size safety net: the Java backend caps how much history it
    # fetches per resident, but a resident with unusually long free-text notes
    # or a deep care-plan history could still assemble a prompt too large for
    # the model's context window. Rather than let that fail outright, the
    # oldest previous-care-plans/review-notes are trimmed first until the
    # estimated prompt fits within the limit derived below (see
    # llm/context_window.py). The model's actual context window comes from
    # MODEL_REGISTRY via model_id above - swapping models is a model_id change,
    # not a code change, and this limit moves with it automatically. ---
    max_response_tokens: int = 2000
    # Rough allowance for the system prompt, few-shot examples, and message
    # formatting overhead that isn't the per-request context being sized.
    prompt_overhead_tokens: int = 1500

    # --- rate limiting: protects both this service and the Azure OpenAI
    # deployment's own quota from being overwhelmed by one caller.
    # Scoped per end user (see core/rate_limit.py), not per shared API key, so
    # this is a per-PERSON allowance - one generate call roughly every 6
    # seconds sustained. Tune the actual ceiling against the Azure OpenAI
    # deployment's real TPM/RPM quota; no value set here can exceed what Azure
    # itself allows. ---
    rate_limit_requests: int = 10
    rate_limit_window_seconds: int = 60

    # --- care plan agent (X-CarePlan-Version: 2) ---
    # Model routing: the primary model runs both agents (care plan, verifier);
    # the optional fallback model, if configured, does the care plan agent's
    # revisions when its first draft fails the checks. Unset primary values fall back to the
    # azure_openai_deployment/model_id pair above; deployment and model id are
    # separate for the same reason they are there.
    agent_primary_deployment: str | None = None
    agent_primary_model_id: str | None = None
    agent_fallback_deployment: str | None = None
    agent_fallback_model_id: str | None = None
    # Only sent to models whose registry entry supports it (GPT-5 family).
    agent_reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = "low"
    # Only used by models that accept temperature (e.g. gpt-4.1-mini).
    agent_temperature: float = 0.0
    agent_redraft_temperature: float = 0.5
    # Reasoning models count their reasoning in this cap, so keep headroom.
    agent_max_response_tokens: int = 8000
    # Evidence is never cut or clipped silently. What the care plan agent reads
    # (estimated tokens): the assessment, previous care plans and notes linked
    # to this pathway always go in (the request is refused if they alone don't
    # fit), then resident-level notes, most pathway-related first, then newest.
    # Anything over budget is listed in the session's `omitted` ids, never lost.
    agent_max_draft_evidence_tokens: int = 60_000
    # The care plan agent's starting pack: must-read records, then for each
    # need (risk answer, previous action, pathway note) its best matches across
    # ALL the resident's records, up to this many tokens. Everything else stays
    # reachable through its search_records tool.
    agent_pack_tokens: int = 12_000
    agent_pack_matches_per_need: int = 3
    # Records returned per search_records call.
    agent_search_results: int = 8
    # Model turns the care plan agent may take (searching + submitting) per run.
    agent_max_turns: int = 6
    # How many times a submitted plan may be sent back (by the code checks or
    # the verifier agent) to be fixed.
    agent_max_revisions: int = 2
    # The verifier agent checks every AI statement against its cited quotes.
    # Off = statements are marked "not verified" (only for when quota is short).
    agent_verify: bool = True
    # OPENCARE-141: words that make a care plan line read as advice, not a plan. A line using one
    # is sent back to be rewritten once; if it still uses one, staff see a warning to edit it.
    careplan_banned_words: list[str] = Field(
        default_factory=lambda: [
            "should", "would", "could", "might", "may", "maybe", "can", "consider", "try to",
        ]
    )
    # OPENCARE-141: every action says how often or when; one that doesn't is sent back once,
    # then shown with a warning. Off = no frequency check.
    careplan_require_frequency: bool = True
    # OPENCARE-141 (retest 16/12): a plan whose only problems are "leaves out details of [id]"
    # is not sent back to the agent - each revision took 15-50 s and rarely added those details
    # (Falls: 24 -> 17 -> 10), so drafts ran past 2 minutes. The details still show on the card
    # ("possibly missing") for staff. On = send it back for them too (the old behaviour).
    careplan_revise_for_missing_details: bool = False
    # On a 429, wait as long as Azure's Retry-After asks, up to this.
    agent_rate_limit_max_wait_seconds: float = 20.0
    # Reader agents: every record that doesn't fit the care plan agent's pack
    # is read by one, in parallel chunks, and classified for this pathway -
    # so nothing is missed however large the record. Off = such records are
    # only reachable by search and are listed as `omitted` when never read.
    agent_read_all: bool = True
    # A fast model for the readers (e.g. gpt-5-mini); unset = the primary model.
    agent_reader_deployment: str | None = None
    agent_reader_model_id: str | None = None
    agent_reader_reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = "minimal"
    # Records per reader call (estimated tokens) and calls in flight at once.
    agent_reader_chunk_tokens: int = 6_000
    agent_reader_concurrency: int = 8
    # The pathway context each reader gets (assessment answers, previous
    # actions) - context for judging relevance, not evidence.
    agent_reader_context_tokens: int = 2_000
    # Records the readers find relevant are added to the care plan agent's
    # evidence: care needs always, information-only ones up to this budget.
    agent_reader_added_tokens: int = 30_000

    # --- care plan style library (OPENCARE-51): RAG for tone/style only ---
    # none = off (drafts use the neutral house style); memory = tests/dev;
    # pinecone = an integrated-embedding Pinecone index, one namespace per home.
    library_provider: Literal["none", "memory", "pinecone"] = "none"
    library_top_k: int = 5
    # Unedited AI-assisted plans are kept but ranked below staff-written and
    # staff-edited ones; set false to leave them out of retrieval altogether.
    library_include_unedited_ai: bool = True
    pinecone_api_key: SecretStr | None = None
    pinecone_index_name: str = "careplan-style-library"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"
    pinecone_embed_model: str = "llama-text-embed-v2"

    # --- agent memory: Postgres (local / Supabase / Azure Postgres) ---
    # Either the separate DB_* parts or one MEMORY_DB_URL (which wins if set);
    # see memory/dsn.py. Neither configured = in-memory sessions, which are
    # lost on restart and not shared between replicas - tests/dev only.
    memory_db_url: SecretStr | None = None
    db_host: str | None = None
    db_port: int = 5432
    db_name: str | None = None
    db_user: str = "postgres"
    db_password: SecretStr | None = None
    db_sslmode: str | None = None
    # Drafting sessions are deleted this long after they start; saved care plan
    # traces are kept. Neither holds record text: only references to the
    # backend's records, plus the AI's wording encrypted (memory/sealing.py).
    agent_session_ttl_hours: int = 2
    # Key for the AI wording kept in agent memory, and for record fingerprints
    # (a Fernet key: `python -c "from cryptography.fernet import Fernet;
    # print(Fernet.generate_key().decode())"`). Required with a database;
    # in-memory storage uses a throwaway key when unset.
    agent_state_key: SecretStr | None = None

    # Care standards (OPENCARE-99/115/116): the MUST, Waterlow, Choking, Fluid and TPR & BP steps.
    # Unset = careplan_ai/agents/care_plan/care_standards.json; a path to an edited copy changes
    # the clinical wording without a release.
    care_standards_file: str | None = None

    # --- Open Care Buddy chat (OPENCARE-102): /buddy/chat ---
    # Its own deployment if set; unset = the care plan agent's primary deployment above, so
    # no new model account is needed. Model ids must exist in core/model_config.py.
    buddy_deployment: str | None = None
    buddy_model_id: str | None = None
    # Low, so answers stay close to the records. Only sent to models that accept it
    # (gpt-4.1-mini); GPT-5-family models take reasoning effort instead.
    buddy_temperature: float = 0.1
    buddy_reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = "low"
    # Reasoning models count their reasoning in this cap, so keep headroom.
    buddy_max_response_tokens: int = 4000
    # The whole model call, retries included; over it the caller gets ai_unavailable.
    buddy_timeout_seconds: float = 45.0
    # A 429 (rate limited) is retried this many times, waiting Azure's Retry-After up to the max,
    # while the time budget above allows. Buddy only - the care plan has its own retry settings.
    buddy_rate_limit_retries: int = Field(default=1, ge=0, le=3)
    buddy_rate_limit_max_wait_seconds: float = Field(default=5.0, gt=0)
    # --- Handover notes (OPENCARE-137): /buddy/handover/draft and /improve ---
    # One structured call writes every line with its quotes, so it takes longer than a chat
    # answer (often 30-50 s). Handover's own limits, so a slow draft is not cut at the shared
    # 30 s per try (llm_request_timeout_seconds) and tried again from the start.
    # The whole call, retries included; over it the caller gets ai_unavailable.
    handover_timeout_seconds: float = Field(default=90.0, gt=0)
    # One model try.
    handover_llm_timeout_seconds: float = Field(default=80.0, gt=0)
    # --- Well-being Summary (OPENCARE-144): /buddy/wellbeing/summary ---
    # One structured call for the summary lines and key events; it runs in Java's background job.
    wellbeing_timeout_seconds: float = Field(default=90.0, gt=0)
    wellbeing_llm_timeout_seconds: float = Field(default=80.0, gt=0)
    # Lines kept at most. Below Java's minimum, Java adds the facts' own wording (not here, so a
    # summary is only marked AI assisted when the model's wording survived).
    wellbeing_max_lines: int = Field(default=8, ge=1)
    # Java drops a longer line, so it is dropped here too.
    wellbeing_line_max_chars: int = Field(default=300, ge=20)
    # A shorter quote is not evidence (a single letter is "in" every note).
    wellbeing_quote_min_chars: int = Field(default=8, ge=1)
    # A figure written as a word is still an invented figure (lines and event labels).
    wellbeing_number_words: str = (
        r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
        r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
        r"seventy|eighty|ninety|hundred|thousand|million|once|twice|thrice|half|halved|double|"
        r"doubled|triple|tripled|quarter|dozen|percent|per cent|first|second|third|fourth|fifth|"
        r"sixth|seventh|eighth|ninth|tenth|january|february|march|april|june|july|august|"
        r"september|october|november|december)\b"
    )
    # Never in a summary line: links, e-mail addresses, advice (the summary reports, never advises).
    wellbeing_banned_words: str = (
        r"(https?://|www\.|[\w.+-]+@[\w-]+\.\w|\b(should|consider\w*|recommend\w*|advis\w*|"
        r"must|need to|needs to)\b)"
    )
    # Wording that says "better" - not allowed on a worse or unchanged fact.
    wellbeing_better_words: str = (
        r"\b(improv\w*|better|excellent|good|great|healthier|reassuring|positive\w*)\b"
    )
    # Wording that says "worse" - not allowed on a better or unchanged fact.
    wellbeing_worse_words: str = r"\b(wors\w*|declin\w*|deteriorat\w*|poor\w*|concern\w*)\b"
    # Turns of the current chat sent with each question, and sources kept from an answer.
    buddy_history_turns: int = Field(default=6, ge=0)
    buddy_max_sources: int = Field(default=5, ge=1)
    # --- agentic Buddy (/buddy/agent/step; Java runs the loop and the tools) ---
    # Time for one step's model calls (planning, reading chunks); over it the step fails (502).
    buddy_agent_step_seconds: float = 40.0
    # The same for a streamed step: progress keeps the connection open, so a long period (a year
    # of notes) is read in full rather than cut short.
    buddy_agent_stream_step_seconds: float = 240.0
    # Evidence kept across steps (estimated tokens); above it, it is read down to what matters.
    buddy_agent_evidence_tokens: int = Field(default=12_000, ge=1_000)
    # New records above this (estimated tokens) are read in parallel chunks of this size.
    buddy_agent_chunk_tokens: int = Field(default=4_000, ge=500)
    buddy_agent_reader_concurrency: int = Field(default=6, ge=1)
    # Longest text kept from one record (characters) before it is read down.
    buddy_agent_item_chars: int = Field(default=800, ge=100)
    # Largest one record may be (estimated tokens) after that: a record with long lists inside (an
    # assessment's answers, an image) is cut to its start, so no read can go over the model's limit.
    buddy_agent_record_tokens: int = Field(default=2_000, ge=200)
    # Tool calls the planner may ask for in one step (Java caps it too).
    buddy_agent_max_calls: int = Field(default=6, ge=1)
    # An answer about one resident gets the boxes and charts its own words and the evidence call for
    # (buddy/companions.py); false = only the ones the AI wrote.
    buddy_agent_companions: bool = True
    # A last look at the answer's layout, only when it has a fault (buddy/self_check.py); the
    # draft is kept when the fix fails, is late or changes any fact. false = never.
    buddy_agent_self_check: bool = True
    buddy_agent_self_check_seconds: float = 15.0
    # --- orchestrated Buddy (/buddy/orchestrate/stream): this service plans, runs the agents
    # and calls Open Care's tools with the user's own token, so Open Care checks every permission.
    # Sub-tasks the planner may make for one question, and how many run at once.
    buddy_orch_max_tasks: int = Field(default=6, ge=1, le=12)
    buddy_orch_parallel: int = Field(default=4, ge=1)
    # Tool-calling turns one worker agent may take, and tool calls per turn.
    buddy_orch_worker_steps: int = Field(default=4, ge=1, le=10)
    buddy_orch_calls_per_step: int = Field(default=5, ge=1)
    # One Open Care tool call (seconds); everything before writing; the written answer.
    buddy_orch_tool_seconds: float = 45.0
    buddy_orch_gather_seconds: float = 150.0
    buddy_orch_write_seconds: float = 90.0
    # Searches of the home's documents for one question (a repeat of the same search, in any
    # word order, is answered from the first one and never counted).
    buddy_orch_document_searches: int = Field(default=2, ge=1)
    # Folder holding chat_prompt.md and open_care_guide.md; unset = the files shipped in
    # careplan_ai/buddy/prompts. Lets the wording change without a release.
    buddy_prompt_dir: str | None = None

    # --- Buddy knowledge indexing (OPENCARE-109): /buddy/kb/index ---
    buddy_kb_max_bytes: int = 10 * 1024 * 1024
    # Characters of the document sent to the model.
    buddy_kb_max_chars: int = 12_000
    buddy_kb_min_tags: int = 3
    buddy_kb_max_tags: int = 6
    buddy_kb_kinds: list[str] = Field(
        default_factory=lambda: ["Policy", "Procedure", "Guidance", "Emergency procedure"]
    )
    buddy_kb_emergency_kind: str = "Emergency procedure"
    # The emergency types a procedure can be for, when Java doesn't send the home's own list.
    buddy_kb_emergency_ids: list[str] = Field(
        default_factory=lambda: ["collapse", "fire", "missing", "power", "flood", "gas"]
    )

    @model_validator(mode="after")
    def _resolve_model_id(self) -> "Settings":
        if self.model_id is None:
            self.model_id = self.azure_openai_deployment
        get_model_spec(self.model_id)  # fail fast at startup on an unregistered model
        return self

    @model_validator(mode="after")
    def _resolve_agent_models(self) -> "Settings":
        if self.agent_primary_deployment is None:
            self.agent_primary_deployment = self.azure_openai_deployment
            if self.agent_primary_model_id is None:
                self.agent_primary_model_id = self.model_id
        elif self.agent_primary_model_id is None:
            self.agent_primary_model_id = self.agent_primary_deployment
        assert self.agent_primary_model_id is not None
        get_model_spec(self.agent_primary_model_id)
        if self.agent_fallback_deployment is not None:
            if self.agent_fallback_model_id is None:
                self.agent_fallback_model_id = self.agent_fallback_deployment
            get_model_spec(self.agent_fallback_model_id)
        if self.agent_reader_deployment is not None:
            if self.agent_reader_model_id is None:
                self.agent_reader_model_id = self.agent_reader_deployment
            get_model_spec(self.agent_reader_model_id)
        if self.buddy_deployment is None:
            self.buddy_deployment = self.agent_primary_deployment
            if self.buddy_model_id is None:
                self.buddy_model_id = self.agent_primary_model_id
        elif self.buddy_model_id is None:
            self.buddy_model_id = self.buddy_deployment
        assert self.buddy_model_id is not None
        get_model_spec(self.buddy_model_id)
        return self

    @property
    def memory_db_dsn(self) -> str | None:
        """The usable connection string, or None when the DB isn't configured."""
        return build_dsn(DbSettings.model_validate(self.model_dump(include=_DB_FIELDS)))

    @property
    def max_context_tokens(self) -> int:
        """Derived, not a settable field - stays correct automatically whenever
        model_id points at a different MODEL_REGISTRY entry."""
        assert self.model_id is not None, "_resolve_model_id validator should always set this"
        spec = get_model_spec(self.model_id)
        return spec.context_window_tokens - self.max_response_tokens - self.prompt_overhead_tokens


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # required fields are populated from env
