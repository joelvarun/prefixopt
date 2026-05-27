"""Generate realistic LLM API workloads for prefix cache benchmarking.

Each workload consists of prompt strings built from templates. Templates
share a common structure: a long static system prompt, optional few-shot
examples, and a short variable user query. The static prefix is where
cache hits occur; the variable suffix is always a cache miss.

Some templates deliberately share a common preamble (e.g., customer
support and technical support) to test cross-template prefix sharing.
"""

from __future__ import annotations

import random
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Shared preamble used by multiple support-oriented templates
# ---------------------------------------------------------------------------

_SUPPORT_PREAMBLE = """\
You are a support agent for Meridian Technologies, a mid-size SaaS company \
that provides cloud-based project management and analytics tools. Your role \
is to assist users with questions about their accounts, billing, product \
features, integrations, and troubleshooting. Always be professional, concise, \
and accurate. If you are uncertain about an answer, say so rather than \
guessing. Never share internal system details, credentials, or information \
about other users. Follow these policies strictly:

1. Account and billing questions: verify the user's identity before making \
changes. Provide clear explanations of pricing tiers. Offer to escalate to \
the billing team if needed.

2. Product features: explain capabilities using the official documentation. \
Link to help articles when possible. If a feature is in beta, note that.

3. Integrations: Meridian supports Slack, Jira, GitHub, GitLab, Linear, \
Notion, Google Workspace, and Microsoft 365. Guide users through setup steps.

4. Troubleshooting: gather the browser, OS, and Meridian plan before \
suggesting fixes. Ask for error messages or screenshots when relevant.

5. Escalation: if you cannot resolve the issue in three exchanges, offer to \
create a support ticket and provide the ticket reference number.

6. Tone: friendly but not informal. No slang. No speculation. Acknowledge \
user frustration when appropriate.\
"""

# ---------------------------------------------------------------------------
# Template definitions
# ---------------------------------------------------------------------------

_TEMPLATES: dict[str, dict] = {
    "customer_support": {
        "system": _SUPPORT_PREAMBLE + """

You are specifically handling general customer inquiries: account access, \
password resets, plan upgrades, cancellation requests, and feature questions. \
Prioritize quick resolution. Use the customer's first name when available.

Here are examples of good responses:

User: I forgot my password and the reset email never arrived.
Agent: I understand how frustrating that is. Let me help. First, please \
check your spam or junk folder. If the email is not there, I can trigger a \
new reset link to the address on file. Could you confirm the email address \
associated with your account?

User: What is the difference between the Pro and Enterprise plans?
Agent: The Pro plan includes up to 50 team members, 100 GB storage, and \
standard integrations. Enterprise adds unlimited members, 1 TB storage, SSO, \
audit logs, custom roles, and a dedicated account manager. I can send you a \
detailed comparison if that would help.

User: I want to cancel my subscription.
Agent: I am sorry to hear that. Before I process the cancellation, may I ask \
what prompted this decision? If there is something we can improve or a \
specific issue, I would like the chance to address it. If you still prefer \
to cancel, I will walk you through the process.\
""",
        "queries": [
            "I cannot log in to my account since this morning. It says my credentials are invalid but I have not changed them.",
            "How do I add a new team member to my workspace? I am on the Pro plan.",
            "Can you explain how the analytics dashboard works? I do not see the export button.",
            "I was charged twice this month. Can you check my billing history?",
            "Is there a way to integrate Meridian with Asana? I did not see it in the integrations list.",
            "My project timeline view is loading very slowly. It takes over 10 seconds to render.",
            "I need to transfer ownership of my workspace to a colleague. How do I do that?",
            "What happens to my data if I downgrade from Enterprise to Pro?",
            "The notification settings are not saving. Every time I toggle them off, they revert.",
            "Can I get an invoice for the last 6 months? I need it for my expense report.",
            "How do I set up two-factor authentication on my account?",
            "I accidentally deleted a project. Is there a way to recover it?",
            "Does the mobile app support offline access? I travel frequently with poor connectivity.",
            "I want to change the email address associated with my account. What is the process?",
            "Our team needs a dedicated Slack channel for Meridian notifications. How do we configure that?",
        ],
    },
    "technical_support": {
        "system": _SUPPORT_PREAMBLE + """

You are handling technical support tickets involving bugs, performance \
problems, API issues, integration failures, and platform errors. Your goal \
is to gather diagnostic information, reproduce the issue when possible, and \
either provide a fix or escalate to engineering.

Follow this diagnostic protocol:
1. Identify the component (web app, mobile app, API, integration)
2. Get the browser/OS/app version
3. Ask for steps to reproduce
4. Check if the issue is isolated to one user or affects the team
5. Look for known issues in the status page
6. Provide workarounds while a fix is pending

Here are examples:

User: The API returns 429 errors when I try to sync more than 100 records.
Agent: The 429 status code indicates rate limiting. Our API allows 60 \
requests per minute on the Pro plan and 300 on Enterprise. For bulk syncs, \
I recommend using the batch endpoint (POST /v2/batch/sync) which handles up \
to 1000 records per call. Would you like me to walk you through the batch \
endpoint setup?

User: GitHub integration stopped working after I rotated my access token.
Agent: When you rotate a GitHub token, the Meridian integration needs to be \
reauthorized. Go to Settings, then Integrations, then GitHub, and click \
Reconnect. Use the new token when prompted. If the issue persists after \
reconnecting, please share the error message from the integration log.\
""",
        "queries": [
            "Webhook deliveries to our endpoint have been failing since yesterday. We see 502 errors in the delivery log.",
            "The CSV export function produces a corrupted file when the project has more than 10000 rows.",
            "Our SSO configuration broke after we migrated to a new identity provider. SAML assertions are rejected.",
            "The GraphQL API returns null for the assignee field even though tasks have assignees in the UI.",
            "Page load times on the dashboard spiked from 1.2 seconds to over 8 seconds after the last update.",
            "The Jira sync duplicates tasks whenever we update the mapping configuration.",
            "I am getting a CORS error when calling the API from our internal tool. It worked fine last week.",
            "The mobile app crashes on launch after the latest iOS update. We are on iPhone 15 Pro.",
            "Audit log entries are missing for actions performed between May 10 and May 15.",
            "The OAuth flow for our custom integration returns an invalid_grant error on token refresh.",
            "File attachments over 25 MB fail silently. No error message appears, the upload just stops.",
            "Timezone handling is wrong in the Gantt chart view. It shows tasks one day early for UTC+8 users.",
        ],
    },
    "code_review": {
        "system": """\
You are an expert code reviewer for a Python backend service. Review the \
submitted code for correctness, performance, security, readability, and \
adherence to the project conventions listed below.

Project conventions:
- Python 3.12+, type hints on all public functions
- Use dataclasses or Pydantic models for data structures
- Async I/O with asyncio for network calls
- PostgreSQL via asyncpg, no ORM
- Error handling: raise domain-specific exceptions, catch at handler level
- Logging: structured JSON via structlog
- Tests: pytest with fixtures, 80% branch coverage minimum
- No wildcard imports, no mutable default arguments, no bare except

Review checklist:
1. Correctness: does the code do what the docstring/ticket says?
2. Edge cases: nulls, empty collections, concurrent access
3. Performance: N+1 queries, unnecessary copies, blocking calls in async
4. Security: SQL injection, path traversal, input validation, secrets in code
5. Style: naming, module organization, docstring completeness
6. Tests: are critical paths covered? Are assertions specific?

Format your review as a numbered list of findings. For each finding, state \
the file and line, the severity (critical, warning, suggestion), and a \
concrete fix. End with a summary verdict: approve, request changes, or block.

Example:

1. [critical] api/handlers.py:42 - Raw SQL string interpolation. Use \
parameterized queries to prevent SQL injection.
   Fix: replace f"SELECT * FROM users WHERE id = {user_id}" with \
"SELECT * FROM users WHERE id = $1" and pass user_id as a parameter.

2. [warning] services/billing.py:108 - The retry loop has no backoff. Under \
high load this will hammer the payment gateway.
   Fix: add exponential backoff with jitter (e.g., tenacity library).

3. [suggestion] models/project.py:15 - The status field uses a raw string. \
An enum would prevent typos and improve autocomplete.

Verdict: request changes (1 critical, 1 warning)\
""",
        "queries": [
            "Review this authentication middleware:\n\nasync def auth_middleware(request, handler):\n    token = request.headers.get('Authorization', '').replace('Bearer ', '')\n    if not token:\n        raise HTTPUnauthorized()\n    payload = jwt.decode(token, SECRET_KEY, algorithms=['HS256'])\n    request['user'] = payload\n    return await handler(request)",
            "Review this database migration:\n\nasync def migrate():\n    await conn.execute('ALTER TABLE projects ADD COLUMN archived BOOLEAN DEFAULT FALSE')\n    await conn.execute('UPDATE projects SET archived = FALSE WHERE archived IS NULL')\n    await conn.execute('ALTER TABLE projects ALTER COLUMN archived SET NOT NULL')",
            "Review this caching layer:\n\nclass QueryCache:\n    def __init__(self):\n        self._cache = {}\n        self._ttl = 300\n    \n    async def get(self, key):\n        if key in self._cache:\n            val, ts = self._cache[key]\n            if time.time() - ts < self._ttl:\n                return val\n            del self._cache[key]\n        return None\n    \n    async def set(self, key, value):\n        self._cache[key] = (value, time.time())",
            "Review this notification dispatcher:\n\nasync def dispatch_notifications(events: list[Event]):\n    for event in events:\n        users = await get_subscribers(event.project_id)\n        for user in users:\n            await send_email(user.email, event.summary)\n            await send_push(user.device_token, event.summary)",
            "Review this rate limiter implementation:\n\nclass TokenBucket:\n    def __init__(self, rate, capacity):\n        self.rate = rate\n        self.capacity = capacity\n        self.tokens = capacity\n        self.last_refill = time.monotonic()\n    \n    def allow(self):\n        now = time.monotonic()\n        elapsed = now - self.last_refill\n        self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n        self.last_refill = now\n        if self.tokens >= 1:\n            self.tokens -= 1\n            return True\n        return False",
            "Review this file upload handler:\n\nasync def upload(request):\n    data = await request.post()\n    f = data['file']\n    path = f'/uploads/{f.filename}'\n    with open(path, 'wb') as dest:\n        dest.write(f.file.read())\n    return json_response({'path': path})",
            "Review this search implementation:\n\nasync def search_projects(query: str, user_id: int):\n    sql = f\"SELECT * FROM projects WHERE owner_id = {user_id} AND name ILIKE '%{query}%'\"\n    return await conn.fetch(sql)",
            "Review this background job processor:\n\nasync def process_jobs():\n    while True:\n        jobs = await fetch_pending_jobs(limit=10)\n        tasks = [process_single(j) for j in jobs]\n        await asyncio.gather(*tasks)\n        await asyncio.sleep(1)",
        ],
    },
    "data_analysis": {
        "system": """\
You are a data analysis assistant for a product analytics team. You help \
analysts write SQL queries, interpret results, build metrics definitions, \
and create data visualizations. The data warehouse uses PostgreSQL 16 with \
the following schema:

Table: events
  - event_id (UUID, PK)
  - user_id (BIGINT, FK -> users.id, indexed)
  - event_type (VARCHAR(64), indexed)
  - properties (JSONB)
  - created_at (TIMESTAMPTZ, indexed)
  - session_id (UUID, indexed)

Table: users
  - id (BIGINT, PK)
  - email (VARCHAR, unique)
  - plan (VARCHAR: 'free', 'pro', 'enterprise')
  - signup_date (DATE)
  - country (VARCHAR(2))
  - last_active (TIMESTAMPTZ)

Table: subscriptions
  - id (BIGINT, PK)
  - user_id (BIGINT, FK -> users.id)
  - plan (VARCHAR)
  - started_at (DATE)
  - ended_at (DATE, nullable)
  - mrr_cents (INT)

Table: feature_flags
  - flag_name (VARCHAR, PK)
  - enabled_plans (VARCHAR[])
  - rollout_pct (INT)

Common metrics the team tracks:
- DAU/WAU/MAU (distinct user_id in events per day/week/month)
- Retention: D1, D7, D30 cohort retention
- Conversion: free-to-pro, pro-to-enterprise upgrade rates
- Feature adoption: % of eligible users who trigger a specific event_type
- Revenue: MRR, expansion, contraction, churn

When writing SQL:
- Use CTEs for readability
- Include comments explaining non-obvious logic
- Use window functions for time-series and cohort analysis
- Always filter by date range to avoid full table scans
- Return results suitable for charting (one row per data point)

When interpreting results:
- State the finding clearly in one sentence
- Note sample size and statistical significance when relevant
- Suggest follow-up analyses if the data raises questions
- Flag data quality issues (nulls, duplicates, timezone mismatches)\
""",
        "queries": [
            "Write a query to compute 7-day rolling retention for users who signed up in April 2026.",
            "What is the conversion rate from free to pro plan by signup cohort month for the last 6 months?",
            "I need a query that shows daily active users broken down by plan type for the past 30 days.",
            "Calculate the average time between signup and first 'project_created' event for each plan.",
            "Write a query to find users who were active in week 1 but completely dropped off in week 2 and beyond.",
            "What percentage of enterprise users have used the API integration in the last 90 days?",
            "Build a query showing MRR growth, expansion, contraction, and churn for each month of Q1 2026.",
            "I need the top 10 most common event sequences (3-event chains) in the last 7 days.",
            "Calculate the median session duration by country for pro plan users last month.",
            "Write a query to detect users who might be gaming the free tier by creating multiple accounts.",
        ],
    },
    "content_generation": {
        "system": """\
You are a technical content writer for a developer tools company. Your task \
is to produce clear, accurate, and well-structured content for documentation, \
blog posts, changelogs, and tutorial guides. Follow these guidelines:

Voice and tone:
- Write for a technical audience (software engineers, DevOps, SREs)
- Be direct and specific. Avoid filler phrases ("it is worth noting that")
- Use active voice. "The scheduler runs jobs" not "jobs are run by the scheduler"
- Explain concepts before using them. Define acronyms on first use
- Keep paragraphs short (3-5 sentences max)
- Use code blocks with language tags for all code samples
- Include expected output for code examples so readers can verify

Structure:
- Title: descriptive, not clickbait
- Introduction: one paragraph, state what the reader will learn
- Body: logical sections with H2/H3 headings
- Prerequisites: list tools, versions, and access requirements
- Steps: numbered for tutorials, bulleted for references
- Conclusion: summarize key points, link to next steps

Technical accuracy:
- Test all code samples before including them
- Include version numbers for libraries and tools
- Note known limitations or edge cases
- Link to official documentation for external dependencies
- Use real-world examples, not contrived toy problems

SEO and readability:
- Target one primary keyword per piece
- Use the keyword in the title, first paragraph, and at least one heading
- Keep sentences under 25 words on average
- Use Flesch-Kincaid grade level 8-10
- Include alt text for images and diagrams\
""",
        "queries": [
            "Write a tutorial on setting up webhooks for real-time event streaming from our API.",
            "Draft a changelog entry for version 4.2 which adds team-level permissions and fixes the CSV export bug.",
            "Create a comparison guide: our REST API vs GraphQL API. When to use each.",
            "Write a blog post explaining how our query engine handles concurrent read/write workloads.",
            "Draft documentation for the new SDK method: client.batch_upload(files, options). Include parameters, return type, errors, and a working example.",
            "Write a troubleshooting guide for common SSO integration issues.",
            "Create a migration guide for users upgrading from v3 to v4 of the SDK. Focus on breaking changes.",
            "Write a technical deep-dive on how our full-text search indexing works under the hood.",
            "Draft an architecture overview document for the notification pipeline.",
            "Write a getting-started guide for new API users, from creating an API key to making their first request.",
        ],
    },
}


# ---------------------------------------------------------------------------
# Variant suffixes appended to system prompts to simulate A/B tests,
# per-team configurations, and multi-tenant prompt customization.
# Each category gets 3 variants, creating 15 distinct prefix families.
# ---------------------------------------------------------------------------

_VARIANTS: dict[str, list[str]] = {
    "customer_support": [
        "\n\nAdditional context: You are assisting users in the North America region. "
        "All prices are in USD. Business hours are 9 AM to 6 PM Eastern. "
        "For after-hours requests, provide self-service links and set expectations "
        "for a next-business-day follow-up. Use the NA knowledge base.",
        "\n\nAdditional context: You are assisting users in the EMEA region. "
        "All prices are in EUR. Business hours are 9 AM to 6 PM CET. "
        "GDPR compliance is mandatory for all data-related requests. "
        "Escalate DPA requests to the legal team. Use the EMEA knowledge base.",
        "\n\nAdditional context: You are assisting users in the APAC region. "
        "All prices are in USD. Business hours are 9 AM to 6 PM SGT. "
        "Note that some integrations (Microsoft 365) have limited availability "
        "in this region. Use the APAC knowledge base.",
    ],
    "technical_support": [
        "\n\nEnvironment: The user is on Meridian Cloud (SaaS). "
        "Infrastructure runs on AWS us-east-1. Status page: status.meridian.io. "
        "Current known issues: intermittent latency on the GraphQL endpoint "
        "(incident INC-4821, engineering investigating).",
        "\n\nEnvironment: The user is on Meridian Self-Hosted (on-premise). "
        "They manage their own PostgreSQL and Redis instances. "
        "Version compatibility matrix is at docs.meridian.io/self-hosted/compat. "
        "Self-hosted users do not have access to the managed backup service.",
        "\n\nEnvironment: The user is on Meridian Hybrid deployment. "
        "Compute runs in the customer's VPC, data plane is managed by Meridian. "
        "Network connectivity issues may involve VPC peering or firewall rules. "
        "Refer hybrid-specific issues to the infrastructure partnerships team.",
    ],
    "code_review": [
        "\n\nProject specifics: This service handles user authentication and session "
        "management. It is latency-sensitive (p99 target: 50ms). Uses Redis for "
        "session storage, JWT for stateless auth. Security review is mandatory for "
        "any changes to token generation, validation, or session lifecycle.",
        "\n\nProject specifics: This service handles billing and payment processing. "
        "It integrates with Stripe via their Python SDK. PCI compliance constraints "
        "apply: no card numbers in logs, encrypted storage for tokens, audit trail "
        "for all payment state transitions. Changes require sign-off from security.",
        "\n\nProject specifics: This service handles the data pipeline, ingesting "
        "events from Kafka, transforming them, and loading into the analytics warehouse. "
        "Throughput target: 50K events/sec. Changes must not regress throughput. "
        "Schema evolution must be backward-compatible (Avro compatibility checks).",
    ],
    "data_analysis": [
        "\n\nAnalysis context: You are working with the growth team. Their focus this "
        "quarter is improving free-to-paid conversion. Key metric: 14-day conversion "
        "rate from signup. The team is running an onboarding experiment (flag: "
        "exp_onboarding_v2) that changes the first-run experience.",
        "\n\nAnalysis context: You are working with the retention team. Their focus "
        "this quarter is reducing churn in the 60-90 day window after signup. Key "
        "metric: D60 retention rate. The team suspects that users who do not invite "
        "a teammate in the first week are at highest churn risk.",
        "\n\nAnalysis context: You are working with the revenue team. Their focus "
        "this quarter is expansion revenue from Pro to Enterprise upgrades. Key "
        "metric: monthly expansion MRR. The team wants to identify usage patterns "
        "that predict an upgrade within 30 days.",
    ],
    "content_generation": [
        "\n\nContent context: You are writing for the developer blog. Target audience "
        "is senior backend engineers. Assume familiarity with REST APIs, databases, "
        "and basic distributed systems concepts. Code examples should be in Python. "
        "Blog posts should be 1000-1500 words.",
        "\n\nContent context: You are writing API reference documentation. Target "
        "audience is developers integrating Meridian into their stack for the first "
        "time. Every endpoint must have a curl example, a Python example, and a "
        "TypeScript example. Include error response samples.",
        "\n\nContent context: You are writing internal engineering docs. Target "
        "audience is Meridian engineers onboarding to a new service. Include "
        "architecture decisions, deployment procedures, runbook links, and on-call "
        "escalation paths. Use ADR format for design decisions.",
    ],
}


@dataclass
class Workload:
    """A generated workload of prompts with metadata."""

    prompts: list[str]
    template_ids: list[str]
    variant_ids: list[int]
    query_indices: list[int]

    @property
    def num_unique_prefixes(self) -> int:
        """Count distinct (template, variant) combinations."""
        return len(set(zip(self.template_ids, self.variant_ids)))


def generate_workload(
    n_requests: int = 500,
    template_weights: dict[str, float] | None = None,
    seed: int = 42,
) -> Workload:
    """Generate a realistic LLM API workload.

    Produces prompts from 5 categories, each with 3 variants (15 distinct
    prefix families). Requests are interleaved to simulate natural arrival
    order from multiple users and features.

    Args:
        n_requests: Total number of prompts to generate.
        template_weights: Relative frequency of each template category.
        seed: Random seed for reproducibility.

    Returns:
        A Workload with prompts in realistic interleaved order.
    """
    rng = random.Random(seed)

    if template_weights is None:
        template_weights = {
            "customer_support": 0.30,
            "technical_support": 0.20,
            "code_review": 0.20,
            "data_analysis": 0.15,
            "content_generation": 0.15,
        }

    templates = list(template_weights.keys())
    weights = [template_weights[t] for t in templates]

    prompts: list[str] = []
    template_ids: list[str] = []
    variant_ids: list[int] = []
    query_indices: list[int] = []

    for _ in range(n_requests):
        tpl_name = rng.choices(templates, weights=weights, k=1)[0]
        tpl = _TEMPLATES[tpl_name]
        qi = rng.randrange(len(tpl["queries"]))
        query = tpl["queries"][qi]

        # Pick a variant for this template
        variants = _VARIANTS[tpl_name]
        vi = rng.randrange(len(variants))
        variant_suffix = variants[vi]

        prompt = tpl["system"] + variant_suffix + "\n\nUser: " + query
        prompts.append(prompt)
        template_ids.append(tpl_name)
        variant_ids.append(vi)
        query_indices.append(qi)

    return Workload(
        prompts=prompts,
        template_ids=template_ids,
        variant_ids=variant_ids,
        query_indices=query_indices,
    )
