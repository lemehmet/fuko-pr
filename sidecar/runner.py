"""The ``fuko review`` runner.

Orchestrates one PR review through the configured, pluggable backend:

1. resolve ``.fuko.toml`` and the provider preset,
2. build repo knowledge (from a running sidecar over HTTP, or a local store),
3. translate config -> backend env (ingress),
4. invoke the backend,
5. normalize its output into Review Signals (egress; stubbed until task 8).

Knowledge and PR-context failures degrade gracefully: the review still runs,
just without injected knowledge -- matching the original workflow's behavior.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import httpx

from .backends import get_backend
from .backends.base import ENV_SEAT, InvokeResult, PRRef
from .reviewer.harness import forward_termination
from .fukoconfig import (
    DEFAULT_CONFIG_PATH,
    FukoConfig,
    KnowledgeConfig,
    ModelConfig,
    ReviewConfig,
    ReviewModel,
    load_config,
)
from .pool import breaker_key, expand_credentials, order_pool, partition_roles, resolve_models
from .presets import CredentialGapError, get_preset, resolve_credentials
from .signals import RunReceipt, with_run_receipt
from .status import escalation_needed
from .sizing import required_context
from .stores import get_store

_PR_URL = re.compile(r"https?://[^/]+/([^/]+/[^/]+)/pull/(\d+)")
_DEFAULT_API = "https://api.github.com"


def parse_pr_url(url: str) -> PRRef:
    """Parse a PR URL into a ``PRRef`` (``owner/repo`` + number)."""
    m = _PR_URL.match(url)
    if not m:
        raise ValueError(f"not a pull request URL: {url!r}")
    return PRRef(repo=m.group(1), number=int(m.group(2)), url=url)


def _gh_headers(token: str) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = "Bearer " + token
    return headers


def _fetch_pr_context(pr: PRRef, token: str, api_url: str) -> tuple[list[str], str]:
    """Fetch a PR's changed file paths (paginated) and body via the GitHub API."""
    base = api_url.rstrip("/")
    with httpx.Client(timeout=30.0, headers=_gh_headers(token)) as client:
        meta = client.get(f"{base}/repos/{pr.repo}/pulls/{pr.number}")
        meta.raise_for_status()
        body = meta.json().get("body") or ""

        files: list[str] = []
        page = 1
        while True:
            resp = client.get(
                f"{base}/repos/{pr.repo}/pulls/{pr.number}/files",
                params={"page": page, "per_page": 100},
            )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            files.extend(f["filename"] for f in batch)
            if len(batch) < 100:
                break
            page += 1
    return files, body


def _paginated_get(token: str, api_url: str, path: str) -> list[dict]:
    """Fetch all pages of a paginated GitHub list endpoint at ``path``."""
    base = api_url.rstrip("/")
    out: list[dict] = []
    page = 1
    with httpx.Client(timeout=30.0, headers=_gh_headers(token)) as client:
        while True:
            resp = client.get(f"{base}{path}", params={"page": page, "per_page": 100})
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            out.extend(batch)
            if len(batch) < 100:
                break
            page += 1
    return out


def fetch_inline_comments(pr: PRRef, token: str, api_url: str) -> list[dict]:
    """Fetch all inline review comments on a PR (paginated)."""
    return _paginated_get(token, api_url, f"/repos/{pr.repo}/pulls/{pr.number}/comments")


def fetch_issue_comments(pr: PRRef, token: str, api_url: str) -> list[dict]:
    """Fetch all issue-level comments on a PR (paginated) — e.g. CodeRabbit's walkthrough."""
    return _paginated_get(token, api_url, f"/repos/{pr.repo}/issues/{pr.number}/comments")


def fetch_reviews(pr: PRRef, token: str, api_url: str) -> list[dict]:
    """Fetch all submitted reviews on a PR (paginated)."""
    return _paginated_get(token, api_url, f"/repos/{pr.repo}/pulls/{pr.number}/reviews")


def fetch_pr_head(pr: PRRef, token: str, api_url: str) -> str:
    """Return the PR's current head commit sha."""
    base = api_url.rstrip("/")
    with httpx.Client(timeout=30.0, headers=_gh_headers(token)) as client:
        resp = client.get(f"{base}/repos/{pr.repo}/pulls/{pr.number}")
        resp.raise_for_status()
        return resp.json()["head"]["sha"]


def _head_for_receipts(pr: PRRef, token: str, api_url: str) -> str:
    """Return the PR's HEAD for run receipts, or ``""`` if it cannot be read.

    Receipts are observability, not control flow, so a failure to resolve HEAD
    degrades them to un-anchored ("this instance ran, on an unknown commit")
    rather than failing the review. A consumer treats an empty ``head_sha`` as
    not covering the current HEAD, which withholds a merge rather than granting
    one on unverified coverage.
    """
    try:
        return fetch_pr_head(pr, token, api_url)
    except (httpx.HTTPError, KeyError, ValueError) as e:
        print(f"fuko: could not resolve HEAD for run receipts: {e}", file=sys.stderr)
        return ""


def fetch_check_runs(pr: PRRef, ref: str, token: str, api_url: str) -> list[dict]:
    """Fetch all check-runs for a commit ``ref`` (paginated).

    The list-check-runs endpoint wraps its page under a ``check_runs`` key (unlike
    the bare-array list endpoints handled by :func:`_paginated_get`), and reports the
    full count in ``total_count`` — used here to know when to stop. This is the
    authoritative completion signal for reviewers that publish a check (e.g.
    CodeRabbit's "Review in progress" → "Review completed").
    """
    base = api_url.rstrip("/")
    out: list[dict] = []
    page = 1
    with httpx.Client(timeout=30.0, headers=_gh_headers(token)) as client:
        while True:
            resp = client.get(
                f"{base}/repos/{pr.repo}/commits/{ref}/check-runs",
                params={"page": page, "per_page": 100},
            )
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("check_runs") or []
            out.extend(batch)
            total = payload.get("total_count")
            if not batch or (total is not None and len(out) >= total) or len(batch) < 100:
                break
            page += 1
    return out


def _sidecar_query(url: str, token: str, repo: str, files: list[str], pr_body: str) -> list[dict]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    resp = httpx.post(
        url.rstrip("/") + "/query",
        json={"repo": repo, "files": files, "pr_body": pr_body},
        headers=headers,
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results") if isinstance(data, dict) else None
    return results if isinstance(results, list) else []


def build_knowledge(pr: PRRef, token: str, api_url: str, knowledge: KnowledgeConfig) -> str:
    """Return the formatted knowledge block for ``pr``, or ``""`` on any failure.

    Uses a running sidecar when ``FUKO_URL`` is set (the homelab deployment),
    otherwise queries the configured local store. The local store is constructed
    lazily, so a ``sqlite-vec`` config never has to resolve when the sidecar is used.
    """
    fuko_url = os.environ.get("FUKO_URL", "").strip()
    fuko_token = os.environ.get("FUKO_TOKEN", "")
    try:
        files, pr_body = _fetch_pr_context(pr, token, api_url)
        if fuko_url:
            results = _sidecar_query(fuko_url, fuko_token, pr.repo, files, pr_body)
        else:
            results = get_store(knowledge).query(pr.repo, files, pr_body, None, None)
    except Exception as e:
        print(f"fuko: knowledge build failed, proceeding without it: {e}", file=sys.stderr)
        return ""

    from .cli import format_extra_instructions

    print(f"fuko: injected {len(results)} learnings", file=sys.stderr)
    return format_extra_instructions(results)


def _github_env(token: str) -> dict[str, str]:
    """Map a GitHub token into PR-Agent's CLI (user-token) deployment settings."""
    if not token:
        return {}
    return {"GITHUB__USER_TOKEN": token, "GITHUB__DEPLOYMENT_TYPE": "user"}


def _resolve_actor(token: str, api_url: str) -> str | None:
    """Return the GitHub actor identity a token authenticates as, or ``None``.

    Calls ``GET /user`` and returns the numeric account id as a string -- the
    stable identity two tokens share when they belong to the same user/bot, even
    if the tokens themselves differ.

    A **GitHub App installation token** cannot call ``GET /user`` -- GitHub answers
    ``403`` with the specific message "Resource not accessible by integration" --
    yet it authors comments as the app's own distinct ``<slug>[bot]`` user.
    Returning ``None`` there would wrongly collapse two different apps to
    "unresolvable" and disable concurrent A/B. So on *that* 403 we return a
    per-token surrogate: distinct app tokens get distinct identities (enabling
    concurrency) while the same token reused stays a single identity. The match is
    narrowed to that exact integration message because a bare ``403`` also covers
    rate limits, SSO/org restrictions, and under-scoped PATs -- which are real
    failures that must fall back to ``None`` (sequential) rather than fabricate a
    distinct identity for what may be one actor. Any other failure (network, auth,
    unexpected payload) likewise returns ``None``.
    """
    if not token:
        return None
    base = api_url.rstrip("/")
    try:
        resp = httpx.get(f"{base}/user", headers=_gh_headers(token), timeout=30.0)
        if resp.status_code == 403:
            try:
                payload = resp.json()
            except ValueError:
                payload = None
            message = payload.get("message", "") if isinstance(payload, dict) else ""
            if "not accessible by integration" in message.lower():
                return "bot:" + hashlib.sha256(token.encode()).hexdigest()
            return None
        resp.raise_for_status()
        actor_id = resp.json().get("id")
    except (httpx.HTTPError, ValueError):
        return None
    return str(actor_id) if actor_id is not None else None


def _cb_endpoint() -> tuple[str, str]:
    """Return ``(fuko_url, fuko_token)`` for the sidecar's circuit-breaker API."""
    return os.environ.get("FUKO_URL", "").strip(), os.environ.get("FUKO_TOKEN", "")


def _cb_cooldowns() -> set[str]:
    """Breaker keys (:func:`sidecar.pool.breaker_key`) currently cooling (best-effort).

    Reads the shared state from the sidecar over HTTP when ``FUKO_URL`` is set,
    else from the local Postgres. Any failure yields an empty set -- the breaker
    is an optimization, so a read error must never block a review.
    """
    fuko_url, fuko_token = _cb_endpoint()
    try:
        if fuko_url:
            headers = {"Authorization": "Bearer " + fuko_token} if fuko_token else {}
            resp = httpx.get(fuko_url.rstrip("/") + "/cb/cooldowns", headers=headers, timeout=10.0)
            resp.raise_for_status()
            data = resp.json().get("cooldowns") if isinstance(resp.json(), dict) else None
            return set(data.keys()) if isinstance(data, dict) else set()
        from .circuit_breaker import get_cooldowns

        return set(get_cooldowns().keys())
    except Exception as e:
        print(f"fuko: circuit-breaker read failed, ignoring cooldowns: {e}", file=sys.stderr)
        return set()


def _cb_trip(provider: str, cooldown_seconds: int, reason: str) -> None:
    """Open ``provider``'s breaker (best-effort; a failure must not abort failover)."""
    fuko_url, fuko_token = _cb_endpoint()
    try:
        if fuko_url:
            headers = {"Content-Type": "application/json"}
            if fuko_token:
                headers["Authorization"] = "Bearer " + fuko_token
            resp = httpx.post(
                fuko_url.rstrip("/") + "/cb/trip",
                json={
                    "provider": provider,
                    "cooldown_seconds": cooldown_seconds,
                    "reason": (reason or "")[:500],
                },
                headers=headers,
                timeout=10.0,
            )
            resp.raise_for_status()
        else:
            from .circuit_breaker import trip

            trip(provider, cooldown_seconds, reason)
    except Exception as e:
        print(f"fuko: circuit-breaker trip failed (continuing): {e}", file=sys.stderr)


def _slot_of(model: ModelConfig) -> str | None:
    """Derive the human slot name from a model's ``token_env`` (None when absent).

    ``FUKO_GITHUB_TOKEN_DORIAN`` -> ``dorian``; an entry without a dedicated
    identity (solo configs, backups) has no slot of its own.
    """
    token_env = getattr(model, "token_env", None) or ""
    if not token_env.startswith("FUKO_GITHUB_TOKEN_"):
        return None
    return token_env.removeprefix("FUKO_GITHUB_TOKEN_").lower() or None


def _branch_seats(reviewers: Sequence[ModelConfig]) -> list[str]:
    """The ledger lane each A/B BRANCH occupies (#156), one per reviewer, all distinct.

    Derived for the whole run at once rather than per entry, because "is this
    name mine alone?" is a question about the run and every attempt to answer it
    locally has been wrong in a different way.

    Per branch, in order:

    * its ``slot`` (from ``token_env``: ``FUKO_GITHUB_TOKEN_DORIAN`` ->
      ``dorian``) when no sibling projects onto the same one. The slot is
      preferred because it is model-agnostic: a promoted backup rescues its lane
      rather than opening one, and swapping the model behind a slot keeps the
      state keyed to it.
    * else its ``provider/name`` label. A branch that declares no ``token_env``
      is legal -- :func:`_resolve_branch_identities` returns ``None`` for exactly
      that config and the run goes sequential -- and would otherwise land on
      :data:`sidecar.reviewer.ledger.DEFAULT_SEAT` along with every other such
      branch. The cost of the label is that renaming that branch's model resets
      its ledger, which a slot would have survived.
    * else the label plus its index, for the case the label is not unique either
      (two entries may name the same ``provider/name``).

    Slots are checked against SIBLINGS rather than trusted because two entries
    can project onto one slot in two different ways, and each of them defeats a
    guard that reads plausibly on its own. They may name the same ``token_env``,
    which :func:`_resolve_branch_identities` answers by declining concurrency --
    and the sequential path then runs both branches anyway. Or they may name
    ``..._DORIAN`` and ``..._Dorian``: different env vars, different tokens,
    different actors, so the run goes CONCURRENT, while :func:`_slot_of`
    lowercases both to ``dorian``. Neither path may assume distinctness, so
    neither is given the chance to.

    Sharing a lane is the one outcome this must never produce: both branches
    would carry the other's still-open findings and could close them with a
    ``fixed`` verdict, which needs no reason. One model silently retiring
    another's finding is the precise loss #156 exists to stop, so the last
    resort is a name that cannot collide rather than a name that reads well.
    """
    slots = [_slot_of(entry) for entry in reviewers]
    seats: list[str] = []
    taken: set[str] = set()
    for index, entry in enumerate(reviewers):
        slot = slots[index]
        seat = slot if slot and slots.count(slot) == 1 else f"{entry.provider}/{entry.name}"
        # Terminates: each pass appends to a name already in `taken`, and the
        # set is finite. Reached only by configs that duplicate a label.
        while seat in taken:
            seat = f"{seat}#{index}"
        seats.append(seat)
        taken.add(seat)
    return seats


#: The :class:`InvokeResult` fields that describe what a run spent (#152).
_COST_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "cost_usd",
    "turns",
)


def _costs_of(result: InvokeResult) -> dict:
    """Lift the token/cost fields off a branch result for the metrics row.

    Read through ``getattr`` with a ``None`` default so a third-party backend
    returning an older ``InvokeResult`` shape records "not measured" rather than
    crashing the metrics write; the key set is fixed here (never taken from the
    result) so this can only ever produce arguments ``record()`` accepts.
    """
    return {field: getattr(result, field, None) for field in _COST_FIELDS}


def _transcript_of(result: InvokeResult) -> dict | None:
    """Lift this branch's session-transcript index off its result (#239).

    Read through ``getattr`` for the same reason :func:`_costs_of` is: a backend
    returning an older :class:`InvokeResult` shape -- every pr-agent run, and any
    third-party driver -- records no reference rather than crashing the metrics
    write. An empty mapping is normalized to ``None`` so "no transcript" has one
    spelling on the wire.
    """
    return getattr(result, "transcript", None) or None


def _record_transcript(transcript: dict | None) -> None:
    """Index a stored transcript that will get no metrics row (best-effort, #258).

    ``_run_pool`` throttles PAST an intermediate failover leg: no ``_record_run``
    is made for it, because the chain attributes its one ``review_runs`` row to
    the entry that answered and deliberately under-reports the abandoned leg's
    costs (``tests/test_run_metrics.py::test_review_records_metrics_with_failover``).
    That leg's transcript, however, was captured, closed and SHIPPED inside
    ``AgenticBackend.invoke``'s ``finally`` before the pool ever saw the throttle
    -- so without this the store holds a blob the index cannot describe, which is
    exactly the corpus gap #240's reader enumerates over.

    Only the index row, never a ``review_runs`` row: a leg that a chain refuses
    to bill is not a run to bill here either, and ``review_transcripts`` is keyed
    by the transcript rather than by a run, so it needs no partner row. The write
    order the whole design turns on is preserved in the strongest direction --
    this writes a row nothing references, and never a reference naming a row that
    is not there (``migrations/013``).

    Same two transports and the same never-raises contract as :func:`_record_run`,
    for the same reason: observability must not affect the review that produced
    it. It touches no aggregate table, so a re-delivery cannot double-count
    anything -- ``index_transcript``'s insert is ``ON CONFLICT DO NOTHING``.
    """
    if not transcript:
        return
    try:
        fuko_url, fuko_token = _cb_endpoint()
        if fuko_url:
            headers = {"Content-Type": "application/json"}
            if fuko_token:
                headers["Authorization"] = "Bearer " + fuko_token
            resp = httpx.post(
                fuko_url.rstrip("/") + "/metrics/transcript",
                json=transcript,
                headers=headers,
                timeout=10.0,
            )
            resp.raise_for_status()
        else:
            from .run_metrics import index_transcript

            index_transcript(transcript)
    except Exception as e:
        print(f"fuko: transcript index record failed (continuing): {e}", file=sys.stderr)


def _record_run(
    pr: PRRef,
    model: ModelConfig,
    *,
    slot: str | None,
    duration_s: float,
    attempts: int,
    outcome: str,
    findings: int | None,
    detail: str,
    backend: str = "pr-agent",
    endpoint: str = "",
    costs: dict | None = None,
    transcript: dict | None = None,
) -> None:
    """Persist one review-run metrics row (best-effort, never raises).

    The row carries ``model.credential`` -- which of the provider's keys
    answered, as an index (#299).

    Reaches the sidecar over HTTP when ``FUKO_URL`` is set, else the local
    Postgres module; both degrade to no-ops. Metrics are an observability
    layer -- a failure here must never affect the review that produced them.

    ``backend`` attributes the row to the driver that produced it (#99); it
    defaults to ``"pr-agent"`` so an omitting caller writes the same value the
    ``review_runs`` backfill uses.

    ``costs`` is :func:`_costs_of` applied to the branch's result -- the tokens,
    dollars and turns the run spent (#152), all-``None`` for a backend with no
    usage feed. It travels as a mapping rather than six more keyword arguments
    because it is written and read as one unit, and because both transports here
    (HTTP body and direct call) then carry it identically.

    ``transcript`` is :func:`_transcript_of` applied to the same result -- the
    key that locates this run's stored session transcript plus the per-tool
    figures derived from its feed (#239) -- and ``None`` for a backend that
    captures none. It travels the same way and for the same reasons; what the
    sidecar does with it (its own row, and only then the reference on this one)
    is :func:`sidecar.run_metrics.record`'s business.
    """
    try:
        fuko_url, fuko_token = _cb_endpoint()
        payload = {
            "repo": pr.repo,
            "pr": pr.number,
            "provider": model.provider,
            "model": model.name,
            "slot": slot,
            "duration_s": round(duration_s, 1),
            "attempts": attempts,
            "outcome": outcome,
            "findings": findings,
            "detail": (detail or "")[:500],
            "backend": backend,
            # Caller-supplied (the pool loop resolves it per answering entry,
            # auth-aware for backends that route themselves) -- NOT re-derived
            # here, so the DB row and the receipt can never disagree.
            "endpoint": endpoint,
            "transcript": transcript,
            **(costs or {}),
        }
        # Sent only when it says something: a sidecar older than the column
        # then keeps receiving the body it has always accepted.
        if model.credential > 1:
            payload["credential"] = model.credential
        if fuko_url:
            headers = {"Content-Type": "application/json"}
            if fuko_token:
                headers["Authorization"] = "Bearer " + fuko_token
            resp = httpx.post(
                fuko_url.rstrip("/") + "/metrics/run", json=payload, headers=headers, timeout=10.0
            )
            resp.raise_for_status()
        else:
            from .run_metrics import record

            record(
                pr.repo,
                pr.number,
                model.provider,
                model.name,
                slot=slot,
                duration_s=payload["duration_s"],
                attempts=attempts,
                outcome=outcome,
                findings=findings,
                detail=payload["detail"],
                backend=backend,
                endpoint=endpoint,
                transcript=transcript,
                credential=model.credential,
                **(costs or {}),
            )
    except Exception as e:
        print(f"fuko: run-metrics record failed (continuing): {e}", file=sys.stderr)


def _rh_states(repo: str) -> list[dict]:
    """Last observed reviewer-health rows for ``repo`` (best-effort).

    Reads the shared state from the sidecar over HTTP when ``FUKO_URL`` is set,
    else from the local Postgres. Any failure yields an empty list -- escalation
    is an optimization, so a read error must never block a review.
    """
    try:
        fuko_url, fuko_token = _cb_endpoint()
        if fuko_url:
            headers = {"Authorization": "Bearer " + fuko_token} if fuko_token else {}
            resp = httpx.get(
                fuko_url.rstrip("/") + "/rh/state",
                params={"repo": repo},
                headers=headers,
                timeout=10.0,
            )
            resp.raise_for_status()
            payload = resp.json()
            data = payload.get("reviewers") if isinstance(payload, dict) else None
            return data if isinstance(data, list) else []
        from .reviewer_health import states

        return states(repo)
    except Exception as e:
        print(f"fuko: reviewer-health read failed, no escalation this round: {e}", file=sys.stderr)
        return []


def _observe_reviewer_health(pr: PRRef, token: str, api_url: str) -> None:
    """Record what each external reviewer did on this PR's HEAD (best-effort).

    Called at the end of a review run so the NEXT round can escalate on what
    this one saw (next-round escalation). Fetches the PR artifacts fresh --
    CodeRabbit/Copilot typically post while fuko's own review runs -- and
    persists via the sidecar or the local Postgres. Every failure is swallowed:
    an observation must never fail the review that produced it.
    """
    from .status import reviewer_states

    try:
        head = fetch_pr_head(pr, token, api_url)
        issue_comments = fetch_issue_comments(pr, token, api_url)
        reviews = fetch_reviews(pr, token, api_url)
        try:
            check_runs = fetch_check_runs(pr, head, token, api_url)
        except Exception:
            check_runs = None
        rows = reviewer_states(head, issue_comments, reviews, check_runs, include_fuko=False)
    except Exception as e:
        print(f"fuko: reviewer-health observation skipped: {e}", file=sys.stderr)
        return

    try:
        fuko_url, fuko_token = _cb_endpoint()
        if fuko_url:
            headers = {"Content-Type": "application/json"}
            if fuko_token:
                headers["Authorization"] = "Bearer " + fuko_token
            resp = httpx.post(
                fuko_url.rstrip("/") + "/rh/observe",
                json={
                    "repo": pr.repo,
                    "pr": pr.number,
                    "observations": [
                        {
                            "reviewer": r["backend"],
                            "state": r["state"],
                            "detail": (r.get("detail") or "")[:500],
                        }
                        for r in rows
                    ],
                },
                headers=headers,
                timeout=10.0,
            )
            resp.raise_for_status()
        else:
            from .reviewer_health import observe

            for r in rows:
                observe(pr.repo, r["backend"], r["state"], pr.number, r.get("detail") or "")
        summary = ", ".join(f"{r['backend']}={r['state']}" for r in rows)
        print(f"fuko: reviewer health observed: {summary}", file=sys.stderr)
    except Exception as e:
        print(f"fuko: reviewer-health observation failed (continuing): {e}", file=sys.stderr)


def _normalize(
    backend,
    pr: PRRef,
    model: ModelConfig,
    *,
    compare: bool = False,
    token: str | None = None,
    api_url: str | None = None,
    actor: str | None = None,
    role: str = "active",
) -> int | None:
    """Map the posted review into Review Signals for the winning provider's model.

    Returns the signal count, or ``None`` when the backend has no normalization
    -- the count feeds the review-run metrics row (``findings``). Never raises:
    the review is already posted by this point, so a normalization failure must
    neither fail the branch nor drop its metrics row.

    In A/B ``compare`` mode the backend additionally tags each newly marked inline
    comment with a visible label so the producing branch is legible on the diff. That
    visible label is the configured ``provider/name`` (matching the per-branch summary
    header), kept distinct from the litellm-prefixed ``model_id`` that feeds the
    invisible marker — so a ``zai-coding`` branch reads ``zai-coding/<name>`` on the
    diff rather than its litellm alias ``openai/<name>``.

    The review header label is that same ``provider/name`` on EVERY path, solo
    included (``header_label``): a one-branch ``codex-proxy`` seat would otherwise
    be headed by its litellm id ``anthropic/<name>``, which reads as an Anthropic
    model (mepro#3212). It is passed separately because ``compare_label`` also
    switches on the A/B-only per-finding visible tag.

    ``token``/``api_url`` pin the GitHub identity used to read and edit the comments;
    in concurrent A/B mode each branch passes its own so marking happens under that
    branch's identity. ``actor`` is that identity's user id (from the branch header
    post) so the backend can filter marking to this branch's own comments without a
    ``GET /user`` probe, which 403s for App installation tokens (#66). When unset
    the backend falls back to the process token.
    """
    try:
        preset = get_preset(model.provider)
        model_id = preset.litellm_prefix + model.name
        label = f"{model.provider}/{model.name}"
        signals = backend.normalize_output(
            pr,
            model=model_id,
            compare_label=label if compare else None,
            header_label=label,
            token=token,
            api_url=api_url,
            actor=actor,
            role=role,
        )
        print(f"fuko: normalized {len(signals)} review signals", file=sys.stderr)
        return len(signals)
    except NotImplementedError:
        return None
    except Exception as e:
        print(f"fuko: normalization failed (review already posted): {e}", file=sys.stderr)
        return None


def _estimate_required_context(pr: PRRef, token: str, api_url: str, knowledge: str) -> int | None:
    """Estimate the context window this review needs, or ``None`` if unsizable.

    Fetches the PR diff to size the job; any failure returns ``None`` so
    context-fit ordering is skipped rather than ever blocking a review.
    """
    try:
        base = api_url.rstrip("/")
        headers = _gh_headers(token)
        headers["Accept"] = "application/vnd.github.diff"
        with httpx.Client(timeout=30.0, headers=headers) as client:
            resp = client.get(f"{base}/repos/{pr.repo}/pulls/{pr.number}")
            resp.raise_for_status()
            diff = resp.text
        return required_context(len(diff), len(knowledge))
    except Exception as e:
        print(f"fuko: could not size PR for context-fit, not gating: {e}", file=sys.stderr)
        return None


_FRESH_COMMENT_ENV = {
    "PR_REVIEWER__PERSISTENT_COMMENT": "false",
    "PR_CODE_SUGGESTIONS__PERSISTENT_COMMENT": "false",
}


def _branch_header_body(label: str, role: str, receipt: RunReceipt) -> str:
    """Render the visible branch header plus its embedded run receipt.

    A degraded channel is surfaced in the VISIBLE text, not only in the embedded
    marker: the failure this guards against is a human reading a branch header
    that looks clean and gating on it, so the reduced coverage has to be legible
    without decoding the receipt (#108).
    """
    body = f"🤖 **fuko A/B** — model `{label}`"
    if role != "active":
        body += f" · {role}"
    if receipt.state == "failed":
        body += " · ⚠️ failed"
    dead = [
        f"{name} {state}" for name, state in sorted(receipt.channels.items()) if state != "done"
    ]
    if dead:
        body += f" · ⚠️ reduced coverage: {', '.join(dead)}"
    return with_run_receipt(body, receipt)


def _post_branch_header(
    pr: PRRef,
    token: str,
    api_url: str,
    label: str,
    role: str = "active",
    *,
    head_sha: str = "",
    slot: str | None = None,
    promoted: bool = False,
    backend: str = "pr-agent",
) -> tuple[str | None, int | None, str | None]:
    """Post a model-labelled header issue comment for one A/B branch (best-effort).

    It gives a human a visible anchor for which model produced the summary that
    follows; a failure here must never abort the branch, so it only logs. When
    ``role`` is not ``"active"`` the header carries a visible ``· <role>`` tag
    (e.g. ``· trial``) so a consumer enumerating the branch headers can tell a
    gating (active) instance from a non-gating (trial) one.

    The header also carries an ``in_progress`` :class:`RunReceipt` naming
    ``head_sha``, so the instance is observable as *started* before it has
    produced anything. :func:`_finalize_branch_header` rewrites it on the way out.

    Returns ``(actor, comment_id, login)``: the posting identity's user id as
    reported by the create-comment response -- the one identity probe that works
    for App installation tokens (``GET /user`` 403s for them, #57) -- so marker
    injection can restrict itself to this branch's own comments (#66); the
    comment id so the receipt can be finalized in place; and the identity's
    LOGIN (e.g. ``fuko-gray[bot]``) so the finalized receipt can carry which App
    it was posted under (:attr:`RunReceipt.app`). Any of them is ``None`` when
    unavailable. The opening receipt cannot carry the login -- it is only known
    from the response to the post that embeds it -- so ``app`` lands at
    finalization, the receipt scoring actually reads.
    """
    if not token:
        return None, None, None
    base = api_url.rstrip("/")
    receipt = RunReceipt(
        label=label,
        role=role,
        slot=slot,
        promoted=promoted,
        head_sha=head_sha,
        state="in_progress",
        backend=backend,
    )
    try:
        resp = httpx.post(
            f"{base}/repos/{pr.repo}/issues/{pr.number}/comments",
            json={"body": _branch_header_body(label, role, receipt)},
            headers=_gh_headers(token),
            timeout=30.0,
        )
        resp.raise_for_status()
        payload = resp.json() or {}
        user = payload.get("user") or {}
        actor_id = user.get("id")
        login = user.get("login")
        comment_id = payload.get("id")
        return (
            str(actor_id) if actor_id is not None else None,
            int(comment_id) if comment_id is not None else None,
            str(login) if login else None,
        )
    except (httpx.HTTPError, ValueError) as e:
        print(f"fuko: could not post A/B branch header for {label}: {e}", file=sys.stderr)
        return None, None, None


def _finalize_branch_header(
    pr: PRRef,
    token: str,
    api_url: str,
    comment_id: int | None,
    label: str,
    role: str,
    *,
    head_sha: str,
    slot: str | None,
    result: InvokeResult,
    promoted: bool = False,
    backend: str = "pr-agent",
    app: str | None = None,
) -> None:
    """Rewrite the branch header's receipt with the branch's outcome (best-effort).

    Editing the header in place -- rather than posting a second comment -- keeps
    exactly one receipt per instance per PR, which is what lets a consumer read
    coverage without deduplicating.

    A failure here is logged and swallowed: the review itself is already posted by
    this point, and losing the receipt must never fail a round. The cost of the
    swallow is a receipt stranded at ``in_progress``, which a consumer reads as
    *not done* -- the fail-safe direction, since it withholds a merge rather than
    granting one.
    """
    if not token or comment_id is None:
        return
    receipt = RunReceipt(
        label=label,
        role=role,
        slot=slot,
        promoted=promoted,
        head_sha=head_sha,
        state="done" if result.returncode == 0 else "failed",
        # `provider` is the pool entry that actually answered, so a promoted
        # backup is attributed to itself rather than to the primary it replaced.
        model=result.provider or label,
        # The endpoint the ANSWERING entry was configured to reach, and the App
        # login this header was posted under -- together with `model` they make
        # the receipt say who reviewed, from where, as whom. A same-model
        # failover across providers (plan endpoint -> metered endpoint) is
        # invisible to the label==model check; the endpoint is what surfaces it.
        endpoint=result.endpoint or "",
        credential=result.credential,
        app=app or "",
        # Carried verbatim: `returncode` tolerates an optional tool dying, so the
        # per-channel map is the only place that failure is still visible (#108).
        channels=dict(result.channels),
        detail=result.detail or "",
        backend=backend,
    )
    base = api_url.rstrip("/")
    try:
        resp = httpx.patch(
            f"{base}/repos/{pr.repo}/issues/comments/{comment_id}",
            json={"body": _branch_header_body(label, role, receipt)},
            headers=_gh_headers(token),
            timeout=30.0,
        )
        resp.raise_for_status()
    except httpx.HTTPError as e:
        print(f"fuko: could not finalize A/B branch header for {label}: {e}", file=sys.stderr)


_BRANCH_LEDGER_FIELDS = ("findings_ledger", "coverage_ledger")
"""Per-entry flags a failover attempt inherits from the branch it rescues (#204)."""


def _ledger_owner(pool: list[ModelConfig]) -> ModelConfig | None:
    """The pool's branch entry -- the seat whose ledger configuration the pool runs.

    ``pool[0]`` whenever the pool HAS a branch: every ``_run_pool`` call site
    composes the pool as ``[entry, *_compatible_backups(entry, ...)]``, and that
    same ``entry`` is where the caller read ``slot``/``seat``/``role`` from. The
    solo call site is the exception that makes the ``role == "backup"`` check
    below load-bearing rather than defensive: it composes
    ``[*reviewers, *(backups if reviewers is empty ...)]``, so with no reviewer
    configured the pool is backups only and has no branch at all.

    ``None`` when the pool has no branch to own it -- an empty pool, or the
    degenerate solo path where no reviewer is configured at all and the pool is
    nothing but shared backups. Crowning backup #1 the flag owner for backups
    2..n there would invent a lane that does not exist, so every entry keeps its
    own flags instead.
    """
    if not pool:
        return None
    head = pool[0]
    return None if getattr(head, "role", "active") == "backup" else head


def _with_branch_ledger(entry: ModelConfig, branch: ModelConfig | None) -> ModelConfig:
    """``entry`` running under ``branch``'s ledger flags, for a failover attempt.

    The ledger is keyed per SEAT and a backup is not a seat: it carries no
    ``token_env`` of its own, posts under the identity of the branch it rescued,
    and is filtered to that branch's driver before it ever enters the pool (the
    same argument :data:`sidecar.backends.base.ENV_SEAT` already makes for the
    seat lane). Letting it additionally decide whether the round reads, verdicts
    and writes Tier 1 / Tier 2 state would make one lane's ledger behaviour
    depend on which entry happened to answer -- and would silently run a
    stateless #159 arm as stateful whenever a default-flagged backup rescued it,
    contaminating the metric the epic ships on (#204).

    Scoped to failover WITHIN one branch's pool. An escalation promotion
    (:func:`plan_escalation`) is the other case and deliberately keeps its own
    flags: it copies the backup to ``role="active"`` and starts a branch of its
    own, so it IS the seat and there is no rescued lane to inherit from.
    ``extra_instructions`` stays entry-keyed in both cases -- documented on the
    field, and steering is the answering model's business in a way that
    ownership of another seat's persistent state is not.
    """
    if branch is None or entry is branch:
        return entry
    update = {
        field: getattr(branch, field)
        for field in _BRANCH_LEDGER_FIELDS
        if getattr(entry, field) != getattr(branch, field)
    }
    if not update:
        return entry
    carried = ", ".join(f"{k}={v}" for k, v in sorted(update.items()))
    print(
        f"fuko: {entry.provider}/{entry.name}: carrying the rescued branch's ledger "
        f"configuration ({carried}) instead of its own",
        file=sys.stderr,
    )
    return entry.model_copy(update=update)


def _credential_count(backend, model: ModelConfig) -> int:
    """How many provider credentials ``model`` may be tried on under ``backend``.

    A backend that authenticates some entries without a key says so itself
    (agentic: subscription mode); otherwise it is however many keys the preset
    resolves to. A gap in the numbering raises here, before any attempt, and
    only for a preset this pool actually uses.
    """
    preset = get_preset(model.provider)
    count_of = getattr(backend, "credential_count", None)
    return count_of(preset, model) if count_of else len(resolve_credentials(preset))


def _run_pool(
    backend,
    pr: PRRef,
    knowledge: str,
    gh_env: dict[str, str],
    review: ReviewConfig,
    pool: list[ModelConfig],
    cooled: set[str],
    required: int | None,
    *,
    tools: list[str] | None = None,
    fresh_comment: bool = False,
    compare: bool = False,
    token: str | None = None,
    api_url: str | None = None,
    actor: str | None = None,
    slot: str | None = None,
    seat: str | None = None,
    role: str = "active",
) -> InvokeResult:
    """Run one review over ``pool`` with failover, normalizing the winner's output.

    Providers are tried in priority order, with those whose context window can't
    hold the job and those in circuit-breaker cooldown demoted to last resort. The
    first provider is pinned for the whole job; a throttle (429/quota/overload/
    timeout) trips its breaker and fails over, while any other error fails fast.
    An entry whose preset holds several credentials is tried once per
    credential, in order, before the next entry (:func:`expand_credentials`).
    ``tools`` overrides the configured tool list (used to drop ``describe`` in A/B
    mode), ``fresh_comment`` posts a new summary instead of updating PR-Agent's
    persistent one, and ``compare`` tags each branch's inline suggestions with a
    visible model label.

    ``token``/``api_url`` pin the GitHub identity that normalization reads/edits
    comments under; concurrent A/B branches pass their own so marking is
    author-separated. ``actor`` is that identity's user id when already known
    (from the branch header post) — required for author-scoped marking under
    App installation tokens, whose ``GET /user`` probe 403s (#66). When unset
    normalization falls back to the process token.

    ``pool[0]`` is the BRANCH entry whenever the pool has one -- a call site
    composes the pool as ``[entry, *_compatible_backups(entry, ...)]``, and it is
    the same entry the caller derived ``slot``/``seat``/``role`` from. A pool of
    bare backups has no branch and every entry keeps its own flags; see
    :func:`_ledger_owner`. ``order_pool`` may
    demote it behind a backup for context-fit or cooldown reasons, which changes
    the trial ORDER, never which entry owns the branch. The ledger flags follow
    that ownership: see :func:`_with_branch_ledger`.
    """
    tools = review.tools if tools is None else tools
    branch = _ledger_owner(pool)
    # Expanded HERE, after the branch is fixed and never at the call sites: the
    # callers' pool is what the job-budget arithmetic and `plan_escalation`
    # count, and a second credential is a second attempt for the SAME seat, not
    # a second branch.
    #
    # `origin` remembers which pool entry each attempt came from, by position:
    # two entries may be field-for-field identical, and "another credential of
    # the same entry" must not mean "the same credential of its twin".
    origin: dict[int, int] = {}
    expanded: list[ModelConfig] = []
    gap: CredentialGapError | None = None
    for position, entry in enumerate(pool):
        try:
            count = _credential_count(backend, entry)
        except CredentialGapError as e:
            # A misnumbered key on a BACKUP's provider must not take down a
            # healthy primary that never needed the backup. The branch entry's
            # own gap still raises: that seat cannot review at all. A pool of
            # bare backups has no branch (`_ledger_owner`), so there every
            # entry is a peer and only losing all of them is fatal.
            if entry is branch:
                raise
            gap = e
            print(
                f"fuko: dropping {entry.provider}/{entry.name} from the failover pool: {e}",
                file=sys.stderr,
            )
            continue
        for attempt in expand_credentials([entry], lambda _m, n=count: n):
            origin[id(attempt)] = position
            expanded.append(attempt)
    if gap is not None and not expanded:
        raise gap
    ordered = order_pool(expanded, cooled, required)

    result = InvokeResult(returncode=1, detail="no providers configured")
    attempt_started = time.monotonic()
    # A queue rather than a plain walk, because a rejected key reorders it: see
    # the `auth_failed` branch below.
    queue = list(ordered)
    attempts = 0
    model = None
    while queue:
        model = queue.pop(0)
        attempts += 1
        attempt_started = time.monotonic()
        preset = get_preset(model.provider)
        env = backend.build_env(preset, _with_branch_ledger(model, branch), knowledge, tools)
        env.update(gh_env)
        # The BRANCH's seat, not the answering entry's: per-seat review state is
        # keyed by the lane, and a promoted backup rescues its branch rather than
        # opening a lane of its own. Same rule the metrics row follows for
        # `slot`, and the reason this is set here instead of derived inside
        # `build_env` from `model.token_env` -- a backup has none.
        #
        # `seat` is the A/B branch's lane, resolved across the run by
        # `_branch_seats`. A SOLO run passes no `seat` and keeps its `slot` when
        # it has one -- better continuity, since the ledger survives the config
        # later growing into an A/B run -- and reaches the backend's
        # DEFAULT_SEAT only when it declares no `token_env` either. That is the
        # one case where "no slot" really does mean one lane: a single branch has
        # no sibling whose findings it could close.
        lane = seat or slot
        if lane:
            env[ENV_SEAT] = lane
        if fresh_comment:
            env.update(_FRESH_COMMENT_ENV)

        label = f"{model.provider}/{model.name}"
        # Named in the log only when it is not the first, so a single-key
        # deployment's log lines are unchanged. The index, never the key.
        which = f" (credential #{model.credential})" if model.credential > 1 else ""
        cooling = " (cooling — last resort)" if breaker_key(model) in cooled else ""
        print(
            f"fuko: review attempt {attempts}/{attempts + len(queue)} via {label}{which}{cooling}",
            file=sys.stderr,
        )

        # The FULL pool-entry identity (`provider/name`), not the bare provider:
        # a pool entry is provider+name, and a run receipt compares this against
        # the branch label to tell a promoted backup from the primary. A bare
        # provider never equals the label, so every successful primary run would
        # otherwise be misreported as a promotion. That is also why the
        # credential index travels in its own field rather than as a suffix here:
        # credential 2 of the branch entry is still the branch entry answering.
        # Circuit-breaker keys are `breaker_key(model)` — per credential, not
        # per model.
        # `endpoint` rides along for the same reason: attribution of the
        # ANSWERING entry, at the one place that knows which entry answered.
        # A backend that resolves its own routing (agentic: subscription auth
        # goes to the SDK default, not the preset's gateway) is asked; others
        # get the config-derived URL, which is where their traffic goes.
        endpoint_of = getattr(backend, "configured_endpoint", None)
        result = replace(
            backend.invoke(pr, env, tools),
            provider=label,
            endpoint=(
                endpoint_of(preset, model) if endpoint_of else (model.base_url or preset.base_url)
            ),
            credential=model.credential,
        )
        # A REJECTED key is not a throttle and normally fails fast -- failing
        # over would burn the pool on a one-line runner fix. The exception is a
        # rejected key with another credential OF THE SAME ENTRY still ahead: a
        # revoked or expired key 1 must not take the seat down while key 2 is
        # good. "Same entry" is the entry itself (`origin`), not its provider:
        # a subscription seat is never expanded and so never has one, and a
        # second entry on the same provider holds the same keys, not new ones.
        #
        # The sibling is pulled to the FRONT of the queue rather than reached by
        # walking: ordering can leave an available backup between two
        # credentials of one entry (a cooling sibling is demoted behind it), and
        # a rejection must not run that backup. It stays queued behind the
        # sibling, so if the sibling then THROTTLES the backup is still there
        # for the ordinary failover. Other queued attempts on the rejected key
        # are dropped -- it would only be rejected again -- but only attempts
        # that authenticate with a key: a subscription entry shares the
        # provider's breaker key and none of its credentials.
        #
        # No breaker trip: the rejection costs seconds, and a cooldown would
        # hide a dead key behind "cooling" instead of leaving it failing visibly.
        sibling = next(
            (later for later in queue if origin[id(later)] == origin[id(model)]),
            None,
        )
        if result.auth_failed and sibling is not None:
            queue = [sibling] + [
                later
                for later in queue
                if later is not sibling
                and not (
                    breaker_key(later) == breaker_key(model)
                    and _credential_count(backend, later) > 0
                )
            ]
            _record_transcript(_transcript_of(result))
            print(
                f"fuko: {label}{which} was rejected by the provider ({result.detail}); "
                f"trying the next credential",
                file=sys.stderr,
            )
            continue
        if not result.throttled:
            findings = None
            if result.returncode == 0:
                findings = _normalize(
                    backend,
                    pr,
                    model,
                    compare=compare,
                    token=token,
                    api_url=api_url,
                    actor=actor,
                    role=role,
                )
            _record_run(
                pr,
                model,
                slot=slot,
                duration_s=time.monotonic() - attempt_started,
                attempts=attempts,
                outcome="ok" if result.returncode == 0 else "failed",
                findings=findings,
                detail=result.detail or "",
                backend=getattr(model, "backend", None) or review.backend,
                endpoint=result.endpoint or "",
                costs=_costs_of(result),
                transcript=_transcript_of(result),
            )
            return result

        # This attempt gets no metrics row -- the chain bills the entry that
        # answers, and that decision is not this issue's to revisit (#258). Its
        # transcript still shipped, though, inside `invoke`'s `finally`, so index
        # it here or the blob is invisible to every reader over the corpus.
        #
        # UNCONDITIONAL, including for the last entry, whose index the exhaustion
        # branch below also passes to `_record_run`. The duplicate is free -- the
        # insert is `ON CONFLICT (key) DO NOTHING` and the blob is write-once --
        # and the rule stays one sentence: a leg is indexed as it is abandoned,
        # rather than indexed only if a later branch happens to run and succeed.
        _record_transcript(_transcript_of(result))
        _cb_trip(breaker_key(model), review.cooldown_seconds, result.detail)
        print(
            f"fuko: {label}{which} throttled ({result.detail}); breaker tripped, failing over",
            file=sys.stderr,
        )

    print("fuko: provider pool exhausted; all attempts throttled", file=sys.stderr)
    if model is not None:
        _record_run(
            pr,
            model,
            slot=slot,
            duration_s=time.monotonic() - attempt_started,
            attempts=attempts,
            outcome="throttled_out",
            findings=None,
            detail=result.detail or "",
            backend=getattr(model, "backend", None) or review.backend,
            endpoint=result.endpoint or "",
            # The LAST attempt's spend only. A pool that burned three providers
            # writes one row, so this under-reports a failover chain rather than
            # inventing a total the row's provider+model did not incur.
            costs=_costs_of(result),
            transcript=_transcript_of(result),
        )
    return result


def _backend_for(entry: ReviewModel, review: ReviewConfig):
    """Resolve the review backend for one branch entry (#99).

    Per-entry ``backend`` overrides ``[review].backend``; ``None`` inherits it. The
    name was validated at config load, so ``get_backend`` cannot raise here.
    Resolved per branch rather than once per run so a fleet may mix drivers.

    A per-entry ``tool_timeout`` or ``max_turns`` override lands on the branch's
    backend INSTANCE (constructed fresh per branch, so no cross-branch bleed):
    the whole branch — same-driver backups included — runs under the entry's
    budget, which is the honest reading of "this seat's tools cost more" and of
    "this seat paces itself" (#229). "The whole branch" is the failover pool:
    a backup that answers INSIDE this branch reviews under the rescued seat's
    numbers. An escalation promotion is the other case and keeps its own —
    :func:`plan_escalation` copies the backup to ``role="active"`` and it starts
    a branch of its own, so it is the seat and there is no rescued lane to
    inherit from. Same split :func:`_with_branch_ledger` documents for the
    ledger flags (#204/#209).
    """
    backend = get_backend(entry.backend or review.backend, review)
    if getattr(entry, "tool_timeout", None):
        backend.tool_timeout = entry.tool_timeout
    # Set unconditionally, like tool_timeout: only the agentic driver reads it
    # (the field says so), and gating on the driver here would make the knob's
    # reach a property of two files instead of one.
    if getattr(entry, "max_turns", None):
        backend.max_turns = entry.max_turns
    return backend


def _compatible_backups(
    entry: ReviewModel, backups: list[ReviewModel], review: ReviewConfig
) -> list[ReviewModel]:
    """The shared backups whose DRIVER matches ``entry``'s branch.

    A branch's whole pool runs under one backend instance (``_run_pool`` calls
    ``backend.build_env`` for every member), so a failover must never swap
    harnesses mid-round: the same rule ``plan_escalation`` already applies to
    promotions. Without this filter, an agentic branch that throttles walks
    into a pr-agent backup and dies on the driver's preset gate — a confusing
    hard error where "pool exhausted" is the honest outcome (observed live on
    fuko-pr#130 round 1, when a 600s timeout on the agentic trial failed over
    into the OpenRouter backup). Skipped backups are announced so a shrunken
    pool is visible in the job log, not a silent coverage loss.
    """
    branch_backend = entry.backend or review.backend
    kept = [b for b in backups if (b.backend or review.backend) == branch_backend]
    if len(kept) != len(backups):
        print(
            f"fuko: {entry.provider}/{entry.name}: {len(backups) - len(kept)} shared "
            f"backup(s) excluded from this branch's pool (driver != '{branch_backend}')",
            file=sys.stderr,
        )
    return kept


def _has_identity(entry: ModelConfig) -> bool:
    """Whether ``entry`` names a ``token_env`` that resolves to a non-empty token.

    A cheap, offline pre-check. :func:`_resolve_branch_identities` remains the
    authority (it also proves the tokens map to *distinct* actors, which needs
    the network); this exists so :func:`plan_escalation` can decide whether a
    promotion would destroy concurrency without making an API call per candidate.
    """
    token_env = getattr(entry, "token_env", None)
    return bool(token_env and os.environ.get(token_env, ""))


def sequential_cost_minutes(branches: int, tools: int, tool_timeout: int) -> float:
    """Worst-case wall-clock, in minutes, of running ``branches`` sequentially.

    The concurrent path costs roughly one branch's time; this is what the run
    degrades to when identity resolution fails, and it is the number that has to
    fit inside the CI job's cap.
    """
    return branches * tools * tool_timeout / 60.0


def fleet_sequential_cost_minutes(
    entries: list[ModelConfig], tools: int, review: ReviewConfig
) -> float:
    """Per-entry-aware :func:`sequential_cost_minutes` over concrete ``entries``.

    Each entry's branch is charged its OWN ``tool_timeout`` (the per-entry
    override, else ``[review].tool_timeout``) — with mixed budgets in one fleet
    (an 1800s agentic seat beside 800s pr-agent seats) a single fleet-wide
    number either overcounts every cheap branch or undercounts the expensive
    one, and both directions have bitten: overcounting refuses promotions the
    budget could hold, undercounting is the mid-run kill #106 exists to stop.
    """
    return (
        sum(tools * (getattr(e, "tool_timeout", None) or review.tool_timeout) for e in entries)
        / 60.0
    )


def plan_escalation(
    existing: list[ReviewModel],
    backups: list[ReviewModel],
    review: ReviewConfig,
    *,
    concurrent: bool,
) -> tuple[list[ReviewModel], list[str]]:
    """Return ``(backups_to_promote, reasons_skipped)`` for one escalated round.

    Escalation exists to ADD review coverage when external reviewers degrade. It
    used to promote every backup unconditionally, which could remove more than it
    added (#106):

    * **Identity.** A backup carries no ``token_env`` by design -- it posts under
      the identity of the branch it rescues. Promoting it to a branch of its own
      gives the run an identity-less branch, and concurrency is all-or-nothing, so
      :func:`_resolve_branch_identities` returns ``None`` and *every* branch
      collapses onto one token. One extra reviewer is bought by making the whole
      fleet post under a single App -- the property that makes multi-instance
      review legible. Skipping the promotion is the fail-closed choice: it
      declines the addition rather than silently degrading what already works.
    * **Budget.** Sequential cost is ``branches * len(tools) * tool_timeout``.
      Promotion adds branches the configured cap was never computed against, and
      overrunning kills the job mid-review -- a starved round that is
      indistinguishable from a clean one.

    ``existing`` is every entry that ALREADY starts a branch -- actives and
    trials both, since a trial runs its own branch exactly like an active and so
    consumes the same budget and participates in the same all-or-nothing identity
    gate.

    ``concurrent`` says whether the *unescalated* fleet can run concurrently. If
    they cannot, the run is already sequential and an identity-less promotion
    costs nothing, so the identity rule does not apply -- the budget rule still
    does.

    Promotions are considered in config order and accepted one at a time, so a
    budget that holds two of three backups promotes those two rather than
    refusing all of them.
    """
    tools = len(review.tools) or 1
    budget = review.job_budget_minutes
    promote: list[ReviewModel] = []
    reasons: list[str] = []

    # SAME-BACKEND gate (#99): a promoted backup starts its own branch, which must
    # run under the SAME driver as the branches it joins -- a backup rescued into a
    # round of pr-agent branches cannot run as an agentic branch. Eligibility is
    # therefore `identity AND same-backend`. When the existing fleet spans more than
    # one backend there is no single driver to join, so NO backup is promoted: the
    # fail-closed direction (decline the addition) rather than guess a driver.
    active_backends = {(e.backend or review.backend) for e in existing}

    for entry in backups:
        label = f"{entry.provider}/{entry.name}"
        if concurrent and not _has_identity(entry):
            reasons.append(
                f"{label}: no resolvable token_env, and promoting it would collapse "
                "the whole round to a single identity (concurrency is all-or-nothing). "
                "Give this entry its own token_env to let escalation use it"
            )
            continue
        backup_backend = entry.backend or review.backend
        # The round's backend set is the existing fleet's -- or, in a TOTAL OUTAGE
        # where no active/trial survives to start a branch (the case escalation
        # most needs to rescue), whatever earlier backups have already established
        # this round. Empty means the first promotion is free to define the
        # backend; once one is promoted the rest must match it, so a fleet made
        # entirely of promoted backups never goes mixed either. Without this an
        # empty `existing` fails `len != 1` and blocks every rescue with a
        # misleading "does not match []" reason.
        round_backends = active_backends or {(p.backend or review.backend) for p in promote}
        if round_backends and (len(round_backends) != 1 or backup_backend not in round_backends):
            reasons.append(
                f"{label}: backend {backup_backend!r} does not match the round's active "
                f"backend(s) {sorted(round_backends)}; a promoted backup must join a "
                "single shared backend"
            )
            continue
        cost = fleet_sequential_cost_minutes([*existing, *promote, entry], tools, review)
        if budget is not None and cost > budget:
            reasons.append(
                f"{label}: promoting it needs ~{cost:.0f}m sequential worst case, over "
                f"the {budget}m job budget"
            )
            continue
        promote.append(entry.model_copy(update={"role": "active", "promoted": True}))
    return promote, reasons


def _resolve_branch_identities(actives: list[ReviewModel], api_url: str) -> list[str] | None:
    """Return one distinct-identity GitHub token per branch, or ``None`` (sequential).

    Concurrent A/B mode is all-or-nothing and needs no config flag: it activates
    *iff* every active entry names a ``token_env`` whose env var resolves to a
    non-empty value **and** the tokens resolve to distinct GitHub *actors*. If any
    branch lacks ``token_env``, its env var is unset/empty, an actor lookup fails,
    or two branches resolve to the same actor, the whole run falls back to the
    sequential single-token path (``None``).

    Distinctness is by resolved actor identity (``GET /user`` id), not raw token
    value: two different tokens (e.g. two PATs for the same bot user) share one
    identity and would race on each other's comments exactly as a single token
    does, so they must not enable concurrency.
    """
    tokens: list[str] = []
    actors: list[str] = []
    for entry in actives:
        if not entry.token_env:
            return None
        value = os.environ.get(entry.token_env, "")
        if not value:
            return None
        actor = _resolve_actor(value, api_url)
        if actor is None:
            return None
        tokens.append(value)
        actors.append(actor)
    if len(set(actors)) != len(actors):
        return None
    return tokens


def _run_compare_branch(
    backend,
    pr: PRRef,
    knowledge: str,
    review: ReviewConfig,
    entry: ReviewModel,
    backups: list[ReviewModel],
    cooled: set[str],
    required: int | None,
    tools: list[str],
    api_url: str,
    token: str,
    head_sha: str = "",
    seat: str = "",
) -> tuple[str, InvokeResult]:
    """Run one A/B branch end-to-end under its own ``token`` identity.

    ``seat`` is the branch's ledger lane, resolved for the whole run by
    :func:`_branch_seats`. It is passed in rather than derived here because
    uniqueness is a property of the run, not of one entry.

    Posts the branch's model-labelled header, then its fresh summary + inline
    suggestions, with marker injection restricted to the ``actor`` identity the
    header post revealed -- repo-write tokens CAN edit a sibling's comments
    (#66), so authorship is filtered, not assumed. The branch's pool is its
    active entry followed by the shared ``backups``, so a throttled primary fails
    over instead of losing the round. Returns ``(label, result)``. Any exception
    is captured as a failed result so one branch's failure can never abort or
    corrupt a sibling running concurrently.

    The header's run receipt is finalized on every exit path, including the
    exception path -- a branch that dies is exactly the case a consumer must be
    able to see, so it is the one that can least afford to skip the write.
    """
    label = f"{entry.provider}/{entry.name}"
    slot = _slot_of(entry)
    comment_id: int | None = None
    app_login: str | None = None
    try:
        actor, comment_id, app_login = _post_branch_header(
            pr,
            token,
            api_url,
            label,
            entry.role,
            head_sha=head_sha,
            slot=slot,
            promoted=bool(getattr(entry, "promoted", False)),
            # The branch's CONFIGURED backend, not the driver instance: this is
            # written on every exit including the death path, where `backend`
            # may be None (the branch died before a driver resolved). Same value
            # as `backend.name` whenever a driver exists -- same-backend failover
            # keeps a branch's pool single-backend -- but always available and
            # never silently mis-attributed.
            backend=entry.backend or review.backend,
        )
        result = _run_pool(
            backend,
            pr,
            knowledge,
            _github_env(token),
            review,
            [entry, *_compatible_backups(entry, backups, review)],
            cooled,
            required,
            tools=tools,
            fresh_comment=True,
            compare=True,
            token=token,
            api_url=api_url,
            actor=actor,
            slot=slot,
            seat=seat,
            role=entry.role,
        )
    except Exception as e:
        print(f"fuko: A/B branch {label} failed in isolation: {e}", file=sys.stderr)
        failed = InvokeResult(returncode=1, detail=f"{label} errored: {e}")
        _finalize_branch_header(
            pr,
            token,
            api_url,
            comment_id,
            label,
            entry.role,
            head_sha=head_sha,
            slot=slot,
            result=failed,
            promoted=bool(getattr(entry, "promoted", False)),
            # The branch's CONFIGURED backend, not the driver instance: this is
            # written on every exit including the death path, where `backend`
            # may be None (the branch died before a driver resolved). Same value
            # as `backend.name` whenever a driver exists -- same-backend failover
            # keeps a branch's pool single-backend -- but always available and
            # never silently mis-attributed.
            backend=entry.backend or review.backend,
            app=app_login,
        )
        return label, failed
    _finalize_branch_header(
        pr,
        token,
        api_url,
        comment_id,
        label,
        entry.role,
        head_sha=head_sha,
        slot=slot,
        result=result,
        promoted=bool(getattr(entry, "promoted", False)),
        backend=entry.backend or review.backend,
        app=app_login,
    )
    return label, result


def _review_compare(
    pr: PRRef,
    knowledge: str,
    gh_env: dict[str, str],
    review: ReviewConfig,
    reviewers: list[ReviewModel],
    backups: list[ReviewModel],
    token: str,
    api_url: str,
    cooled: set[str],
    required: int | None,
    head_sha: str = "",
) -> InvokeResult:
    """Review ``pr`` once per reviewer (active + trial) model for an A/B comparison.

    ``reviewers`` is ``actives + trials``: both roles start a branch each run.
    Each branch carries its own :attr:`ReviewModel.role`, so a trial branch's
    header and findings are tagged non-gating while running identically.

    Two execution modes, auto-selected by :func:`_resolve_branch_identities`:

    - **Concurrent** (every branch has a distinct, resolvable ``token_env``): the
      branches run in a thread pool, one thread per branch, each posting and editing
      under its own GitHub identity. Total wall-clock is the slowest single branch,
      and author separation plus idempotent marking keep comments uncrossed.
    - **Sequential** (the default; any branch lacks a distinct token): branches run
      one after another under the shared token exactly as before, marker injection
      staying idempotent so a later branch never relabels an earlier one's
      suggestions.

    Each branch's pool is its own active entry followed by the shared ``backups``,
    so a throttled primary fails over instead of losing the round. Two branches
    whose primaries both throttle may converge on the same backup model; their
    posts stay separable by identity (concurrent) or model label (sequential).

    ``describe`` is dropped in both modes because a PR has one description the
    branches would otherwise overwrite. The overall result is green when any branch
    posted a review.
    """
    tools = [t for t in review.tools if t != "describe"]
    if "describe" in review.tools:
        print(
            "fuko: A/B compare mode — 'describe' disabled (a PR has one description)",
            file=sys.stderr,
        )
    if not tools:
        return InvokeResult(
            returncode=1,
            detail="A/B compare disables 'describe'; configure at least one non-describe tool",
        )

    # One lane per branch, resolved for the whole run so neither path has to
    # decide locally whether a name is shared -- both ways two branches can
    # collide onto one slot defeat a local guard (see `_branch_seats`).
    seats = _branch_seats(reviewers)
    identities = _resolve_branch_identities(reviewers, api_url)
    if identities is not None:
        print(
            f"fuko: A/B compare mode — running {len(reviewers)} branches concurrently "
            "under per-branch identities",
            file=sys.stderr,
        )
        with ThreadPoolExecutor(max_workers=len(reviewers)) as pool:
            futures = [
                pool.submit(
                    _run_compare_branch,
                    _backend_for(entry, review),
                    pr,
                    knowledge,
                    review,
                    entry,
                    backups,
                    cooled,
                    required,
                    tools,
                    api_url,
                    branch_token,
                    # By KEYWORD, not position: these two are adjacent strings,
                    # and swapping them would type-check, run green, and hand
                    # every branch the wrong ledger lane -- the one outcome
                    # `_branch_seats` exists to make impossible.
                    head_sha=head_sha,
                    seat=branch_seat,
                )
                for entry, branch_token, branch_seat in zip(reviewers, identities, seats)
            ]
            outcomes = [f.result() for f in futures]
    else:
        outcomes = []
        for index, entry in enumerate(reviewers):
            label = f"{entry.provider}/{entry.name}"
            slot = _slot_of(entry)
            entry_backend = _backend_for(entry, review)
            print(f"fuko: A/B branch {index + 1}/{len(reviewers)}: {label}", file=sys.stderr)
            comment_id: int | None = None
            app_login: str | None = None
            # Isolate the branch exactly as the concurrent path does, with the
            # header post INSIDE the guard: it only handles httpx/ValueError
            # itself, so any other exception would escape the loop and the
            # remaining branches would never run -- the very thing this guard
            # exists to prevent. A crash before the header posts leaves
            # `comment_id` None, which makes the finalize below a no-op; there is
            # no receipt to rewrite because none was ever created.
            try:
                actor, comment_id, app_login = _post_branch_header(
                    pr,
                    token,
                    api_url,
                    label,
                    entry.role,
                    head_sha=head_sha,
                    slot=slot,
                    promoted=bool(getattr(entry, "promoted", False)),
                    backend=entry.backend or review.backend,
                )
                result = _run_pool(
                    entry_backend,
                    pr,
                    knowledge,
                    gh_env,
                    review,
                    [entry, *_compatible_backups(entry, backups, review)],
                    cooled,
                    required,
                    tools=tools,
                    fresh_comment=True,
                    compare=True,
                    token=token,
                    api_url=api_url,
                    actor=actor,
                    slot=slot,
                    seat=seats[index],
                    role=entry.role,
                )
            except Exception as e:
                print(f"fuko: A/B branch {label} failed in isolation: {e}", file=sys.stderr)
                result = InvokeResult(returncode=1, detail=f"{label} errored: {e}")
            _finalize_branch_header(
                pr,
                token,
                api_url,
                comment_id,
                label,
                entry.role,
                head_sha=head_sha,
                slot=slot,
                result=result,
                promoted=bool(getattr(entry, "promoted", False)),
                backend=entry.backend or review.backend,
                app=app_login,
            )
            outcomes.append((label, result))

    detail = "; ".join(f"{label}: {r.detail or 'ok'}" for label, r in outcomes)
    rc = 0 if any(r.returncode == 0 for _, r in outcomes) else 1
    return InvokeResult(returncode=rc, detail=detail)


def _warn_legacy_config(review: ReviewConfig) -> None:
    """Warn when deprecated model sections are in play, or silently overridden.

    ``[[review.models]]`` is the canonical surface. When it is set alongside any
    deprecated section (``[[review.compare]]``, ``[[review.providers]]``, or an
    explicitly written ``[review.model]``), the deprecated sections are ignored
    -- say so, or the user gets a silent surprise. When only deprecated sections
    are set they keep working through :func:`sidecar.pool.resolve_models`, but
    each run nudges toward migrating. Silent when nothing deprecated was written
    (the implicit default model is not a migration candidate).
    """
    legacy = []
    if review.compare:
        legacy.append("[[review.compare]]")
    if review.providers:
        legacy.append("[[review.providers]]")
    if "model" in review.model_fields_set:
        legacy.append("[review.model]")
    if not legacy:
        return
    joined = ", ".join(legacy)
    if review.models:
        print(
            f"fuko: [[review.models]] is set — deprecated {joined} ignored",
            file=sys.stderr,
        )
    else:
        print(
            f"fuko: {joined} deprecated — migrate to [[review.models]] entries "
            'with role = "active" | "backup"',
            file=sys.stderr,
        )


def review(pr_url: str, config_path: str = DEFAULT_CONFIG_PATH) -> InvokeResult:
    """Run a full review for ``pr_url`` through the configured backend.

    The unified ``[[review.models]]`` list drives the run: with a single reviewer
    (one active, no trials) the PR is reviewed once, failing over across the
    backups on throttling; with several reviewers (``actives + trials``) the PR is
    A/B'd once per reviewer, each branch sharing the same backups (see
    :func:`_review_compare`). Trials run identically to actives but carry
    ``role = "trial"`` on their header and findings so consumers surface them
    non-gating. Deprecated sections are mapped onto the unified list by
    :func:`sidecar.pool.resolve_models`.

    Next-round escalation: when the previous round observed an external reviewer
    in a degraded state (:func:`sidecar.status.escalation_needed` over the
    persisted :mod:`sidecar.reviewer_health` rows), backups are promoted to active
    for this round -- the PR is losing outside review coverage, so the extra
    models run as their own branches instead of waiting for a throttle.

    Which backups is decided by :func:`plan_escalation`, not "all of them" (#106).
    A promotion is declined when it would collapse concurrency (a backup carries
    no ``token_env``, and the concurrency gate is all-or-nothing, so one
    identity-less branch makes the WHOLE fleet post under a single App) or when it
    would push the sequential worst case past ``[review].job_budget_minutes``. The
    computed arithmetic is logged either way, so the budget is printed rather than
    remembered. At the end of every run the current reviewer states are observed
    and persisted for the next round (:func:`_observe_reviewer_health`).
    """
    # From here, on the main thread: the branches below run on pool threads,
    # which cannot install the SIGTERM handler that takes a cancelled job's
    # harness processes down with it.
    forward_termination()
    cfg: FukoConfig = load_config(config_path)
    pr = parse_pr_url(pr_url)
    token = os.environ.get("GITHUB_TOKEN", "")
    api_url = os.environ.get("GITHUB_API_URL", _DEFAULT_API)

    knowledge = build_knowledge(pr, token, api_url, cfg.knowledge)
    gh_env = _github_env(token)

    cooled = _cb_cooldowns()
    required = _estimate_required_context(pr, token, api_url, knowledge)

    _warn_legacy_config(cfg.review)
    actives, backups, trials = partition_roles(resolve_models(cfg.review))

    if backups and escalation_needed(_rh_states(pr.repo)):
        # TRIALS COUNT. `reviewers` below is `[*actives, *trials]`, so a trial
        # starts a branch exactly like an active does: it consumes budget, and it
        # participates in the all-or-nothing identity gate. Planning against
        # `actives` alone would undercount the branches and could read the
        # execution mode off a set that is not the one that runs.
        existing = [*actives, *trials]
        # Whether the UNESCALATED fleet can run concurrently decides whether an
        # identity-less promotion costs anything; resolved before promoting so the
        # answer describes the fleet as configured, not as escalation left it.
        concurrent = len(existing) > 1 and _resolve_branch_identities(existing, api_url) is not None
        promote, skipped = plan_escalation(existing, backups, cfg.review, concurrent=concurrent)
        # Print the arithmetic either way. This budget is a function of the backup
        # count, and every time it has been carried in a human's head instead it
        # has gone stale (#106).
        tools = len(cfg.review.tools) or 1
        branches = len(existing) + len(promote)
        fleet = [*existing, *promote]
        cost = fleet_sequential_cost_minutes(fleet, tools, cfg.review)
        overrides = sorted(
            {t for e in fleet if (t := getattr(e, "tool_timeout", None)) is not None}
        )
        timeout_note = f"{cfg.review.tool_timeout}s" + (
            f" (+ per-entry {', '.join(f'{t}s' for t in overrides)})" if overrides else ""
        )
        print(
            "fuko: external reviewers degraded last round — escalation considered "
            f"{len(backups)} backup(s), promoting {len(promote)}; sequential worst "
            f"case {cost:.0f}m ({branches} branches x {tools} tools x "
            f"{timeout_note}), budget "
            f"{cfg.review.job_budget_minutes or 'unset'}",
            file=sys.stderr,
        )
        for reason in skipped:
            print(f"fuko: promotion SKIPPED — {reason}", file=sys.stderr)
        if promote:
            print(
                "fuko: promoted "
                + ", ".join(f"{m.provider}/{m.name}" for m in promote)
                + " to active for this round",
                file=sys.stderr,
            )
        actives = [*actives, *promote]
        # Only entries that were NOT promoted stay available as shared failover
        # targets; a promoted one is now running as its own branch.
        promoted_labels = {f"{m.provider}/{m.name}" for m in promote}
        backups = [m for m in backups if f"{m.provider}/{m.name}" not in promoted_labels]

    reviewers = [*actives, *trials]

    if len(reviewers) > 1:
        # No run-level backend: `_review_compare` resolves one per branch (#99), so
        # a fleet can mix drivers per `[[review.models]]` entry.
        result = _review_compare(
            pr,
            knowledge,
            gh_env,
            cfg.review,
            reviewers,
            backups,
            token,
            api_url,
            cooled,
            required,
            _head_for_receipts(pr, token, api_url),
        )
    else:
        # The single branch's own backend (its entry's override, else [review].backend).
        backend = (
            _backend_for(reviewers[0], cfg.review)
            if reviewers
            else get_backend(cfg.review.backend, cfg.review)
        )
        result = _run_pool(
            backend,
            pr,
            knowledge,
            gh_env,
            cfg.review,
            # Same driver-compatibility rule as the A/B branches: the solo
            # branch's pool runs under ONE backend instance.
            [
                *reviewers,
                *(_compatible_backups(reviewers[0], backups, cfg.review) if reviewers else backups),
            ],
            cooled,
            required,
            role=reviewers[0].role if reviewers else "active",
            slot=_slot_of(reviewers[0]) if reviewers else None,
        )

    _observe_reviewer_health(pr, token, api_url)
    return result
