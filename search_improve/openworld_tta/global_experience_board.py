"""One Experience Card format for local and global OpenMLE-TTA memory.

The board deliberately owns only a tiny provenance envelope. ``card`` is the
same LLM-generated object in both the local and global boards: its textual
content and extension fields are not forced into a domain-specific schema.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.request import Request, urlopen

try:  # Linux workers use an advisory lock; tests remain portable.
    import fcntl
except ImportError:  # pragma: no cover - Windows only
    fcntl = None  # type: ignore[assignment]


SCHEMA_VERSION = "openmle.experience_card_envelope.v1"
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:-]+")


def _compact(value: Any, limit: int) -> str:
    text = " ".join(str(value or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tokens(value: Any) -> set[str]:
    return {item.lower() for item in _TOKEN_RE.findall(str(value)) if len(item) > 1}


def _number(value: Any) -> float | None:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


@dataclass(frozen=True)
class RetrievedExperience:
    card_id: str
    score: float
    source: str
    card: Mapping[str, Any]


@dataclass(frozen=True)
class ExperienceRetrieval:
    selected: tuple[RetrievedExperience, ...]
    candidate_count: int
    selector: str
    fallback_reason: str | None = None

    def prompt_context(self, *, max_chars: int = 6000) -> str:
        if not self.selected:
            return ""
        parts = [
            "Retrieved Experience Cards from the Global Experience Board",
            "They are fallible prior experience. They never override causal cutoffs, frozen forecasts, or executable-policy gates.",
        ]
        used = sum(len(part) for part in parts)
        for rank, item in enumerate(self.selected, start=1):
            envelope = item.card
            payload = envelope.get("card") if isinstance(envelope.get("card"), Mapping) else envelope
            text = "\n".join([
                f"[{rank}] card_id={item.card_id}; relevance={item.score:.3f}; selector={item.source}",
                f"- source_task={envelope.get('task_id')}; available_after_cutoff={envelope.get('available_after_cutoff')}",
                f"- experience_card={_compact(json.dumps(payload, ensure_ascii=False, sort_keys=True), 1800)}",
            ])
            if used + len(text) > max_chars:
                break
            parts.append(text)
            used += len(text)
        return "\n\n".join(parts)

    def audit_payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "selector": self.selector,
            "candidate_count": self.candidate_count,
            "fallback_reason": self.fallback_reason,
            "selected": [
                {"card_id": item.card_id, "score": item.score, "source": item.source}
                for item in self.selected
            ],
        }


class GlobalExperienceBoard:
    """Append-only JSONL storage for the shared Experience Card envelope.

    Instantiate this class for a local or global board. The storage format is
    identical; admission to the global board is decided before ``append``.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def _locked_file(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        return handle

    @staticmethod
    def _unlock(handle: Any) -> None:
        if fcntl is not None:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()

    def cards(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        handle = self._locked_file()
        try:
            handle.seek(0)
            result: list[dict[str, Any]] = []
            seen: set[str] = set()
            for raw in handle:
                try:
                    item = json.loads(raw)
                except json.JSONDecodeError:
                    continue  # A partial final line never invalidates earlier cards.
                card_id = str(item.get("card_id") or "")
                if item.get("schema_version") == SCHEMA_VERSION and card_id and card_id not in seen:
                    seen.add(card_id)
                    result.append(item)
            return result
        finally:
            self._unlock(handle)

    @staticmethod
    def make_card(
        request: Mapping[str, Any], card: Mapping[str, Any], *, share_globally: bool,
        source_run_id: str | None = None,
    ) -> dict[str, Any]:
        """Wrap an arbitrary generated card without constraining its content."""
        event = dict(request.get("event") or {})
        payload = {
            "schema_version": SCHEMA_VERSION,
            "task_id": str(request.get("task_id") or ""),
            "event_id": event.get("event_id"),
            "available_after_cutoff": event.get("cutoff_clock"),
            "source_run_id": source_run_id,
            "sharing_decision": "shareable" if share_globally else "local_only",
            "card": dict(card),
        }
        stable = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return {"card_id": hashlib.sha256(stable.encode("utf-8")).hexdigest()[:24], **payload}

    @staticmethod
    def _eligible(card: Mapping[str, Any], request: Mapping[str, Any]) -> bool:
        if card.get("schema_version") != SCHEMA_VERSION:
            return False
        # Same-task memory has an ordered causal clock. Do not expose a card
        # from a later event during replay/resume of an earlier one.
        if str(card.get("task_id") or "") != str(request.get("task_id") or ""):
            return True
        cutoff = card.get("available_after_cutoff")
        current = dict(request.get("event") or {}).get("cutoff_clock")
        if cutoff is None or current is None:
            return True
        try:
            return int(cutoff) <= int(current)
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _lexical_score(card: Mapping[str, Any], request: Mapping[str, Any]) -> float:
        query = _tokens(json.dumps({
            "task_id": request.get("task_id"),
            "temporal_prior": request.get("temporal_prior_snapshot"),
            "external_context": request.get("external_context") or dict(request.get("adaptation_context") or {}).get("external_context"),
            "candidate_policies": dict(request.get("openmle_search") or {}).get("executable_policy_candidates"),
        }, ensure_ascii=False, sort_keys=True))
        document = _tokens(json.dumps({
            "task_id": card.get("task_id"), "experience_card": card.get("card"),
        }, ensure_ascii=False, sort_keys=True))
        overlap = len(query.intersection(document)) / max(1, len(query))
        task_bonus = 0.35 if str(card.get("task_id")) == str(request.get("task_id")) else 0.0
        return task_bonus + overlap

    @staticmethod
    def _system_one_scores(
        query: Mapping[str, Any], candidates: Sequence[dict[str, Any]], *, endpoint: str,
        model: str, api_key: str, timeout_seconds: float, provider_name: str,
    ) -> dict[str, float]:
        """Ask a System One-compatible selector to score candidate cards."""
        cards = [
            {"id": card["card_id"], "task_id": card.get("task_id"), "experience_card": card.get("card")}
            for card in candidates
        ]
        questions = {
            f"card_{index}": {
                "type": "noul",
                "instructions": (
                    f"Would Experience Card {card['card_id']} materially help choose or constrain an executable "
                    "policy for the current TTA stage? Judge relevance only; never treat it as current-stage proof."
                ),
            }
            for index, card in enumerate(candidates)
        }
        body = json.dumps({
            "model": model,
            "state": {"current_tta_stage": dict(query), "experience_cards": cards},
            "questions": questions,
        }, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        raw = urlopen(Request(endpoint, data=body, headers=headers), timeout=timeout_seconds).read().decode("utf-8")
        answers = dict(json.loads(raw).get("answers") or {})
        result: dict[str, float] = {}
        for index, card in enumerate(candidates):
            value = _number(dict(answers.get(f"card_{index}") or {}).get("noul"))
            if value is not None:
                result[str(card["card_id"])] = max(0.0, min(1.0, value))
        if not result:
            raise RuntimeError(f"{provider_name} returned no usable noul answers")
        return result

    @staticmethod
    def _kev_scores(query: Mapping[str, Any], candidates: Sequence[dict[str, Any]]) -> dict[str, float]:
        """Score cards through the legacy locally served Kev HTTP endpoint.

        Kev implements the same ``POST /v1/systemone`` request/response shape
        as Jev. It is the default selector: no cloud key is needed and a
        stopped local service falls back to lexical retrieval in ``retrieve``.
        """
        base_url = os.environ.get("KEV_BASE_URL", "http://127.0.0.1:8008").rstrip("/")
        endpoint = base_url if base_url.endswith("/v1/systemone") else f"{base_url}/v1/systemone"
        return GlobalExperienceBoard._system_one_scores(
            query, candidates, endpoint=endpoint, model=os.environ.get("KEV_MODEL", "kev-latest"),
            api_key=os.environ.get("KEV_API_KEY", "").strip(),
            timeout_seconds=float(os.environ.get("KEV_TIMEOUT_SECONDS", "20")), provider_name="Kev",
        )

    @staticmethod
    def _local_kev_scores(query: Mapping[str, Any], candidates: Sequence[dict[str, Any]], *, pairwise_context: bool = False) -> dict[str, float]:
        """Score cards with local Kev weights, without a listening HTTP service.

        A dedicated worker owns the Qwen base, Kev LoRA, and pointer head for
        precisely one TTA stage.  This keeps the main process free of Kev's
        CUDA/Transformers requirements and removes port, proxy, and service
        liveness from the causal retrieval path.
        """
        root = Path(__file__).resolve().parents[2]
        worker = root / "openmle_tta" / "run_local_kev_retriever.py"
        default_python = root / ".kev-worker-venv" / "bin" / "python"
        python = os.environ.get("KEV_LOCAL_PYTHON", str(default_python)).strip()
        if not Path(python).is_file():
            raise RuntimeError(
                "local Kev environment is unavailable; set KEV_LOCAL_PYTHON to its interpreter "
                f"(default expected {default_python})"
            )
        if not worker.is_file():
            raise RuntimeError(f"local Kev worker is missing: {worker}")
        timeout_seconds = int(os.environ.get("KEV_LOCAL_TIMEOUT_SECONDS", "600"))
        payload = {"query": dict(query), "candidates": [dict(card) for card in candidates], "pairwise_context": pairwise_context}
        with tempfile.TemporaryDirectory(prefix="openmle-tta-kev-") as scratch:
            scratch_path = Path(scratch)
            input_path, output_path = scratch_path / "request.json", scratch_path / "scores.json"
            input_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            worker_env = dict(os.environ)
            # The forecasting process may deliberately hide CUDA; the isolated
            # KEV worker can be assigned its own physical GPU independently.
            if "KEV_CUDA_VISIBLE_DEVICES" in worker_env:
                worker_env["CUDA_VISIBLE_DEVICES"] = worker_env["KEV_CUDA_VISIBLE_DEVICES"]
            completed = subprocess.run(
                [python, str(worker), "--input", str(input_path), "--output", str(output_path)],
                cwd=root, capture_output=True, text=True, timeout=timeout_seconds, check=False,
                env=worker_env,
            )
            if completed.returncode or not output_path.is_file():
                detail = (completed.stderr or completed.stdout)[-1600:]
                raise RuntimeError("local Kev worker failed: " + detail)
            try:
                result = json.loads(output_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                raise RuntimeError("local Kev worker wrote invalid JSON") from exc
        raw_scores = result.get("scores") if isinstance(result, Mapping) else None
        if not isinstance(raw_scores, Mapping):
            raise RuntimeError("local Kev worker returned no scores")
        scores: dict[str, float] = {}
        for card in candidates:
            card_id = str(card["card_id"])
            score = _number(raw_scores.get(card_id))
            if score is not None:
                scores[card_id] = max(0.0, min(1.0, score))
        if not scores:
            raise RuntimeError("local Kev worker returned no usable scores")
        return scores

    @staticmethod
    def _jev_scores(query: Mapping[str, Any], candidates: Sequence[dict[str, Any]]) -> dict[str, float]:
        """Optional compatibility path for an explicitly requested hosted Jev."""
        key = os.environ.get("TYPESAFE_API_KEY", "").strip()
        if not key:
            raise RuntimeError("TYPESAFE_API_KEY is not set")
        base_url = os.environ.get("JEV_BASE_URL", "https://api.typesafe.ai").rstrip("/")
        endpoint = base_url if base_url.endswith("/v1/systemone") else f"{base_url}/v1/systemone"
        return GlobalExperienceBoard._system_one_scores(
            query, candidates, endpoint=endpoint, model=os.environ.get("JEV_MODEL", "jev-latest"), api_key=key,
            timeout_seconds=float(os.environ.get("JEV_TIMEOUT_SECONDS", "20")), provider_name="Jev",
        )

    def retrieve(
        self, request: Mapping[str, Any], *, candidate_pool: int = 32, max_cards: int = 4,
        min_relevance: float = 0.50, use_retrieval_model: bool = True,
    ) -> ExperienceRetrieval:
        eligible = [card for card in self.cards() if self._eligible(card, request)]
        candidates = sorted(eligible, key=lambda card: (-self._lexical_score(card, request), str(card["card_id"])))
        candidates = candidates[:max(1, int(candidate_pool))]
        if not candidates:
            return ExperienceRetrieval((), 0, "none")
        fallback_reason: str | None = None
        if not use_retrieval_model:
            scores = {str(card["card_id"]): self._lexical_score(card, request) for card in candidates}
            selector = "lexical"
        else:
            try:
                selector_kind = os.environ.get("OPENMLE_TTA_RETRIEVAL_MODEL", "kev_local").strip().lower()
                if selector_kind == "kev_local":
                    scores = self._local_kev_scores(request, candidates)
                elif selector_kind == "kev_http":
                    scores = self._kev_scores(request, candidates)
                elif selector_kind == "jev":
                    scores = self._jev_scores(request, candidates)
                else:
                    raise ValueError("OPENMLE_TTA_RETRIEVAL_MODEL must be 'kev_local', 'kev_http', or 'jev'")
                selector = selector_kind
            except Exception as exc:
                scores = {str(card["card_id"]): self._lexical_score(card, request) for card in candidates}
                selector, fallback_reason = "lexical_fallback", _compact(str(exc), 240)
        selected = [
            RetrievedExperience(str(card["card_id"]), float(scores.get(str(card["card_id"]), 0.0)), selector, card)
            for card in candidates
            if float(scores.get(str(card["card_id"]), 0.0)) >= float(min_relevance)
        ]
        selected.sort(key=lambda item: (-item.score, item.card_id))
        return ExperienceRetrieval(tuple(selected[:max(1, int(max_cards))]), len(candidates), selector, fallback_reason)

    def append(self, card: Mapping[str, Any]) -> bool:
        card_id = str(card.get("card_id") or "")
        if not card_id or card.get("schema_version") != SCHEMA_VERSION or not isinstance(card.get("card"), Mapping):
            raise ValueError("invalid Experience Card envelope")
        handle = self._locked_file()
        try:
            handle.seek(0)
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    existing = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if existing.get("card_id") == card_id:
                    return False
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(dict(card), ensure_ascii=False, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            return True
        finally:
            self._unlock(handle)


# A local board intentionally uses the same storage and card format.
LocalExperienceBoard = GlobalExperienceBoard
