"""Deterministic offline provider. No network, no keys."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from model_selector.models import Candidate, ModelOutput, TaskSpec
from model_selector.pricing import guess_latency_ms
from model_selector.providers.base import Provider
from model_selector.providers.code import CodeProvider

# Competence by mock model and task type. Used only for the offline demo.
_ERROR_RATE = {
    "mock-code": 0.35,
    "mock-decision": 0.04,
    "mock-slm": 0.10,
    "mock-slm-weak": 0.40,
    "mock-llm": 0.02,
    "mock-judge": 0.0,
    "mock-generator": 0.0,
}

_TASK_BIAS = {
    # Decision models are strong on decisions, weak on writing/extraction.
    ("mock-decision", "extraction"): 0.55,
    ("mock-decision", "summarization"): 0.70,
    ("mock-decision", "diagnosis"): 0.65,
    ("mock-decision", "writing"): 0.70,
    ("mock-decision", "yes_no"): 0.03,
    ("mock-decision", "pick_one"): 0.04,
    ("mock-decision", "rank"): 0.05,
    # SLM is the workhorse for narrow writing/extraction.
    ("mock-slm", "extraction"): 0.06,
    ("mock-slm", "summarization"): 0.08,
    ("mock-slm", "writing"): 0.08,
    ("mock-slm", "diagnosis"): 0.55,
    ("mock-slm", "yes_no"): 0.12,
    ("mock-slm", "pick_one"): 0.12,
    ("mock-slm", "rank"): 0.14,
    # Weak SLM misses the bar on most tasks.
    ("mock-slm-weak", "diagnosis"): 0.55,
    ("mock-slm-weak", "extraction"): 0.35,
    # LLM clears hard diagnosis.
    ("mock-llm", "diagnosis"): 0.04,
    ("mock-llm", "extraction"): 0.03,
    ("mock-llm", "summarization"): 0.03,
    ("mock-code", "yes_no"): 0.25,
    ("mock-code", "pick_one"): 0.30,
    ("mock-code", "rank"): 0.60,
    ("mock-code", "extraction"): 0.45,
    ("mock-code", "summarization"): 0.90,
    ("mock-code", "diagnosis"): 0.90,
}


def _step_key(task: TaskSpec) -> str:
    from model_selector.runstate import canonical_step_id

    return canonical_step_id(task.id) or task.id


def _unit(seed: str) -> float:
    digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _input_text(case_input: Any) -> str:
    if isinstance(case_input, str):
        return case_input
    return json.dumps(case_input, ensure_ascii=False, sort_keys=True)


_MOCK_ALIAS = {
    "mock-decision-legacy": "mock-decision",
    "mock-small": "mock-slm",
    "mock-small-weak": "mock-slm-weak",
    "mock-mid": "mock-slm",
    "mock-frontier": "mock-llm",
}


def _alias_candidate(candidate: Candidate) -> Candidate:
    mapped = _MOCK_ALIAS.get(candidate.model)
    if not mapped:
        return candidate
    data = candidate.to_dict()
    data["model"] = mapped
    return Candidate.from_dict(data)


class MockProvider(Provider):
    name = "mock"

    def __init__(self) -> None:
        self._code = CodeProvider()

    def complete(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        candidate = _alias_candidate(candidate)
        if candidate.tier == "code" or candidate.model == "mock-code":
            return self._code.complete(candidate, task, case_input, prompt)
        if candidate.supports_decisions or candidate.tier in {"decision"} or task.task_type in {
            "yes_no",
            "pick_one",
            "rank",
        }:
            if candidate.tier in {"decision"} or candidate.supports_decisions:
                return self.decide(candidate, task, case_input)
        return self._generate(candidate, task, case_input, prompt)

    def decide(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
    ) -> ModelOutput:
        candidate = _alias_candidate(candidate)
        gold = _gold_from_input(task, case_input)
        wrong = self._is_wrong(candidate, task, case_input)
        latency = guess_latency_ms(candidate) * (
            0.88 + 0.28 * _unit(candidate.model + _step_key(task) + _input_text(case_input))
        )
        cost = float(candidate.cost_per_request or 0.0000165)

        if task.task_type == "yes_no":
            p_yes = float(gold.get("p_yes", 0.9 if gold.get("answer") == "yes" else 0.1))
            if wrong:
                p_yes = 1.0 - p_yes
            # Occasional low-confidence case so threshold fallback is visible.
            if _unit(candidate.id + _input_text(case_input) + "conf") < 0.22:
                p_yes = 0.52 if p_yes >= 0.5 else 0.48
            answer = "yes" if p_yes >= 0.5 else "no"
            confidence = p_yes if answer == "yes" else 1.0 - p_yes
            parsed = {"answer": answer, "p_yes": round(p_yes, 4)}
            return ModelOutput(
                text=json.dumps(parsed),
                parsed=parsed,
                probabilities={"yes": round(p_yes, 4), "no": round(1.0 - p_yes, 4)},
                confidence=round(confidence, 4),
                latency_ms=round(latency, 1),
                input_tokens=180,
                output_tokens=0,
                cost_usd=cost,
                raw={"mock": True, "type": "noul"},
            )

        if task.task_type == "pick_one":
            choices = task.choices or list(gold.get("probabilities") or {"A": 1.0})
            winner = str(gold.get("choice") or (choices[0] if choices else "unknown"))
            if wrong and choices:
                winner = next((c for c in choices if c != winner), winner)
            probs = _choice_probs(choices, winner, peak=0.93 if not wrong else 0.62)
            if _unit(candidate.id + _input_text(case_input) + "low") < 0.22:
                probs = _choice_probs(choices, winner, peak=0.51)
            confidence = probs.get(winner, 0.5)
            parsed = {"choice": winner, "probabilities": probs}
            return ModelOutput(
                text=json.dumps(parsed),
                parsed=parsed,
                probabilities=probs,
                confidence=round(confidence, 4),
                latency_ms=round(latency, 1),
                input_tokens=200,
                output_tokens=0,
                cost_usd=cost,
                raw={"mock": True, "type": "choice"},
            )

        if task.task_type == "rank":
            ranking = list(gold.get("ranking") or [])
            scores = dict(gold.get("scores") or {})
            if wrong and len(ranking) >= 2:
                ranking[0], ranking[1] = ranking[1], ranking[0]
                if ranking[0] in scores and ranking[1] in scores:
                    scores[ranking[0]], scores[ranking[1]] = scores[ranking[1]], scores[ranking[0]]
            parsed = {"ranking": ranking, "scores": scores}
            return ModelOutput(
                text=json.dumps(parsed),
                parsed=parsed,
                confidence=0.88 if not wrong else 0.55,
                latency_ms=round(latency * max(1, len(ranking)) * 0.4, 1),
                input_tokens=240,
                output_tokens=0,
                cost_usd=cost,
                raw={"mock": True, "type": "score"},
            )

        return self._generate(candidate, task, case_input, task.prompt or task.question)

    def _generate(
        self,
        candidate: Candidate,
        task: TaskSpec,
        case_input: Any,
        prompt: str,
    ) -> ModelOutput:
        reasoned = _mock_reasoning(prompt)
        if reasoned is not None:
            return ModelOutput(text=json.dumps(reasoned), parsed=reasoned, cost_usd=0.0, cost_reported=True)
        gold = _gold_from_input(task, case_input)
        wrong = self._is_wrong(candidate, task, case_input)
        latency = guess_latency_ms(candidate) * (
            0.88 + 0.28 * _unit(candidate.model + _step_key(task) + _input_text(case_input) + "lat")
        )
        cost = float(candidate.cost_per_request or 0.0003)

        if task.task_type == "extraction":
            fields = dict(gold.get("fields") or gold or {})
            if wrong and fields:
                key = next(iter(fields))
                fields[key] = "UNKNOWN"
            text = json.dumps(fields)
            parsed = fields
        elif task.task_type in {"summarization", "writing"}:
            text = str(gold.get("text") or gold.get("summary") or gold)
            if wrong:
                text = "Unable to produce a complete summary from the given notes."
            parsed = {"text": text}
        elif task.task_type == "diagnosis":
            text = str(gold.get("diagnosis") or gold.get("text") or gold)
            if wrong:
                text = "The failure is intermittent and the cause is unclear."
            parsed = {"diagnosis": text}
        elif task.task_type == "yes_no":
            return self.decide(candidate, task, case_input)
        elif task.task_type == "pick_one":
            return self.decide(candidate, task, case_input)
        elif task.task_type == "rank":
            return self.decide(candidate, task, case_input)
        else:
            text = str(gold)
            parsed = gold

        return ModelOutput(
            text=text if isinstance(text, str) else json.dumps(text),
            parsed=parsed,
            confidence=0.86 if not wrong else 0.42,
            latency_ms=round(latency, 1),
            input_tokens=320,
            output_tokens=90,
            cost_usd=cost,
            raw={"mock": True},
        )

    def _is_wrong(self, candidate: Candidate, task: TaskSpec, case_input: Any) -> bool:
        rate = _TASK_BIAS.get((candidate.model, task.task_type), _ERROR_RATE.get(candidate.model, 0.15))
        draw = _unit(f"{candidate.model}|{_step_key(task)}|{_input_text(case_input)}")
        return draw < rate


def _choice_probs(choices: list[str], winner: str, peak: float) -> dict[str, float]:
    if not choices:
        return {winner: peak}
    rest = [c for c in choices if c != winner]
    leftover = max(0.0, 1.0 - peak)
    share = leftover / len(rest) if rest else 0.0
    probs = {c: round(share, 4) for c in rest}
    probs[winner] = round(peak, 4)
    # Fix rounding so the map sums to 1.
    drift = round(1.0 - sum(probs.values()), 4)
    probs[winner] = round(probs[winner] + drift, 4)
    return probs


def _mock_cases(steps: list, step_id: str) -> list[dict]:
    row = next((item for item in steps if isinstance(item, dict) and str(item.get("id")) == step_id), {})
    labels = row.get("labels") or []
    keys = row.get("json_keys") or []
    cases = []
    for index in range(1, 21):
        if labels:
            expected = labels[index % len(labels)]
        elif keys:
            expected = {key: f"{key}-{index}" for key in keys}
        elif row.get("output") == "text":
            expected = f"A short free-text answer for case {index}."
        else:
            expected = "yes" if index % 2 else "no"
        cases.append({"input": f"Example request {index} for {step_id}", "expected": expected})
    return cases


def _mock_reasoning(prompt: str) -> dict[str, Any] | None:
    """Free stand-in answers for reasoning prompts. Not a real plan."""
    text = prompt or ""
    if text.startswith("Draft the agent flow"):
        ids = []
        for token in ("choose-lane", "choose_lane", "needs-review", "needs_review", "extract-parcel", "extract_parcel"):
            if token in text and token.replace("_", "-") not in {item.replace("_", "-") for item in ids}:
                ids.append(token.replace("_", "-"))
        if not ids:
            ids = ["step"]
        steps = []
        for index, step_id in enumerate(ids):
            steps.append(
                {
                    "id": step_id,
                    "purpose": f"Handle {step_id}.",
                    "task_type": "pick_one" if "lane" in step_id else "yes_no" if "review" in step_id else "extraction",
                    "from_steps": [step_id],
                    "feeds": [ids[index + 1]] if index + 1 < len(ids) else [],
                    "confidence": 0.7,
                }
            )
        return {"steps": steps, "links": [], "mismatches": []}
    if text.startswith("You help an engineer choose"):
        model, provider = _catalog_pick(text)
        candidate = {
            "model": model,
            "provider": provider,
            "why": "Offline test output. This mock candidate is only for a free test run.",
        }
        if "these product steps" in text and "Steps: " in text:
            raw = text.split("Steps: ", 1)[1].split("\nCatalog:", 1)[0]
            try:
                steps = json.loads(raw)
            except json.JSONDecodeError:
                steps = []
            ids = [str(row.get("id")) for row in steps if isinstance(row, dict) and row.get("id")]
            return {
                "steps": [
                    {
                        "id": step_id,
                        "candidates": [candidate],
                        "cases": _mock_cases(steps, step_id),
                    }
                    for step_id in ids
                ]
            }
        return {"candidates": [candidate]}
    if text.startswith("You analyse why"):
        return {
            "likely_cause": "model",
            "explanation": "Offline test output. The mock reasoner did not call a paid model.",
            "candidates": [
                {
                    "model": _catalog_pick(text)[0],
                    "provider": _catalog_pick(text)[1],
                    "why": "Offline test output. This mock candidate is only for a free test run.",
                }
            ],
        }
    return None


def _catalog_pick(prompt: str) -> tuple[str, str]:
    marker = "Catalog: "
    if marker not in prompt:
        return "mock-small", "mock"
    raw = prompt.split(marker, 1)[1].strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return "mock-small", "mock"
    rows = data if isinstance(data, list) else data.get("models") or data.get("catalog") or []
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and (row.get("model") or row.get("id")):
                model = str(row.get("model") or row.get("id"))
                provider = str(row.get("provider") or "openrouter")
                if provider not in {"code", ""} and model != "code":
                    return model, provider
    return "mock-small", "mock"


def _gold_from_input(task: TaskSpec, case_input: Any) -> dict[str, Any]:
    """Infer a plausible answer from the input shape only.

    The mock never reads EvalCase.expected and does not branch on domain words.
    """
    text = _input_text(case_input)
    lower = text.lower()
    data = case_input if isinstance(case_input, dict) else {}

    if task.task_type == "yes_no":
        explicit = _explicit_yes_no(data)
        if explicit is not None:
            return {"answer": "yes" if explicit else "no", "p_yes": 0.9 if explicit else 0.1}
        return {"answer": "yes", "p_yes": 0.8}

    if task.task_type == "pick_one":
        choices = list(task.choices or [])
        named = [choice for choice in choices if choice.lower().replace("_", " ") in lower.replace("_", " ")]
        if named:
            pick = named[0]
        elif choices:
            pick = choices[0]
        else:
            pick = "unknown"
        return {"choice": pick}

    if task.task_type == "rank":
        options = _rank_options(data)
        query = str(data.get("query") or data.get("text") or data.get("message") or text).lower()
        scored = []
        for opt in options:
            label = opt if isinstance(opt, str) else str(opt.get("id") or opt.get("title") or opt)
            blob = label.lower() if isinstance(opt, str) else json.dumps(opt).lower()
            score = 0.2
            for token in re.findall(r"[a-z0-9]+", query):
                if len(token) > 3 and token in blob:
                    score += 0.5
            scored.append((label, min(score, 2.0)))
        scored.sort(key=lambda x: x[1], reverse=True)
        ranked = [{"id": s[0], "score": round(s[1], 2)} for s in scored]
        return {
            "ranking": [s[0] for s in scored],
            "ranked": ranked,
            "scores": {s[0]: round(s[1], 2) for s in scored},
        }

    if task.task_type == "extraction":
        fields = {}
        for field in task.fields or list(data):
            value = data.get(field)
            fields[field] = str(value) if value not in (None, "") else "unknown"
        return {"fields": fields}

    if task.task_type in {"summarization", "writing"}:
        for key in ("summary", "reason", "reply", "text", "rule_reason", "diagnosis"):
            if data.get(key):
                text_out = str(data.get(key))
                return {"text": text_out, "summary": text_out}
        text_out = "Summary of the supplied input."
        return {"text": text_out, "summary": text_out}

    if task.task_type == "diagnosis":
        if data.get("diagnosis"):
            diagnosis = str(data.get("diagnosis"))
        elif data.get("error_text"):
            diagnosis = str(data.get("error_text"))
        else:
            diagnosis = "No diagnosis field was present on the input."
        return {"diagnosis": diagnosis, "text": diagnosis}

    return {"text": text}


def _explicit_yes_no(data: dict[str, Any]) -> bool | None:
    for key in ("answer", "allowed", "approved", "ok"):
        if key not in data:
            continue
        value = data.get(key)
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"yes", "true", "y"}:
            return True
        if text in {"no", "false", "n"}:
            return False
    return None


def _rank_options(data: dict[str, Any]) -> list[Any]:
    options = (
        data.get("options")
        or data.get("playbooks")
        or data.get("candidates")
        or data.get("items")
        or data.get("choices")
        or []
    )
    if isinstance(options, str):
        try:
            options = json.loads(options)
        except json.JSONDecodeError:
            options = []
    if options:
        return list(options) if isinstance(options, list) else []
    for value in data.values():
        parsed = value
        if isinstance(value, str) and value.strip().startswith("["):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = None
        if isinstance(parsed, list) and parsed:
            return parsed
    return []
