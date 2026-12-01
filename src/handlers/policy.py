"""Deterministic branching policy for bounded RAG attempts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from models.domain import (
    AttemptOutcome,
    AttributedFaithfulness,
    CompletenessStatus,
    EvidenceRef,
    FaithfulnessStatus,
    RagFailure,
    RagState,
    RequirementEvaluation,
    RequirementStatus,
    ResultStatus,
    RetrievalStrategy,
    RetryDecision,
    RetryHypothesis,
    VerifiedAnswer,
)
from services.evaluation import EvaluationResult
from services.understanding import drift_reaches_threshold, query_drift_score
from utils.settings import PolicyConfig, RetrievalConfig

_UNSUPPORTED = frozenset(
    {FaithfulnessStatus.UNSUPPORTED_CLAIMS, FaithfulnessStatus.CONTRADICTED_CLAIMS}
)
# The evidence lacks what the question asks for, so a repair can't supply it.
_UNREPAIRABLE_COMPLETENESS = frozenset(
    {CompletenessStatus.MISSING_RETRIEVAL_EVIDENCE, CompletenessStatus.QUESTION_NOT_ANSWERABLE}
)
_WORD = re.compile(r"\w+")
_PREFERENCES: Mapping[RetryHypothesis, tuple[RetrievalStrategy, ...]] = {
    RetryHypothesis.CONTEXT_CONTAMINATION: (RetrievalStrategy.CONTEXT_ISOLATION,),
    RetryHypothesis.QUERY_DRIFT: (
        RetrievalStrategy.QUERY_RECOVERY,
        RetrievalStrategy.RECALL_EXPANSION,
    ),
    RetryHypothesis.NOT_ANSWERABLE: (RetrievalStrategy.RECALL_EXPANSION,),
    RetryHypothesis.LOW_RECALL: (
        RetrievalStrategy.RECALL_EXPANSION,
        RetrievalStrategy.QUERY_RECOVERY,
    ),
    RetryHypothesis.GENERATION_ONLY: (RetrievalStrategy.CONTEXT_ISOLATION,),
    RetryHypothesis.UNCLASSIFIED: (
        RetrievalStrategy.RECALL_EXPANSION,
        RetrievalStrategy.QUERY_RECOVERY,
        RetrievalStrategy.CONTEXT_ISOLATION,
    ),
}
_COMPLETENESS_FAILURES: Mapping[CompletenessStatus, RagFailure] = {
    CompletenessStatus.MISSING_ANSWER_CONTENT: RagFailure.GENERATION_OMISSION,
    CompletenessStatus.MISSING_RETRIEVAL_EVIDENCE: RagFailure.LOW_RECALL,
    CompletenessStatus.QUESTION_NOT_ANSWERABLE: RagFailure.INSUFFICIENT_CORPUS,
}
_HYPOTHESIS_FAILURES: Mapping[RetryHypothesis, RagFailure] = {
    RetryHypothesis.CONTEXT_CONTAMINATION: RagFailure.CONTEXT_CONTAMINATION,
    RetryHypothesis.QUERY_DRIFT: RagFailure.QUERY_DRIFT,
    RetryHypothesis.LOW_RECALL: RagFailure.LOW_RECALL,
}


@dataclass(frozen=True, slots=True)
class TerminalResult:
    status: ResultStatus
    answer: str
    verified_chunk_ids: tuple[str, ...]
    unanswered_requirements: tuple[str, ...]
    strategy: RetrievalStrategy | None
    generation_repaired: bool
    evidence_refs: dict[str, EvidenceRef] = field(default_factory=dict)
    degraded: bool = False


class DecisionPolicy:
    """Own every workflow branch; model outputs remain diagnostic data."""

    def __init__(self, *, policy: PolicyConfig, retrieval: RetrievalConfig) -> None:
        self._policy = policy
        self._retrieval = retrieval

    @staticmethod
    def passed(evaluation: EvaluationResult) -> bool:
        return evaluation.faithfulness.passed and evaluation.completeness.passed

    def can_repair(self, state: RagState, evaluation: EvaluationResult) -> bool:
        """Repair answers the evidence can fix: omitted content, or claims to remove or correct.

        Removing unsupported claims only helps an answer that is otherwise complete. When the
        evidence lacks a requirement, or the question isn't answerable from it, a later strategy
        needs the single repair more, even if correcting evidence exists.
        """

        faithfulness = evaluation.faithfulness
        completeness = evaluation.completeness
        return (
            state.generation_repairs_used < self._policy.max_generation_repairs
            and (
                completeness.failure_type is CompletenessStatus.MISSING_ANSWER_CONTENT
                or faithfulness.correcting_evidence_available
                or (
                    faithfulness.failure_type in _UNSUPPORTED
                    and completeness.failure_type is CompletenessStatus.COMPLETE
                )
            )
            and completeness.failure_type not in _UNREPAIRABLE_COMPLETENESS
            and faithfulness.failure_type is not FaithfulnessStatus.NO_SUPPORTED_MATERIAL_CLAIMS
        )

    def decide_next(
        self,
        state: RagState,
        evaluation: EvaluationResult | AttemptOutcome,
        *,
        conversation_facts_used: bool,
        evidence_available: bool,
    ) -> RetryDecision:
        drift = query_drift_score(state.query.literal_question, state.query.canonical_question)
        drift_high = drift_reaches_threshold(drift, self._retrieval.query_drift_threshold)
        if isinstance(evaluation, EvaluationResult):
            hypothesis = _classify(
                evaluation,
                drift_high=drift_high,
                conversation_facts_used=conversation_facts_used,
                evidence_available=evidence_available,
            )
        elif evaluation is AttemptOutcome.EMPTY_EVIDENCE:
            # The classification the synthesized no-evidence verdict received before verification.
            hypothesis = RetryHypothesis.QUERY_DRIFT if drift_high else RetryHypothesis.LOW_RECALL
        else:
            hypothesis = RetryHypothesis.UNCLASSIFIED
        strategy = self._next_strategy(state, hypothesis)
        return RetryDecision(
            hypothesis=hypothesis,
            next_strategy=strategy,
            drift_score=drift,
            reason=_reason(hypothesis, strategy),
        )

    def next_after_unavailable(
        self, state: RagState, hypothesis: RetryHypothesis
    ) -> RetrievalStrategy | None:
        """Pick the next strategy for the same hypothesis when the chosen one couldn't run.

        The skipped strategy is already in ``attempted_strategies``, so it counts toward
        ``max_strategies`` and isn't chosen again.
        """

        return self._next_strategy(state, hypothesis)

    def _next_strategy(
        self,
        state: RagState,
        hypothesis: RetryHypothesis,
    ) -> RetrievalStrategy | None:
        if len(state.attempted_strategies) >= self._policy.max_strategies:
            return None
        attempted = set(state.attempted_strategies)
        facts_present = bool(state.query.relevant_conversation_context)
        for strategy in _PREFERENCES[hypothesis]:
            if strategy in attempted:
                continue
            if strategy is RetrievalStrategy.CONTEXT_ISOLATION and not facts_present:
                continue
            return strategy
        return None

    @staticmethod
    def failures(
        evaluation: EvaluationResult | AttemptOutcome,
        *,
        decision: RetryDecision | None,
        passed: bool,
    ) -> tuple[RagFailure, ...]:
        if passed:
            return ()
        if isinstance(evaluation, AttemptOutcome):
            if evaluation is not AttemptOutcome.EMPTY_EVIDENCE:
                return ()
            inferred = _decision_failure(decision)
            return tuple(dict.fromkeys((RagFailure.LOW_RECALL, *((inferred,) if inferred else ()))))
        unsupported = evaluation.faithfulness.failure_type in _UNSUPPORTED
        candidates = (
            _COMPLETENESS_FAILURES.get(evaluation.completeness.failure_type),
            RagFailure.GENERATION_HALLUCINATION if unsupported else None,
            _decision_failure(decision),
        )
        return tuple(dict.fromkeys(item for item in candidates if item is not None))

    @staticmethod
    def preserve_best(
        state: RagState,
        *,
        answer: str,
        evaluation: EvaluationResult,
        strategy: RetrievalStrategy,
        repaired: bool,
        evidence_refs: dict[str, EvidenceRef],
    ) -> None:
        faithfulness = evaluation.faithfulness
        requirements = evaluation.completeness.requirements
        if not faithfulness.passed or not faithfulness.verified_sources:
            return
        if isinstance(faithfulness, AttributedFaithfulness) and (
            any(
                not item.requirement.strip()
                or (item.status is RequirementStatus.ANSWERED and not item.available_in_context)
                for item in requirements
            )
            or not any(item.status is RequirementStatus.MISSING for item in requirements)
        ):
            return
        answered = sum(item.status is RequirementStatus.ANSWERED for item in requirements)
        if answered == 0:
            return
        candidate = VerifiedAnswer(
            answer=answer,
            verified_chunk_ids=faithfulness.verified_sources,
            unanswered_requirements=_unanswered(state, requirements),
            strategy=strategy,
            generation_repaired=repaired,
            answered_requirements=answered,
            missing_requirements=sum(
                item.status is RequirementStatus.MISSING for item in requirements
            ),
            evidence_refs=evidence_refs,
        )
        best = state.best_verified_answer
        if best is None or _outranks(candidate, best):
            state.best_verified_answer = candidate


def _outranks(candidate: VerifiedAnswer, best: VerifiedAnswer) -> bool:
    """More answered requirements wins; on a tie, fewer unanswered requirements wins."""

    if candidate.answered_requirements != best.answered_requirements:
        return candidate.answered_requirements > best.answered_requirements
    return candidate.missing_requirements < best.missing_requirements


def _classify(
    evaluation: EvaluationResult,
    *,
    drift_high: bool,
    conversation_facts_used: bool,
    evidence_available: bool,
) -> RetryHypothesis:
    faithfulness = evaluation.faithfulness.failure_type
    completeness = evaluation.completeness
    unsupported = faithfulness in _UNSUPPORTED
    unavailable_missing = _has_unavailable_missing(completeness.requirements)
    no_material = faithfulness is FaithfulnessStatus.NO_SUPPORTED_MATERIAL_CLAIMS
    if conversation_facts_used and unsupported:
        return RetryHypothesis.CONTEXT_CONTAMINATION
    if (
        drift_high
        or (evidence_available and no_material)
        or (len(completeness.requirements) >= 2 and unavailable_missing)
    ):
        return RetryHypothesis.QUERY_DRIFT
    if completeness.failure_type is CompletenessStatus.QUESTION_NOT_ANSWERABLE:
        return RetryHypothesis.NOT_ANSWERABLE
    if (
        not evidence_available
        or completeness.failure_type is CompletenessStatus.MISSING_RETRIEVAL_EVIDENCE
        or unavailable_missing
    ):
        return RetryHypothesis.LOW_RECALL
    if unsupported or completeness.failure_type is CompletenessStatus.MISSING_ANSWER_CONTENT:
        return RetryHypothesis.GENERATION_ONLY
    return RetryHypothesis.UNCLASSIFIED


def _has_unavailable_missing(requirements: tuple[RequirementEvaluation, ...]) -> bool:
    return any(
        item.status is RequirementStatus.MISSING and not item.available_in_context
        for item in requirements
    )


def _reason(hypothesis: RetryHypothesis, strategy: RetrievalStrategy | None) -> str:
    label = hypothesis.value.lower().replace("_", " ")
    if strategy is None:
        return f"Classified as {label}; no eligible retry remains."
    return f"Classified as {label}; retrying with {strategy.value}."


def _decision_failure(decision: RetryDecision | None) -> RagFailure | None:
    if decision is None:
        return None
    return _HYPOTHESIS_FAILURES.get(decision.hypothesis)


def _unanswered(
    state: RagState,
    requirements: tuple[RequirementEvaluation, ...],
) -> tuple[str, ...]:
    """Return the missing requirements as the judge wrote them, if each quotes the caller.

    This text reaches the caller unverified, so every requirement must be a run of consecutive
    words from the literal question, ignoring case and punctuation. Numbers, negations and
    reference words count, and the accepted rewrite doesn't, because the model wrote it. Otherwise
    the list is the literal question.
    """

    missing = tuple(
        item.requirement for item in requirements if item.status is RequirementStatus.MISSING
    )
    asked = _words(state.query.literal_question)
    if missing and all(_quotes(_words(requirement), asked) for requirement in missing):
        return missing
    return (state.query.literal_question,)


def _words(text: str) -> tuple[str, ...]:
    return tuple(word.casefold() for word in _WORD.findall(text))


def _quotes(words: tuple[str, ...], asked: tuple[str, ...]) -> bool:
    size = len(words)
    return size > 0 and any(
        asked[start : start + size] == words for start in range(len(asked) - size + 1)
    )
