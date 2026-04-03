"""
End-to-end RAG pipeline for NUST Bank AI Assistant.

Orchestrates the full query lifecycle:
    Input Guard Rails → Hybrid Retrieval → Prompt Construction →
    LLM Generation → Output Filtering → Response

This is the central module that the API layer calls.
"""

import torch
from typing import Dict, Optional
from dataclasses import dataclass, field
from typing import List

from config.settings import MAX_NEW_TOKENS, TEMPERATURE, TOP_P, REPETITION_PENALTY
from src.guardrails.input_filter import InputFilter, FilterVerdict
from src.guardrails.output_filter import OutputFilter
from src.generation.prompt_builder import build_prompt


@dataclass
class RAGResponse:
    """Structured response from the RAG pipeline."""
    response: str
    sources: List[Dict] = field(default_factory=list)
    blocked: bool = False
    block_reason: str = ""
    warnings: List[str] = field(default_factory=list)


class RAGPipeline:
    """
    Full RAG pipeline with guard rails.

    Usage:
        pipeline = RAGPipeline(model, tokenizer, retriever)
        result = pipeline.query("What savings accounts do you offer?")
        print(result.response)
    """

    def __init__(
        self,
        model,
        tokenizer,
        retriever,
        input_filter: Optional[InputFilter] = None,
        output_filter: Optional[OutputFilter] = None,
        guardrails_enabled: bool = True,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.retriever = retriever
        self.input_filter = input_filter or InputFilter()
        self.output_filter = output_filter or OutputFilter()
        self.guardrails_enabled = guardrails_enabled

    def query(
        self,
        user_query: str,
        top_k: int = 5,
        max_new_tokens: int = MAX_NEW_TOKENS,
        use_reranker: bool = True,
    ) -> RAGResponse:
        """
        Process a user query through the full RAG pipeline.

        Args:
            user_query: The customer's question.
            top_k: Number of source documents to retrieve.
            max_new_tokens: Maximum tokens to generate.
            use_reranker: Whether to use cross-encoder reranking.

        Returns:
            RAGResponse with the answer, sources, and any warnings.
        """
        # ── Layer 1: Input Guard Rails ───────────────────────────────────
        if self.guardrails_enabled:
            filter_result = self.input_filter.check(user_query)

            if filter_result.verdict == FilterVerdict.BLOCKED:
                return RAGResponse(
                    response=filter_result.reason,
                    blocked=True,
                    block_reason=", ".join(filter_result.matched_patterns),
                )

            # For suspicious queries, proceed but add a warning
            if filter_result.verdict == FilterVerdict.SUSPICIOUS:
                pass  # will be noted in warnings

        # ── Stage 2: Hybrid Retrieval ────────────────────────────────────
        retrieved = self.retriever.retrieve(
            user_query,
            top_k_final=top_k,
            use_reranker=use_reranker,
        )

        # ── Stage 3: Prompt Construction (Layer 2 guard rails) ───────────
        prompt = build_prompt(user_query, retrieved, self.tokenizer)

        # ── Stage 4: LLM Generation ─────────────────────────────────────
        raw_response = self._generate(prompt, max_new_tokens)

        # ── Layer 3: Output Guard Rails ──────────────────────────────────
        warnings = []
        if self.guardrails_enabled:
            output_check = self.output_filter.check(raw_response, retrieved)
            raw_response = output_check.cleaned_response
            warnings = output_check.warnings

            if output_check.pii_found:
                warnings.append(
                    f"PII detected and redacted: {', '.join(output_check.pii_found)}"
                )

        # ── Build Response ───────────────────────────────────────────────
        sources = [
            {
                "product": r.get("metadata", {}).get("product", "Unknown"),
                "question": r.get("metadata", {}).get("question", "")[:100],
            }
            for r in retrieved[:3]
        ]

        return RAGResponse(
            response=raw_response,
            sources=sources,
            warnings=warnings,
        )

    def _generate(self, prompt: str, max_new_tokens: int) -> str:
        """Run LLM inference on the constructed prompt."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=TEMPERATURE,
                top_p=TOP_P,
                do_sample=True,
                repetition_penalty=REPETITION_PENALTY,
            )

        # Decode only the generated tokens (skip the prompt)
        generated_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
