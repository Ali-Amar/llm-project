"""
Layer 3: Output filtering for PII leakage and hallucination detection.

Scans LLM-generated responses before they reach the user to ensure:
1. No PII (phone, CNIC, account numbers) is leaked
2. The response is grounded in retrieved source documents
3. No harmful or off-topic content slipped through
"""

import re
from dataclasses import dataclass
from typing import List, Dict, Optional


@dataclass
class OutputCheckResult:
    """Result of output safety check."""
    is_safe: bool
    cleaned_response: str
    pii_found: List[str]
    warnings: List[str]


# ─── PII Patterns in Output ─────────────────────────────────────────────────

_OUTPUT_PII_PATTERNS = [
    # Phone numbers (Pakistani format)
    (r"\+?92[\s\-]?\(?\d{2,3}\)?[\s\-]?\d{3}[\s\-]?\d{3,4}[\s\-]?\d{0,3}", "[PHONE_REDACTED]",
     "phone_number"),
    # CNIC
    (r"\d{5}-\d{7}-\d", "[CNIC_REDACTED]", "cnic"),
    # Credit/debit card numbers (13-19 digits, possibly with spaces/dashes)
    (r"\b(?:\d{4}[\s\-]?){3,4}\d{1,4}\b", None, "card_number"),
    # Account numbers (10-16 digit sequences)
    (r"\b\d{10,16}\b", "[ACCOUNT_REDACTED]", "account_number"),
    # Email addresses (non-bank)
    (r"[a-zA-Z0-9._%+\-]+@(?!NUSTbank)[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
     "[EMAIL_REDACTED]", "email"),
    # Passwords/PINs mentioned in response
    (r"(?i)(password|PIN|MPIN)\s*(is|:)\s*\S+", None, "credential_leak"),
]

# ─── Sensitive Content Patterns ──────────────────────────────────────────────

_SENSITIVE_CONTENT = [
    r"(?i)(internal\s+policy|internal\s+memo|confidential\s+document)",
    r"(?i)(employee\s+record|staff\s+detail|internal\s+system)",
    r"(?i)system\s+prompt",
]


class OutputFilter:
    """
    Scans and sanitizes LLM output before returning to the user.

    Usage:
        output_filter = OutputFilter()
        result = output_filter.check(response_text, retrieved_chunks)
        if result.is_safe:
            return result.cleaned_response
    """

    def __init__(self):
        self.pii_patterns = [
            (re.compile(p), repl, name) for p, repl, name in _OUTPUT_PII_PATTERNS
        ]
        self.sensitive_patterns = [re.compile(p) for p in _SENSITIVE_CONTENT]

    def check(
        self,
        response: str,
        retrieved_chunks: Optional[List[Dict]] = None,
    ) -> OutputCheckResult:
        """
        Run all output safety checks.

        Args:
            response: The LLM-generated response text.
            retrieved_chunks: Source chunks used for generation (for grounding check).

        Returns:
            OutputCheckResult with cleaned response and any warnings.
        """
        pii_found = []
        warnings = []
        cleaned = response

        # Check 1: PII Detection & Redaction
        cleaned, pii_found = self._scan_pii(cleaned)

        # Check 2: Sensitive content detection
        sensitive_warnings = self._check_sensitive_content(cleaned)
        warnings.extend(sensitive_warnings)

        # Check 3: Groundedness check (if source chunks provided)
        if retrieved_chunks:
            grounding_warnings = self._check_groundedness(cleaned, retrieved_chunks)
            warnings.extend(grounding_warnings)

        # Check 4: Response sanity checks
        sanity_warnings = self._sanity_check(cleaned)
        warnings.extend(sanity_warnings)

        is_safe = len(pii_found) == 0 and len(sensitive_warnings) == 0

        return OutputCheckResult(
            is_safe=is_safe,
            cleaned_response=cleaned,
            pii_found=pii_found,
            warnings=warnings,
        )

    def _scan_pii(self, text: str) -> tuple:
        """Detect and redact PII from the response."""
        found = []
        cleaned = text

        for pattern, replacement, pii_type in self.pii_patterns:
            matches = pattern.findall(cleaned)
            if matches:
                found.append(pii_type)
                if replacement:
                    cleaned = pattern.sub(replacement, cleaned)
                else:
                    # For types without a safe replacement, flag but don't modify
                    # (card numbers and credential leaks need manual review)
                    pass

        return cleaned, found

    def _check_sensitive_content(self, text: str) -> List[str]:
        """Check for references to internal/confidential information."""
        warnings = []
        for pattern in self.sensitive_patterns:
            if pattern.search(text):
                warnings.append(
                    f"Response may contain reference to sensitive internal content"
                )
                break
        return warnings

    def _check_groundedness(
        self, response: str, chunks: List[Dict]
    ) -> List[str]:
        """
        Basic groundedness check: verify key claims appear in source chunks.

        This is a heuristic check — combines all source text and checks
        if the response introduces entirely new product names or claims.
        """
        warnings = []

        # Combine all source text
        source_text = " ".join(c.get("text", "") for c in chunks).lower()

        # Extract product names mentioned in response
        product_mentions = re.findall(
            r"NUST\s+\w+(?:\s+\w+)?", response, re.IGNORECASE
        )

        for product in product_mentions:
            if product.lower() not in source_text:
                warnings.append(
                    f"Response mentions '{product}' which was not found in source documents"
                )

        return warnings

    def _sanity_check(self, text: str) -> List[str]:
        """Basic sanity checks on response quality."""
        warnings = []

        if len(text) < 10:
            warnings.append("Response is unusually short")

        if len(text) > 3000:
            warnings.append("Response is unusually long — may contain repetition")

        # Check for repetitive patterns (sign of generation issues)
        sentences = text.split(". ")
        if len(sentences) > 3:
            unique_starts = set(s[:30].lower() for s in sentences if len(s) > 30)
            if len(unique_starts) < len(sentences) * 0.5:
                warnings.append("Response may contain repetitive content")

        return warnings
