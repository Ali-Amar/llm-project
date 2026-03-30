"""
Text preprocessing pipeline for NUST Bank knowledge base.

Handles PII anonymization, text normalization, deduplication, and chunk creation.
"""

import re
from typing import List, Dict, Tuple


# ─── PII Anonymization ──────────────────────────────────────────────────────

_PII_PATTERNS = [
    # Pakistani phone numbers (various formats)
    (r"\+?92[\s\-]?\(?\d{2,3}\)?[\s\-]?\d{3}[\s\-]?\d{3,4}[\s\-]?\d{0,3}", "[PHONE_REDACTED]"),
    # CNIC numbers (XXXXX-XXXXXXX-X)
    (r"\d{5}-\d{7}-\d", "[CNIC_REDACTED]"),
    # Email addresses (excluding bank official emails)
    (r"[a-zA-Z0-9._%+\-]+@(?!NUSTbank)[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", "[EMAIL_REDACTED]"),
    # Long digit sequences (account numbers, card numbers)
    (r"\b\d{10,16}\b", "[ACCOUNT_REDACTED]"),
]


def anonymize_text(text: str) -> str:
    """Replace PII patterns with redaction tokens."""
    for pattern, replacement in _PII_PATTERNS:
        text = re.sub(pattern, replacement, text)
    return text


# ─── Text Cleaning ───────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Normalize whitespace, bullet styles, escape sequences, and strip surrogates."""
    # Remove surrogate characters by ordinal (0xD800–0xDFFF)
    text = ''.join(c for c in text if not (0xD800 <= ord(c) <= 0xDFFF))
    text = text.replace("\\n", "\n").replace("\\t", "\t")
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"^[\*·•\-]\s*", "- ", text, flags=re.MULTILINE)
    return text.strip()


# ─── Deduplication ───────────────────────────────────────────────────────────

def deduplicate(documents: List[Dict]) -> List[Dict]:
    """Remove near-duplicate Q&A pairs based on question+answer prefix."""
    seen = set()
    unique = []
    for doc in documents:
        key = (doc["question"][:80].lower(), doc["answer"][:50].lower())
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


# ─── Full Pipeline ───────────────────────────────────────────────────────────

def preprocess_documents(documents: List[Dict]) -> List[Dict]:
    """
    Run the full preprocessing pipeline: anonymize → clean → deduplicate.

    Args:
        documents: Raw Q&A documents from parsers.

    Returns:
        Cleaned, anonymized, deduplicated documents.
    """
    for doc in documents:
        doc["question"] = clean_text(anonymize_text(doc["question"]))
        doc["answer"] = clean_text(anonymize_text(doc["answer"]))
    return deduplicate(documents)


# ─── Chunk Creation ──────────────────────────────────────────────────────────

def create_chunks(documents: List[Dict]) -> Tuple[List[str], List[Dict], List[str]]:
    """
    Convert Q&A documents into indexable text chunks with metadata.

    Returns:
        Tuple of (chunk_texts, chunk_metadatas, chunk_ids).
    """
    texts, metadatas, ids = [], [], []

    for i, doc in enumerate(documents):
        chunk = (
            f"Product: {doc['product']}\n"
            f"Question: {doc['question']}\n"
            f"Answer: {doc['answer']}"
        )
        texts.append(chunk)
        metadatas.append({
            "product": doc["product"],
            "sheet": doc["sheet"],
            "question": doc["question"][:500],
            "source": "nust_bank_kb",
        })
        ids.append(f"doc_{i:04d}")

    return texts, metadatas, ids
