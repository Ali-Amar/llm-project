"""
Excel parser for NUST Bank product knowledge base.

Handles multi-sheet Excel files where each sheet represents a bank product.
Detects Q&A pairs, rate sheets, and product descriptions automatically.
"""

import pandas as pd
import re
from typing import List, Dict


def _is_question(text: str) -> bool:
    """Heuristic to detect if a text cell is a question."""
    text = text.strip()
    if "?" in text:
        return True
    if re.match(r"^\d+[\.)\-]\s*[A-Z]", text):
        return True
    question_starters = [
        "What ", "How ", "Can ", "Is ", "Does ", "Who ",
        "Where ", "When ", "Why ", "Tell ", "I would",
        "I want", "Are ", "Do ",
    ]
    return any(text.startswith(s) for s in question_starters)


def _parse_rate_sheet(df: pd.DataFrame, sheet_name: str) -> List[Dict]:
    """Parse rate sheet into a single Q&A document."""
    texts = []
    for c in range(df.shape[1]):
        for r in range(df.shape[0]):
            val = df.iloc[r, c]
            if pd.notna(val) and str(val).strip() not in ("nan", ""):
                texts.append(_sanitize_str(val))

    if not texts:
        return []

    return [{
        "product": "NUST Bank Profit Rate Sheet",
        "sheet": sheet_name,
        "question": "What are the current profit rates for NUST Bank deposit products?",
        "answer": " ".join(texts)[:3000],
    }]


def _find_best_column(df: pd.DataFrame) -> int:
    """Find the column with the most non-trivial text entries."""
    best_col, best_count = -1, 0
    for c in range(df.shape[1]):
        vals = [
            v for v in df.iloc[:, c].dropna()
            if isinstance(v, str) and len(v.strip()) > 10
        ]
        if len(vals) > best_count:
            best_count = len(vals)
            best_col = c
    return best_col


def _sanitize_str(val) -> str:
    """Convert a cell value to a clean UTF-8 string, stripping surrogates."""
    text = str(val).strip()
    # Remove surrogate characters by ordinal (0xD800–0xDFFF) — guaranteed to work
    return ''.join(c for c in text if not (0xD800 <= ord(c) <= 0xDFFF))


def _extract_rows(df: pd.DataFrame, best_col: int) -> List[tuple]:
    """Extract text rows from the best column, merging extra columns."""
    rows = []
    for r in range(df.shape[0]):
        val = df.iloc[r, best_col]
        if pd.isna(val):
            continue
        text = _sanitize_str(val)
        if not text or text == "nan" or len(text) <= 1:
            continue

        # Gather extra info from other columns on the same row
        extras = []
        for c2 in range(df.shape[1]):
            if c2 == best_col:
                continue
            v2 = df.iloc[r, c2]
            if pd.notna(v2):
                s2 = _sanitize_str(v2)
                if s2 and s2 != "nan" and s2 != "Main" and len(s2) > 3:
                    extras.append(s2)

        combined = text + ("\n" + " ".join(extras) if extras else "")
        rows.append((text, combined))

    return rows


def parse_excel(path: str) -> List[Dict]:
    """
    Parse a multi-sheet Excel knowledge base into Q&A documents.

    Args:
        path: Path to the .xlsx file.

    Returns:
        List of dicts with keys: product, sheet, question, answer.
    """
    xlsx = pd.ExcelFile(path)
    documents = []

    for sheet_name in xlsx.sheet_names:
        # Skip index/navigation sheets
        if sheet_name in ("Main", "Sheet1"):
            continue

        df = pd.read_excel(xlsx, sheet_name=sheet_name, header=None)

        # Handle rate sheets separately
        if "Rate" in sheet_name:
            documents.extend(_parse_rate_sheet(df, sheet_name))
            continue

        best_col = _find_best_column(df)
        if best_col < 0:
            continue

        rows = _extract_rows(df, best_col)
        if len(rows) < 2:
            continue

        # First non-question row is typically the product name
        product_name = rows[0][0] if not _is_question(rows[0][0]) else sheet_name
        start_idx = 0 if _is_question(rows[0][0]) else 1

        # Pair questions with their answers
        current_question = None
        current_answer_parts = []

        for i in range(start_idx, len(rows)):
            text_plain, text_combined = rows[i]

            if _is_question(text_plain):
                # Save previous Q&A pair
                if current_question and current_answer_parts:
                    documents.append({
                        "product": product_name,
                        "sheet": sheet_name,
                        "question": current_question,
                        "answer": "\n".join(current_answer_parts),
                    })
                current_question = text_plain
                current_answer_parts = []
            else:
                current_answer_parts.append(text_combined)

        # Save last Q&A pair
        if current_question and current_answer_parts:
            documents.append({
                "product": product_name,
                "sheet": sheet_name,
                "question": current_question,
                "answer": "\n".join(current_answer_parts),
            })

    return documents
