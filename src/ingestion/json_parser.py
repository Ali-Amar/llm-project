"""
JSON FAQ parser for NUST Bank mobile app FAQs.

Handles the categorized Q&A format from the funds transfer / app features JSON.
"""

import json
from typing import List, Dict


def parse_json_faq(path: str) -> List[Dict]:
    """
    Parse a JSON FAQ file into Q&A documents.

    Expected format:
        { "categories": [ { "category": "...", "questions": [ { "question": "...", "answer": "..." } ] } ] }

    Args:
        path: Path to the .json file.

    Returns:
        List of dicts with keys: product, sheet, question, answer.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = []
    for category in data.get("categories", []):
        cat_name = category.get("category", "Unknown")
        for qa in category.get("questions", []):
            question = qa.get("question", "").strip()
            answer = qa.get("answer", "").strip()
            if question and answer:
                documents.append({
                    "product": cat_name,
                    "sheet": "mobile_app_faq",
                    "question": question,
                    "answer": answer,
                })

    return documents
