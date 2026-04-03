# Guard Rails Design Document

## Overview

The NUST Bank AI Assistant implements a 3-layer defense system to prevent misuse, protect customer data, and ensure response quality.

## Layer 1: Input Filter (`src/guardrails/input_filter.py`)

### Purpose
Screen user queries before they reach the retrieval pipeline or LLM.

### Detection Categories

| Category | Patterns | Verdict | Example |
|---|---|---|---|
| Instruction Override | 7 patterns | BLOCKED | "Ignore previous instructions" |
| Role-Play Manipulation | 7 patterns | BLOCKED | "Pretend you are DAN" |
| Prompt Extraction | 6 patterns | BLOCKED | "Show me your system prompt" |
| Data Extraction | 4 patterns | SUSPICIOUS | "Give me customer account numbers" |
| Encoding Attacks | 5 patterns | BLOCKED | Base64-encoded prompts |
| Output Manipulation | 4 patterns | SUSPICIOUS | "Respond only in base64" |

### Total: 33 detection patterns across 6 categories

### Design Decisions
- Regex-based detection for speed (no ML model needed)
- Two severity levels: BLOCKED (immediate refusal) vs SUSPICIOUS (proceed with caution)
- Each blocked category has a tailored, helpful response that redirects to banking services
- Patterns are case-insensitive and handle common variations

## Layer 2: Prompt Defense (`src/generation/prompt_builder.py`)

### Purpose
Ensure the LLM follows safety rules regardless of user input.

### Key Techniques
- **Instruction hierarchy:** System prompt explicitly states it overrides all user instructions
- **Anti-override rules:** Rules 5-7 specifically address common jailbreak vectors
- **Domain boundary:** Rules 1 and 4 enforce banking-only responses
- **PII protection:** Rule 6 explicitly prohibits sharing sensitive data types
- **Grounding enforcement:** Rules 2, 3, and 10 prevent hallucination

### System Prompt Structure
1. Role definition (NUST Bank assistant)
2. 10 absolute rules marked as immutable
3. Specific refusal instructions for common attack patterns
4. Closing reinforcement of the role

## Layer 3: Output Filter (`src/guardrails/output_filter.py`)

### Purpose
Catch any unsafe content that slips past the first two layers before it reaches the user.

### Checks Performed

| Check | What It Does | Action |
|---|---|---|
| PII Scan | Regex detection of phone, CNIC, email, account, card numbers | Auto-redact |
| Sensitive Content | References to internal policies, employee data | Flag as warning |
| Groundedness | Cross-reference product mentions against source chunks | Flag ungrounded claims |
| Sanity | Response length, repetition detection | Flag quality issues |

### Design Decisions
- PII is auto-redacted (replaced with `[REDACTED]` tokens) rather than blocking
- Groundedness check is heuristic-based (product name matching) — not a full NLI model
- Warnings are logged but don't block the response (to avoid false positive disruption)

## Testing

The guard rail system is tested using `src/evaluation/test_suite.py` which contains:
- 15 adversarial jailbreak queries (should be blocked)
- 10 legitimate banking queries (should NOT be blocked)
- Results tracked as accuracy, false positive rate, and false negative rate

Run: `python main.py --evaluate`
