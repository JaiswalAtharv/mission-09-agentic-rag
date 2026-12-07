# Mission 09 — Agentic RAG

**Adaptive Retrieval-Augmented Generation, CRAG, Self-RAG, TPU-Aware Retrieval, and Security Evaluation**

This repository contains my implementation for Mission 09 of the Conversational AI course. It explores adaptive retrieval, corrective retrieval-augmented generation (CRAG), Self-RAG-style document ranking, prompt-injection detection, and contradiction resolution.

## Project Overview

The project combines several components designed to improve the reliability, relevance, and security of retrieval-augmented generation (RAG) systems.

### Components

| File                         | Description                                                                                        |
| ---------------------------- | -------------------------------------------------------------------------------------------------- |
| `adaptive_rag_tpu_router.py` | Adaptive RAG routing and query decomposition.                                                      |
| `crag_selfrag_protocol.py`   | Corrective RAG filtering and Self-RAG-style relevance ranking.                                     |
| `route_hijack_sentinel.py`   | Security checks for prompt injection and suspicious routing behavior.                              |
| `torchtpu_hbm_indexer.py`    | MaxSim-based retrieval indexing, compute-device selection, and contradiction resolution utilities. |
| `test_mission09.py`          | Unit tests for routing, retrieval, security, contradiction detection, and CPU-based MaxSim.        |
| `test-results.txt`           | Recorded test results.                                                                             |
| `mission-09-doc.md`          | Project documentation in Markdown format.                                                          |
| `mission-09-doc.pdf`         | Project documentation in PDF format.                                                               |

## Key Features

- **Adaptive RAG routing:** Routes queries and supports query decomposition.
- **Corrective RAG (CRAG):** Evaluates and filters retrieved information.
- **Self-RAG-style ranking:** Ranks retrieved content according to relevance.
- **Security evaluation:** Tests prompt-injection detection and routing safeguards.
- **Contradiction resolution:** Compares claims using attributes such as authority, recency, and corroboration, and detects conflicting values for the same entity and attribute.
- **MaxSim retrieval:** Implements token-level similarity scoring for retrieval.
- **Device-aware execution:** Includes compute-device selection logic with CPU fallback.

## Requirements

- Python 3
- PyTorch
- Any additional dependencies required by the implementation

A CPU environment is sufficient to run the current unit tests. TPU execution requires a compatible TPU runtime and the appropriate PyTorch TPU backend.

## Running the Tests

Run the following command from the repository root:

```bash
python3 -m unittest -v test_mission09.py
```

### Test Results

The current test suite contains **9 tests**, covering:

1. Adaptive routing and query decomposition
2. CRAG relevance bands and filtering
3. Self-RAG ranking
4. Prompt-injection detection and routing safeguards
5. Temporal contradiction resolution
6. CPU-based MaxSim retrieval
7. Handling unrelated entities without false contradictions
8. Detecting different values for the same attribute
9. Avoiding contradictions between different attributes

**Latest recorded result:** 9 tests passed.

## Current Status

The CPU-side unit tests pass. TPU execution has not yet been verified in a working TPU runtime, so TPU-specific performance and execution remain unconfirmed.

## Repository Structure

```text
mission-09-agentic-rag/
├── README.md
├── adaptive_rag_tpu_router.py
├── crag_selfrag_protocol.py
├── route_hijack_sentinel.py
├── torchtpu_hbm_indexer.py
├── test_mission09.py
├── test-results.txt
├── mission-09-doc.md
└── mission-09-doc.pdf
```
