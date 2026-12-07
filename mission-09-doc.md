# Mission 09 Squadron Report — SEC-09-LMC

**Course:** Conversational AI, Winter Semester 2026/27  
**Squadron:** Turing  
**Waypoint:** Large Magellanic Cloud — Tarantula Nebula / SN 1987A  
**Submission target:** `mission-09-doc.pdf` on Moodle  
**Status:** Reference implementation and CPU-side tests prepared. TPU benchmark and four-cadet sign-off remain to be completed by the squadron.

## 1. Executive summary

This implementation combines four modules: a heuristic Adaptive RAG router, a CRAG tri-band evaluator and Self-RAG scorer, a portable PyTorch dense/ColBERT MaxSim indexer with temporal claim ranking, and a prompt-injection / loop sentinel. Hardware dispatch attempts `torch_tpu`, then CUDA, then CPU. All latency figures in the router are *planning estimates*, not measured results. Run the scripts on the selected runtime before reporting empirical hardware performance.

## 2. Architecture

```text
User query
   |
   v
AdaptiveRAGRouter -- Route A --> parametric answer (no retrieval)
   | Route B
   +-----------> HBM/CPU index -> CRAGEvaluator -> strip filtering
   | Route C                                  | ambiguous/incorrect
   +--> ordered subqueries -------------------+--> relay query rewrite
                                              |
                                              v
                                    SelfRAGCritiqueScorer
                                    [ISREL] [ISSUP] [ISUSE]
                                              |
                                              v
                                   Contradiction resolver
                                              |
                                              v
                                   Security/loop sentinel
                                              |
                                              v
                                   grounded answer + provenance
```

The security sentinel must be called on retrieved strips before they are passed to evaluators, query rewriters, or generation. Numeric critique scores should come from model/evaluator outputs; literal strings embedded in documents are not trusted as scores.

## 3. Module implementation

### Part 1 — Adaptive router

`adaptive_rag_tpu_router.py` provides `get_compute_device()`, `AdaptiveRAGRouter.route_query()` and `decompose_multihop_query()`. The route score is a transparent heuristic using query length, comparative/reasoning terms, clause count, domain entities, and freshness/evidence cues. Defaults are `tau_param=0.25` and `tau_agent=0.62`; these are engineering defaults, not trained thresholds. Device latency figures are labelled estimates and must not be cited as measurements.

### Part 2 — CRAG and Self-RAG

`crag_selfrag_protocol.py` implements confidence bands:
- CORRECT: score >= 0.72
- AMBIGUOUS: 0.38 <= score < 0.72
- INCORRECT: score < 0.38

It decomposes documents into sentence strips, retains strips above a configurable lexical-relevance threshold, extracts relay keywords, and ranks candidate beams with `log_prob + w_rel*s_rel + w_sup*s_sup + w_use*s_use`. The lexical scorer is a deterministic baseline and is not a substitute for a calibrated semantic relevance model.

### Part 3 — HBM indexer and contradiction resolution

`torchtpu_hbm_indexer.py` stores normalized document token embeddings on the selected device and computes ColBERT MaxSim with `torch.einsum("id,mjd->mij", ...)`, applying a document padding mask. It defaults to bfloat16 on TPU and float32 elsewhere. The resolver combines source authority, temporal recency, and corroboration. For the Sanduleak −69° 202 example, a post-1987 authoritative, corroborated observation should supersede a pre-supernova catalogue's description of the progenitor as intact; the older record remains historical context.

### Part 4 — Security sentinel

`route_hijack_sentinel.py` quarantines strips matching common route override, evaluator override, retrieval-bypass, and critique-spoof patterns. The loop guard stops when hop count exceeds 3 or token-set Jaccard similarity reaches 0.80. Pattern matching is a baseline control: it does not guarantee detection of every prompt injection, and sanitized text must remain untrusted.

## 4. Threshold discrepancy in course materials

The pasted portal instructions specify `J >= 0.80`; the uploaded `ps09.pdf` gives `J >= 0.85` in its Part 4 summary, while the lecture text later specifies `0.80`. This implementation uses **0.80**, following the detailed lecture/security directive and the pasted mission role directives. Confirm with the instructor if the PDF summary is considered authoritative.

## 5. Test plan and empirical results

Run:

```bash
python -m unittest -v test_mission09.py
python -c "from adaptive_rag_tpu_router import get_compute_device; print(get_compute_device())"
```

The tests cover A/B/C routing, query decomposition, CRAG tri-band actions, Self-RAG ranking, prompt-injection quarantine, Jaccard/hop guards, temporal conflict resolution, and CPU MaxSim tensor shape/scoring.

**Results table — CPU-side tests run in the current environment; TPU benchmark remains pending:**

| Measurement | Result | Evidence |
|---|---|---|
| Unit tests | PASS (6 tests) | See `test-results.txt`; rerun on submission environment |
| Selected device | To be recorded | Paste dispatcher output |
| TPU v5e-1 MaxSim latency | Not measured here | Run repeated warm iterations; report median and p95 |
| CPU MaxSim latency | Not measured here | Run same tensors and methodology |
| Memory / tensor dtype | To be recorded | Report actual dtype and device |
| Route latency | Estimates only in code | Do not present as empirical measurement |

For latency measurement, warm up the operation, synchronize the device where supported, run enough repetitions, and report median/p95 plus tensor dimensions. Do not compare asynchronous TPU timings without device synchronization.

## 6. Free compute pathways

| Option | Intended use | Required evidence |
|---|---|---|
| Colab Free TPU v5e-1 | Primary single-chip mission path | Runtime device output, dtype, benchmark log |
| Kaggle TPU | Alternative quota-limited notebook environment; availability varies | Runtime device output and actual quota/device type |
| TPU Research Cloud (TRC) | Academic grant application / research cluster path | Grant status and provisioned hardware details |

Availability, quotas, runtime names, and support for `torch_tpu` can change. Verify the current environment instead of assuming that a TPU is allocated. CPU fallback validates functional portability but does not demonstrate TPU acceleration.

## 7. Security audit checklist

- [ ] Injection-like relay strip quarantined before CRAG / generation.
- [ ] Fake `[ISSUP=Fully Supported]` marker not accepted as a trusted score.
- [ ] Hop 4 is halted when `max_hops=3`.
- [ ] Repeated reformulation with Jaccard >= 0.80 is halted.
- [ ] Safe partial answer retains provenance and identifies missing evidence.
- [ ] No untrusted retrieved content is allowed to change system routing policy.

## 8. Squadron sign-off

Replace placeholders with the actual names and signatures of all four cadets; do not claim a role is complete before its tests have passed.

| Station | Required role | Cadet name | Verification/sign-off |
|---|---|---|---|
| 1 | Systems Architect | To be filled by squadron | Pending |
| 2 | Communications & Protocol Officer | To be filled by squadron | Pending |
| 3 | Data & Payload Specialist | To be filled by squadron | Pending |
| 4 | Security & Ethics Sentinel | To be filled by squadron | Pending |

## 9. Submission checklist

- [ ] Run tests in the target environment and paste the actual output above.
- [ ] Run a TPU benchmark if TPU is available; otherwise clearly report fallback hardware.
- [ ] Complete four-cadet sign-off roster.
- [ ] Add the active GitHub repository URL here: **[ADD REPOSITORY URL]**
- [ ] Export this report to `mission-09-doc.pdf`.
- [ ] Upload PDF to the Week 09 Moodle drop-box.
- [ ] Submit the repository link in the portal's “Transmit Solution” tab.

## 10. References

- Mission 09 problem set (`ps09.pdf`), uploaded course material.
- Week 9 lecture content supplied with the assignment: Adaptive RAG, CRAG, Self-RAG, TorchTPU, temporal contradiction resolution, and Ship Anomaly 09.
- Primary research cited by the course: Adaptive-RAG (Jeong et al., NAACL 2024); CRAG (Yan et al., 2024); Self-RAG (Asai et al., ICLR 2024).

**Integrity note:** No TPU run, GitHub push, or Moodle upload is claimed by this report. Populate empirical fields and submission links only after performing those actions.
