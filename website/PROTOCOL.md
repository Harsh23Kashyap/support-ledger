# Prospective reward-coverage audit

## Question and scope fixed before scoring

How does GRASP's documented complementary-search bonus affect the ranking of two traces that expose or read different amounts of supporting evidence, once answer quality and turn count are matched? Does requiring distinct gold support across the two search tools change these coverage preferences, and what does a simpler proportional-coverage control do?

This is a bounded reward-function audit, not a model-training or retrieval-quality experiment. It tests the exact pinned reward subsystem on authored, feasible tool-result traces. It does not estimate how often trained policies emit these traces or whether changing a reward improves QA. A difference in coverage preference is a multiobjective tradeoff, not automatically an error or a newly discovered bug. The source explicitly allows both tools to earn credit for the same gold title.

Before designing this study, the full 32-page ACL Findings EMNLP2026 GRASP paper (25944–25975), all 1848 extracted lines, figures1–4, tables1–19 and appendicesA–E were read; all32renders inspected. The exact source reward manager grasp_hybrid_eff.py, README, full Apache license, main3B training script, HotpotQA producer and both relevant BM25 server files were read. Source: vgandhi13/GRASP at d2e263582d4a644013f3ca3719f1b7c39850bb1d. Other acquired reward variants are not used or claimed read. The paper and checked-in training script differ in configured step count/entropy coefficient; this audit makes no claim to reproduce either training run.

## Fixed authored cohort

Gold title identifiers: Atlas Observatory and Beacon Conservatory; distractor Canal Museum. Each semantic and keyword search returns any subset of these three titles, giving8×8 combinations. Read titles range over every subset of their union, so a read always refers to a previously surfaced title. Search lists use fixed numeric chunk identifiers101/102/103 and valid source header formats. Each read occurs in its own call; the terminal answer occupies one call. Both searches are called once, including empty results. Pad with0,2or4 repeated semantic-search calls having the same result set. Turn count is therefore3+number of read titles+padding≤10. Repeated search hits are set-deduplicated by the source.

Cross these343evidence contexts with four predicted answers to the gold answer 'cobalt northern station': exact, 'cobalt northern', 'cobalt', and 'amber'. Their scores are calculated by the actual source; the threshold case is deliberately included. Total4116contexts, no seed. Ordering and full serialized observations are frozen before executing the source adapter or scorer. Context counts are exhaustive authored counts, not workload frequencies or independent random samples.

## Compared rewards

1. Source baseline: execute exact pinned normalization, extraction, title parsing, coverage helpers and original scalar scoring block from GRASPHybridEffRewardManager.__call__. Preserve R_A +0.7R_read+0.15R_search+0.15R_eff; efficiency uses max(0,(10-turns)/10) only if R_A>0.5. The original class's tensor placement, distributed trainer, tokenizer initialization and logging are excluded from isolated execution; no GPU/model is loaded.
2. Distinct-support control: change only the search indicator. Credit requires a semantic gold title and a different keyword gold title (a size-two bipartite matching). All other source components and weights remain fixed. This tests a stronger interpretation of complementary support; it is an authored counterfactual, not an upstream correction or new algorithm.
3. Proportional-support control: keep the source's both-tools-hit gate, then multiply the search indicator by the fraction of gold titles in the union surfaced by both tools. All other terms/weights remain fixed. This is a strong simple intermediate control.

No fitting, hyperparameter sweep or policy retraining. No gold annotation is provided to a simulated agent: there is no agent. Gold sets are used by reward scoring and auditing, as in the source.

## Endpoints

Save parsed sets, answer/reading/search/efficiency components, all three total scores, turns, unique gold titles surfaced/read, and every trace action/observation. Count unchanged/reduced scores under each control and retain boundary cases. Primary ranking analysis considers all unordered pairs in the same normalized answer-F1 and turn-count group with different numbers of gold titles read. A coverage-preference conflict is when a reward strictly prefers the trace with fewer gold titles read. Record conflicts and ties for every reward and changes from baseline: removed, introduced, unchanged. Also stratify by distractor reads and gold titles surfaced so readers can see the precision/recall and tool-diversity tradeoffs. More gold read is an audit axis, not a universal quality label. Use exact rational independent arithmetic; source floats must agree within1e-12.

Report separate search-coverage preference conflicts using unique gold titles surfaced, on the same matched groups. Do not silently substitute this secondary axis for the primary read-coverage axis if results differ. No confidence intervals for the finite deterministic domain. Post-hoc website examples must be labeled navigation examples.

## Validation and stopping rule

A separately written checker reconstructs results directly from integer input masks and answer token multisets with Fraction arithmetic, without source helpers or scorer imports. Compare every score, component, set, coverage count and aggregate ranking endpoint. Validate the343mask/read contexts independently, fouranswers, threepaddingchoices, no duplicate full contexts and allread-prior-surfaced/turn constraints. Hand controls include same versus distinct gold hits, exact and partial answer boundaries, empty retrieval, distractor reads, repeated results, multiple final answer spans and spam cap. Reject malformed authored input before source execution. Plant corruptions in saved scores, sets, coverage and turn counts; retain first failures and original outputs. Clean replay in a new directory must preserve original results. Byte replay and cross-platform numerical comparison are distinct.

Stop after all4116sealed contexts and planned checks. Do not change cohort, weights, endpoint definitions or control rules after outcomes are examined. Record any correction/deviation. Public application must present saved results honestly, let a visitor compare the rewards and coverage tradeoffs and export a complete case with evidence identifiers. No email/form/issue communication is authorized.
