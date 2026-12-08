# Support Ledger

Inspect how GRASP's search bonus interacts with evidence coverage. Compare two saved traces with matched answer F1 and turns; see each reward component, follow the observed prefix of tool calls, retain negative cases and export both complete records with provenance.

Start with traces 362 and 313, then try the retained conflict 386/313. The source reward explicitly allows the same gold title to satisfy both search tools. Distinct and proportional support are counterfactual audit controls, not upstream corrections or new algorithms. No model-performance improvement is claimed.

## Reproduce

Python 3.12 or later; standard library only. Original run used Python 3.14.7 on macOS. No GPU, checkpoint, network service or large search index is needed for this bounded reward audit.

```sh
python3 research/check.py
python3 research/controls.py --skip-replay
python3 research/fresh_check.py
python3 build.py
python3 -m http.server 8000 --directory website
```

The checker uses separate exact-rational mask arithmetic without scorer or source-helper imports. `fresh_check.py` runs two fresh studies in temporary directories, verifies same-environment bytes, independently checks fresh outputs, compares every numerical result with the originals within 1e-12 and preserves all original hashes. Matching primary/secondary counts and strata are required. Cross-environment numerical agreement and same-environment byte replay are separate claims.

For a new saved run, use `python3 research/study.py --output /new/empty/path`; then `python3 research/check.py --results /path --report /path/check.json`. The scorer refuses to overwrite study.json. The frozen input generator documents the construction and also refuses to overwrite the cohort; do not rerun it for routine reproduction.

`vendor/grasp/grasp_hybrid_eff.py` is unmodified source. The adapter checks its exact SHA256 and isolates only reviewed pure helper definitions, constants and the original scalar block. It does not import or execute the full training class, tensor operations, tokenizer initialization or logging. The public application displays saved results and computes differences; it performs no live inference or reward scoring.

Read FINDINGS.md for endpoints and limitations, PROTOCOL.md for the pre-score design, SOURCES.md for versions/coverage, DEVIATIONS.md for changes and QA.md for the actual interface checks.
