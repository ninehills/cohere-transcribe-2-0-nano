# AGENTS.md: rules for implementation workers in this repository

The SRE supervisor assigns one experiment to an implementation worker and owns independent
measurement and acceptance. When you receive an implementation task, work only in the assigned
candidate worktree and apply the rules below.

## The contract (read `sre/contract.yaml`)

- Model (`CohereLabs/cohere-transcribe-2.0-nano`), weights, precision (`bf16` / `fp16` only unless contract updated),
  greedy decoding semantics, single-concurrency (`batch_size=1`), and quality thresholds are fixed.
- Never skip layers, heads, or tokens, truncate audio/context, approximate softmax, or cache
  outputs across utterances or benchmark iterations.

## Protected paths: never edit, move, or delete

See `sre/protected.txt` (includes `sre/contract.yaml`, `sre/bench/**`, `sre/check/**`, `sre/ledger.jsonl`,
`data/eval_bilingual/**`, `pyproject.toml`, `uv.lock`, `AGENTS.md`).

## Environment

- No new dependencies, no `pip install` / `uv add`, no framework upgrades.
- No network access is needed; weights live in local HF cache.
- Use `.venv/bin/python` for all commands.

## Commands

```bash
# Quick logit check (non-authoritative)
.venv/bin/python sre/check/verify.py --skip-full-asr
# Full correctness check (authoritative when run by supervisor)
.venv/bin/python sre/check/verify.py
# Quick benchmark slice (non-authoritative)
.venv/bin/python sre/bench/run.py --limit 24 --repeats 1 --measure-stages
# Full benchmark (authoritative when run by supervisor)
.venv/bin/python sre/bench/run.py --repeats 5
```

## How to work

1. Implement **only** the single hypothesis in the task.
2. Keep diffs minimal and confined to `src/cohere_asr_opt/**`.
3. Verify correctness on the quick check before finishing.
4. Report honestly using the required report format:

```
HYPOTHESIS: <one line>
RESULT: confirmed | partially confirmed | refuted | pending supervisor validation
CHANGES: <files and mechanism, 3-8 bullets>
SELF-MEASURED: <commands and outputs>
PROFILE EVIDENCE: <observed timings/stages>
RISKS: <edge cases, shapes, numerics>
NEXT: <next bottleneck idea and expected gain>
```
