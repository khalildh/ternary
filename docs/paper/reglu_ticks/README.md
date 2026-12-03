# An LLM agent as one clocked circuit (paper draft)

`main.tex` + `refs.bib`: the submission-shaped version of [../recurrent_reglu.md](../recurrent_reglu.md) (the long
working paper, where every number is cited to a report in the repository), framed around ticks: the agent as one
clocked circuit, exact across executors, and proved tick by tick (`docs/wire_stark.md`, "Per-tick proofs").
Red `\tbd{}` marks anything still open (none left in the text).
Build: `tectonic main.tex` (or `latexmk -pdf main.tex`; not installed on the Mac).

Updated 2026-11-19 with PR #421's exact native export: Section 6.1 covers actor and
mid-forward skill preservation, 19 per-tick validation trajectories, the isolated
standalone run, and the three-backend CPU comparison. The abstract, guarantee
tables, limitations and conclusion distinguish literal program extraction from
high-level rule recovery and from proof of native execution. The working paper
has the longer account in Sections 3.10 and 5.4. See
[the exporter report](../../tfs_reglu_export.md) for raw evidence and reproduction.

Updated with PR #425's CPU native interaction study (following #423's discovery):
"Interventions in the exported program" distinguishes the first shared-quantizer
coupling from the retained final score interaction and later residual/FFN-path
combination. It includes matched rescue/reproduction controls, the valid but
wrong-type nested question, numerical-domain failures and the small paired
confirmation scope. The abstract, contributions, limitations, conclusion and
reproduction notes reflect these results. Working-paper Section 5.5 contains the
longer account and links to every evidence archive. These are documentation
updates; no checkpoint, experiment or proof was rerun.

The 63-bit-default update preserves that historical evidence and reports five
separate valid CPU intervention reruns. Both paper versions distinguish the
new 6,017,537-gate inline program from the 5,908,241-gate program used for the
original timings, GPU/browser comparisons and STARK proofs. Current and
historical manifests are separate; the regenerated provenance belongs to the
new program hashes. No retraining or new GPU/STARK result is claimed.
