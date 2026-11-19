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
