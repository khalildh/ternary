# An LLM agent as one clocked circuit (paper draft)

`main.tex` + `refs.bib`: the submission-shaped version of [../recurrent_reglu.md](../recurrent_reglu.md) (the long
working paper, where every number is cited to a report in the repository), framed around ticks: the agent as one
clocked circuit, exact across executors, and proved tick by tick (`docs/wire_stark.md`, "Per-tick proofs").
Red `\tbd{}` marks numbers from the full 55-tick leaf proof run, filled in when it finishes, and authors.
Build: `tectonic main.tex` (or `latexmk -pdf main.tex`; not installed on the Mac).
