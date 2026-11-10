# Concept-space memory prototype

This is a small, reproducible test of the word-position-sentence idea. The input has 18 deliberately patterned four-token sentences. Each token occurrence is recorded with its sentence ID and position. Every sentence contributes its two-, three-, and four-role prefixes to one arity-tagged sparse tensor store. For each prefix, any one role can be queried from the others. An exact incidence index keeps every supporting sentence and every valid stored answer.

Token codes are **derived from observed contexts**, unlike the earlier random codes. For each occurrence, the code learner counts the token's position and the other words at their positions. It projects those count profiles to width 64 and retains five signed trits. When two tokens have identical profiles, one active coordinate is changed to keep their codes distinct. Seed: 20261109; 100 sparse matchings per prefix association.

## What happened

- `fox` and `wolf` have identical context profiles in this designed corpus (cosine similarity 1.0); their codes share four of five signed trits. `rabbit` and `hare` behave the same way. `fox` and `runs` share only one signed trit.
- For the **observed** gap `the red ___ runs`, the exact index returns both `fox` (sentence 0) and `wolf` (sentence 4). The tensor's single readout returns `fox`.
- Five **unseen combinations** were queried, such as `the quick ___ runs` and `the white ___ hides`. No full sentence matching those patterns was stored. The context-profile ranker put the intended two-token group first in all five designed cases. The tensor's single answer was in that group in four of five; for `the timid ___ hops`, it returned `fox`.
- Across *all* stored prefix/target queries, the tensor's single decoded token belonged to the exact answer set in 18/36 two-role queries, 38/54 three-role queries, and 58/72 four-role queries. The exact index enumerates the stored answer set by construction.

The central tradeoff is visible here: sharing code coordinates gives related words similar representations and permits some recombination, but it increases interference when the tensor tries to emit one exact word. The occurrence index preserves the sentence-level evidence and all answers. The concept-profile ranker uses word-position co-occurrences; it is not a trained language model, and the five unseen patterns were hand-designed for this toy corpus. This is a demonstration of the mechanism, not a generalization benchmark.

The physical counter payload across the three arities is 36,427 bytes before Python or index overhead. There are 4,679 occupied tensor cells in total. The JSON output includes the full occurrence map, per-arity cell counts, profile similarities, gap results, and all five unseen queries.

## Reproduce

From the same directory as the code and corpus, with NumPy installed:

```sh
python concept_space_memory.py --corpus concept_space_corpus.txt --output concept_space_results.json
```
