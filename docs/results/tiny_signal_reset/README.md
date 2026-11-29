# Controlled small-signal / large-distractor results

Complete 12-step trajectories pooled over three seeds, 384 odd-parity nuisance cases each. Each codec has eight codes. This is engineered codec-input geometry, not a newly trained natural representation.

| Amplitude | Method | Reset 1 | Reset 2 | Reset 4 |
| ---: | --- | ---: | ---: | ---: |
| 0 | behavior_perceptron | 1056/1152 | 1152/1152 | 1152/1152 |
| 0 | behavior | 1152/1152 | 1152/1152 | 1152/1152 |
| 0 | raw_sse | 1152/1152 | 1152/1152 | 1152/1152 |
| 0 | raw_validation | 1152/1152 | 1152/1152 | 1152/1152 |
| 0 | standard_sse | 1152/1152 | 1152/1152 | 1152/1152 |
| 0 | standard_validation | 1152/1152 | 1152/1152 | 1152/1152 |
| 0 | whiten_sse | 160/1152 | 200/1152 | 328/1152 |
| 0 | whiten_validation | 112/1152 | 320/1152 | 504/1152 |
| 256 | behavior_perceptron | 1152/1152 | 1152/1152 | 1152/1152 |
| 256 | behavior | 1152/1152 | 1152/1152 | 1152/1152 |
| 256 | raw_sse | 372/1152 | 373/1152 | 562/1152 |
| 256 | raw_validation | 318/1152 | 329/1152 | 528/1152 |
| 256 | standard_sse | 396/1152 | 396/1152 | 578/1152 |
| 256 | standard_validation | 270/1152 | 276/1152 | 478/1152 |
| 256 | whiten_sse | 158/1152 | 194/1152 | 364/1152 |
| 256 | whiten_validation | 160/1152 | 297/1152 | 403/1152 |
| 16384 | behavior_perceptron | 1152/1152 | 1152/1152 | 1152/1152 |
| 16384 | behavior | 1152/1152 | 1152/1152 | 1152/1152 |
| 16384 | raw_sse | 186/1152 | 186/1152 | 337/1152 |
| 16384 | raw_validation | 186/1152 | 186/1152 | 337/1152 |
| 16384 | standard_sse | 344/1152 | 346/1152 | 518/1152 |
| 16384 | standard_validation | 344/1152 | 346/1152 | 518/1152 |
| 16384 | whiten_sse | 117/1152 | 217/1152 | 349/1152 |
| 16384 | whiten_validation | 144/1152 | 252/1152 | 341/1152 |

`behavior` uses an exact behavior-group mean classifier; `behavior_perceptron` uses the previous-style linear integer perceptron with a 500-epoch budget. `*_sse` selects the unsupervised fitting-error winner; `*_validation` uses even-parity task validation before odd-parity evaluation.

## Encoder fitting and measured distance contrast

| Seed | Perceptron epochs at amplitudes 0 / 256 / 16384 | Signal-flip squared distance | Large nuisance-flip squared distance |
| ---: | --- | ---: | ---: |
| 0 | 1 / 1 / 1 | 94144 | 34359738368 |
| 1 | 1 / 1 / 1 | 177216 | 34359738368 |
| 2 | 1 / 1 / 1 | 184960 | 34359738368 |

[Protocol and limitations](../../tiny_signal_reset.md). All records retain failures, all restarts, validation scores, encoder fitting errors, source hashes and frozen checkpoint hashes.
