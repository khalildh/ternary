# Permissionless Training Campaigns and Compute Rewards

**Technical white paper · Version 1.0 · November 29, 2026**

Anyone may propose a model and a training regime for free. Proof-of-work participants decide which improvements the network will buy and how much issuance each objective can receive. Compute providers earn newly issued coins when they deliver a reproducible improvement under an approved contract. Multiple model families can earn in the same round.

## Abstract

Anyone may propose a model and a training regime. In the proposed network, proof-of-work participants choose which improvements to fund, and compute providers can earn newly issued coins for delivering them. A campaign owner can earn on the same terms by training. The owner can also publish a campaign without financing its rewards.

A local experiment connected shared training to payment. Two workers trained disjoint shards of a handwriting classifier. The chain verified both updates, their exact merge and a gain of 271 correct answers on 1,797 test digits. Each worker received 271 newly issued test units. A second contract paid an archive host from fees on transfers of those units. Its fixed one-unit daily payment was tested over 30 simulated days. Section 33 proposes sharing a percentage of each day’s fees instead. That rule awaits implementation and testing.

Three questions determine what this result means. **Accounting security** asks whether the contract paid the right people the agreed amounts. **Allocation authority** asks who chose the benchmark and authorized the budget. **Economic value** asks who benefits when the model improves on that benchmark. The local chain demonstrated the first. The proposed network assigns the second to proof-of-work participants. The third still depends on their choice of useful objectives and on demand for the resulting models.

### What earns a coin

The provider and a verifier should be able to calculate the same payout from the same record. The proposed price is the lesser of the remaining approved budget and the agreed rate times the positive gain above the highest score already rewarded on that evaluation track. At launch a track starts at an independently checked baseline. The ledger records paid jobs across campaigns. Launching another campaign on the same track carries the score forward. A provider knows the price in advance and bears the risk that its training falls short.

A vote to admit an evaluation contract is distinct from a vote to fund it. In the prototype, admission requires two-thirds of the greater of the epoch’s credited work and a preset epoch work target. A work ticket may endorse several contracts but directs its budget share to just one. Participants can therefore agree that several objectives are eligible while funding different models. Two-thirds is an experimental choice. More than one-third of the relevant work can block admission, including for a worthwhile niche model.

One CPU round trained an integer classifier on 3,823 handwritten digits. Of 1,797 test digits, the two listed baselines identified 1,386 and 1,605 correctly. Training raised the score to 1,686. Seven of ten equal-difficulty tickets admitted and funded the contract, giving it a cap of 700. At five units for each of 81 additional correct answers, the trainer earned 405 test units. Of the epoch’s 1,000 units, 595 stayed unissued. A separate verifier process reproduced the weights, score and entitlement from the transcript and a pinned pre-training assignment. [UCI handwriting dataset](https://archive.ics.uci.edu/dataset/80/optical%2Brecognition%2Bof%2Bhandwritten%2Bdigits)

A second key copied the finished weights and signed a claim before payment. Verification rejected it because the prior assignment named the original key. After payment a separately signed assignment for the same job earned zero. In a quiet epoch, three tickets could not approve a renamed objective against a target of ten. Giving that objective seven of ten tickets did approve it. These tests assume agreement on the prior assignment and use a local payment record. They exercise one round. The public test data and two baselines demonstrate reproducible settlement. They cannot establish new scientific value or resistance to benchmark gaming.

[Reproduce the handwriting training round](../experiments/score_proof/handwriting/README.md)

## 1 Purpose and boundaries

The network supports many independent models. A campaign owner chooses the architecture, dataset, optimizer, training objective, update aggregation and checkpoint adoption policy. A provider chooses which compatible campaigns to serve. The protocol does not rank every model, require a single curriculum, or decide that one training objective is more deserving than another.

The native issuance pool rewards accepted compute contributions. Merely uploading a model, creating a campaign, holding coins, or obtaining a good benchmark score does not qualify for that pool. Optional customer payments may supplement provider rewards, but issuance does not require a sponsor to fund every assignment.

The target is broad participation rather than identical earnings per person. A small device can contribute smaller jobs; a larger device can earn more by completing more eligible work. Compatibility, verification costs, bandwidth and hardware efficiency still limit participation. No allocation formula makes an unsuitable device capable of training an arbitrary model.

Bitcoin provides the precedent for protocol-defined issuance rewarding computational participation. Here the objective is to connect rewarded work to independent training campaigns. Bitcoin also uses work to secure its ledger; that property is separate and is not inherited merely by issuing coins for training. [Bitcoin whitepaper](https://bitcoin.org/bitcoin.pdf)

## 2 Participants and layers

| Participant | Function | Basis for training issuance |
| --- | --- | --- |
| Campaign owner | Publishes the model, data commitments and training rules | None from ownership or registration |
| Compute provider | Executes assigned training transitions and delivers evidence and outputs | Accepted work credits |
| Verifier or prover service | Checks or constructs execution evidence | No automatic training issuance; service fees or explicitly allocated provider revenue |
| Storage provider | Makes committed inputs and outputs retrievable | Contracted service fees |
| Ledger participant | Orders commitments, resolves claims and prevents duplicate settlement | Depends on the settlement protocol; distinct from the training issuance pool |

The same entity can perform several roles, but each claim must identify the service actually provided. Owners may train their own models and earn as compute providers. Multiple wallets do not establish independent operators, and multiple signatures do not establish independent verification. [Douceur, The Sybil Attack](https://www.microsoft.com/en-us/research/wp-content/uploads/2002/01/IPTPS2002.pdf)

```mermaid
flowchart TD
  A[Independent campaign owners] --> B[Committed campaign manifests]
  B --> C[Provider selected training assignments]
  C --> D[Outputs and execution evidence]
  D --> E[Correctness and work verification]
  E --> F[Accepted contribution ledger]
  F --> G[Epoch rewards to compute providers]
  E --> H[Campaign specific merge and evaluation]
  H --> B
```

Campaign adoption and reward settlement are separate decisions. The original completion-price design in Sections 3–7 pays for fulfilling an assignment. The progress contracts recommended in Section 29 pay for verified gains under terms fixed before training. In the shared round in Section 32, both workers’ payments depend on the score of the merged checkpoint.

## 3 Why participant count and job count do not work

Suppose an epoch offers 100 coins and initially has ten equally represented participants. If one operator adds ninety identities, it controls ninety-one of the resulting hundred identities and receives ninety-one coins under equal-per-identity allocation. No additional computation is required. A fixed budget limits inflation but does not make its distribution resistant to manipulation.

Equal capacity per campaign has the analogous defect. With nine honest campaigns, an owner that registers one hundred campaigns receives 100/109 of the capacity if every registration gets an equal share. Splitting one campaign into many jobs can produce the same distortion when job count is the scheduling unit.

Consequently, the network must not use raw identity count or registration count as economic weight. The relevant sets are finite, admitted assignments and accepted contributions during a defined epoch—not all possible jobs. Admission rules must bound metadata, storage and verification load without interpreting the number of registrations as evidence of demand.

Equal shares remain useful inside a provider's voluntarily chosen set of campaigns. They are a local scheduling preference, not a permissionless global entitlement.

## 4 Campaign commitments

A campaign manifest commits to the training program and its execution semantics; the initial model and optimizer state; input data roots; pseudorandom generator and seed rules; allowed update files; job dependency graph; resource bounds; aggregation procedure; quality evaluation policy; and input and output availability requirements. It also identifies the supported execution and work-measurement profiles and the applicable versions of both.

The optimizer state is part of the training state. Weights alone are insufficient to reproduce momentum, accumulators, counters and other history-dependent updates. Rounding, overflow, saturation, reduction order and stochastic operations require explicit semantics. Host capabilities such as files or network access must either be excluded from a job or represented by committed inputs; uncontrolled external responses cannot be silently included in an allegedly deterministic proof.

Owners sign manifests and may publish new versions. Changes apply to future assignments. An owner cannot retroactively alter the data, verifier, adoption criterion or provider reward conditions after work starts. Any change that affects training state produces a new committed branch or successor version.

Permissionless registration means that no committee chooses which model owners may submit. It does not mean every arbitrary binary automatically qualifies for subsidized work credits. A campaign must use a supported verification and measurement profile. Unsupported programs remain possible private computations until an appropriate profile is implemented and reviewed.

### Acceptance predicate

For program P, committed input state X_in, assigned data D and specified seed s, the execution statement is:

```math
X_{\mathrm{out}}=F_v(P,X_{\mathrm{in}},D;s)
```

A contribution is accepted only if its assignment is valid and unspent, its required inputs and outputs meet the availability policy, its execution evidence establishes this relation, and its work evidence justifies q_j under the pinned meter. The evidence may share machinery, but both claims must be established. The execution and work statements must bind the same program, operands, state transition, assignment and recipient; a difficult unrelated computation cannot stand in for the campaign's training work. Quality-gate approval is not part of this base reward predicate.

## 5 Assignment and contribution lifecycle

An assignment binds the campaign version, parent state, data slice, training program, random seed rule, resource limits, provider key, execution deadline, evidence deadline, accounting epoch and unique assignment identifier. Its identifier is derived from a canonical serialization with explicit network and protocol domains.

Assignments follow a public state machine: available, reserved, submitted, under verification, accepted or rejected, and settled. Expiration and cancellation are explicit terminal or reassignment transitions. A replacement reservation uses a new attempt identifier. Late submissions are handled by the originally published rule rather than an operator's discretionary decision.

Providers submit a commitment to outputs and execution evidence before revealing material that another claimant could copy. The eventual claim binds the provider key and assignment. This prevents payment redirection and receipt replay; it does not prove which physical machine executed the job or prevent outsourcing. A mere change of nonce or wallet is also insufficient to establish fresh work.

The protocol credits only one payable delivery for an ordinary assignment. Deliberately replicated verification jobs must be separately labeled, budgeted and accounted for; a replica cannot present itself as another independent training advance. Accepted contributions include output roots, evidence references, measured credit, recipient and a unique spent marker.

Inputs must be available before providers incur substantial work. Accepted outputs must be retrievable for the campaign's declared retention window. A hash commitment establishes identity, not availability. Providers need an availability mechanism with explicit replication or challenge assumptions, and an owner's refusal to acknowledge a retrievable output must not veto a valid claim.

## 6 Original work-credit allocation

Accounting epochs belong to the network, not to individual campaigns. Creating another campaign or declaring more local training rounds does not create another issuance budget. Let B_e be the maximum native issuance for network epoch e, T_e > 0 its work-credit target, and A_e its finalized eligible contributions. B_e and T_e are fixed before the epoch and cannot be selected by claimants. Each contribution j has a nonnegative, independently verified work credit q_j and one reward recipient. When multiple roles are paid for a job, they partition its entitlement rather than duplicating it.

```math
Q_e = \sum_{j\in A_e} q_j
```

```math
R_{i,e}=\left\lfloor B_e\frac{\sum_{j\in A_e:\,\mathrm{recipient}(j)=i}q_j}{\max(T_e,Q_e)}\right\rfloor
```

If Q_e is zero, the epoch mints nothing. Unused issuance is not silently accumulated into a later jackpot. The schedule B_e is committed by protocol rules; whether it declines, terminates or has a perpetual tail is a separate monetary-policy choice. No numerical supply schedule is assumed here.

An epoch closes only after its submission and evidence rules determine the eligible set. Verification delay must not let a verifier move work to a more profitable epoch at will. Jobs bind an accounting epoch and known deadlines; bounded jobs reduce the chance that a provider finishes substantial work too late to claim. Challenge periods delay final settlement rather than leaving the denominator permanently mutable.

For integer token amounts, a conservative implementation rounds down each canonical contribution's allocation and leaves the residual unminted. It must not distribute rounding leftovers through a per-wallet lottery or identity-sensitive rule. Claims are authorized against a publicly checkable allocation root; a Merkle inclusion proof establishes membership in that allocation, not the correctness of the computation or of the allocation root itself.

Providers can estimate earnings, but a proportional pool cannot promise a fixed coin payout per job before total eligible work is known. A fixed-price customer payment is a different contractual component.

## 7 Properties of the allocation rule

**Budget conservation and payout cap.** Total rewards never exceed B_e. Before rounding, issuance is B_e min(1, Q_e/T_e), so low participation leaves allowance unissued. Every coalition's payout is at most B_e/T_e times its combined credits, independently of honest participation. Epochs with no accepted work issue zero.

**Identity splitting invariance.** If a provider divides unchanged accepted work x into x_1 through x_k with the same sum, its combined ideal reward remains B_e x / max(T_e, Q_e). Rounding separate rewards down can only reduce that total. This property assumes the split does not create extra credit, admission priority, proof subsidies or scheduling entitlements.

**Job splitting invariance.** The same argument applies to partitioning an unchanged job only when work credits are additive and the canonical segmentation rules preserve the total. A fixed bonus per job would violate this property. Rounding down separate claims can reduce a split payout; it cannot increase it for the same denominator and additive credits.

**No reward for listings.** An unexecuted campaign, an idle connected device and an unverified upload have zero credit.

**Model neutrality.** Two contributions with equal eligible credit receive equal base issuance, regardless of model owner or benchmark rank. This is neutrality with respect to learning objectives, not a claim that all hardware or workloads have equal physical costs.

These are accounting properties conditional on trustworthy q_j. They do not establish that a provider's claimed work occurred, that it was expensive, or that it was socially useful.

## 8 Measuring work under freely chosen regimes

The protocol must distinguish three statements: an output is correct for specified inputs; a prescribed computation was executed consistently; and obtaining an accepted certificate required substantial fresh computational effort. These statements are not interchangeable.

A transparent reference meter could score canonical execution operations:

```math
q_j^{\mathrm{ref}}=\sum_{k=1}^{m}\alpha_{k,v}n_{j,k}
```

Here n_j,k is a verified count of primitive k, and alpha_k,v is a published weight under meter version v. Relevant primitives include integer arithmetic at specified widths, matrix operations of specified shape, and explicitly metered memory operations. Counts come from an authenticated execution trace or an equivalently sound proof, never from a worker's telemetry. Meter versions remain fixed for existing assignments.

This measures prescribed reference work, not electricity consumption, GPU occupancy, ownership of hardware, or an unconditional lower bound on computation. Dense multiplication on zero matrices, repeated cached inputs, dead computation, artificial loops and cheap structured tensors expose the difference. A provider may compute the required result more cheaply than the reference count suggests. Proof generation may constrain some shortcuts, but its cost cannot simply be assumed proportional to the training trace.

Two kinds of optimization must be separated. Faster kernels for the same workload are desirable. Choosing trivial workloads to obtain disproportionately high subsidies can undermine the allocation across real training tasks. Static graph cleanup and bans on obvious padding reduce simple abuse but do not establish a universal hard-work guarantee.

For unrestricted owner-chosen inputs, a promising alternative to estimating each input's natural difficulty is to make the work certificate itself resist shortcuts. Komargodski and Weinstein's cuPOW proposal adds reversible low-rank noise and uses a prescribed matrix-multiplication transcript. The final noisy product alone is insufficient: easy inputs still permit low-rank shortcuts. The claimed efficiency and security depend on the construction, parameters and transcript-unpredictability assumptions; they are not a measured budget for Tern. The basic verifier recomputes work; succinct verification requires an additional proof system. This review examined arXiv v4, dated November 13, 2025, and the December 8 IACR revision, obtained through its OpenCryptology mirror. The relevant security passages retain the hardness assumption; normalized text comparison found only the arXiv version stamp difference. [arXiv version](https://arxiv.org/abs/2504.09971v4), [IACR record](https://eprint.iacr.org/2025/685).

The launch condition for a permissionless issuance system is therefore stronger than reproducing model updates: its selected work meter must survive adversarially chosen programs and inputs. Until that condition is established, reference-meter rewards describe an experimental subsidy policy, not secure proof of physical work.

### A candidate certificate meter

The following is our proposed adaptation, not a security result from the source paper. A campaign remains free to choose its model and training objective, while the network fixes eligible arithmetic profiles, challenge rules and certificate accounting. Owners receive no issuance for registration. Providers earn credit only when a work certificate and the associated campaign transition both pass verification.

Under this route, an identity product need not receive tiny credit merely because its useful answer is easy. Its certified, noise-wrapped computation would be expensive under the chosen hardness assumptions. Credit would purchase that computation, not the intrinsic difficulty or usefulness of the original answer. A worker who can produce the required certificate cheaply still breaks the meter. This is a different design from identifying easy matrices and discounting them.

Use the Section 6 fixed issuance pool with q_j supplied by a versioned certificate profile: arithmetic domain, dimensions, noise rank, transcript granularity, security parameters and verification policy. A profile is not safe merely because it counts multiply-adds. Credit must be justified against the cheapest credible adversarial certificate algorithm, including amortization across jobs. Hardware throughput and energy remain implementation-dependent; a certificate is not a measurement of joules.

For the complete-transcript route, settle one valid, available training transition per canonical task. Deduplicate using the committed campaign, input state, data position, operation or transition index and protocol version; changing a wallet, lease or outer job label cannot create additional entitlement. Bind the recipient in the assignment and settlement evidence so another party cannot redirect a copied proof. A challenge must be unpredictable when the relevant task is fixed, and freshness must not allow repeated payment for the same transition.

Bitcoin-style threshold shares are a separate extension. A hash lottery changes reward variance and requires a proof that success probability tracks work across all supported shapes and parameters. Paying by raw successful-share count across unequal difficulty levels is invalid. In particular, do not assume that hashing any selected intermediate has the full transcript's hardness. Challenge grinding, shared prefixes and selective stopping require analysis before such shares can replace complete certificates. This draft does not assign a numerical exchange rate or claim that extension is secure.

## 9 Deciding which campaigns receive compute

Reward allocation and work scheduling solve different problems. The reward formula divides a fixed budget after eligible work is known. It does not assign providers to campaigns or guarantee that a new campaign receives capacity.

The proposed default is provider-directed scheduling. Providers select campaigns, publish preferences or accept assignments from a selected pool. Campaigns compete on compatibility, expected reward per cost, optional customer payments, scientific interest, data accessibility and the provider's desire to train that model. A provider can support its own campaign without special privilege.

A pool may distribute its voluntarily delegated capacity across campaigns according to explicit resource weights and compatible device capacity. Multi-resource fairness methods such as Dominant Resource Fairness offer a useful scheduling reference because memory, compute and other bottlenecks differ. Such a scheduler still needs an independently justified set of entitlements; giving each newly created identity equal weight would reintroduce the original attack. [Ghodsi et al., Dominant Resource Fairness](https://www.usenix.org/legacy/events/nsdi11/tech/full_papers/Ghodsi.pdf)

Guaranteed capacity requires a scarce allocation mechanism, such as purchased reservations or a bounded credit budget. Those credits need not determine who receives issuance; they determine which work a provider agrees to undertake. Splitting one credit budget across many campaigns must not increase its total entitlement.

The design cannot simultaneously offer unlimited free campaign identities, a positive equal guaranteed capacity share for every identity, and resistance to identity multiplication. This is a consequence of the allocation rule: each new identity would create another share. Provider choice preserves open registration without making that contradictory promise.

## 10 Correctness and inexpensive verification

Full deterministic replay is a clear correctness baseline: a verifier reruns the committed transition and compares the output state. It incurs roughly another execution of that transition, plus data movement and checking. Replay demonstrates reproducibility; decentralized assurance additionally requires independent access to the inputs and rules for settling disagreements.

The target network would use proofs or explicitly secured verification protocols that check accepted transitions more cheaply than universal replay. A succinct proof could bind program, inputs, outputs and a work counter. Its proof system must cover the actual arithmetic semantics, including conversion between fixed-width integer operations and proof-field arithmetic. A proof that ignores overflow or quantization establishes a different computation. Proof generation and intermediate-state storage may still cost more than the underlying training.

An alternative is refereed verification: independent executors compare commitments and narrow a disagreement to a disputed operation. Its security depends on an honest challenger or other stated mechanism, adequate data availability, enforceable deadlines and final adjudication. Dispute bisection alone does not eliminate routine replication costs. Gensyn describes this approach and its honesty assumptions. [Verde verification design](https://www.gensyn.ai/research/verde-verification-system-in-production)

Sampling checkpoint transitions can reduce average checking cost, but it is probabilistic and vulnerable if the transcript or challenge process is manipulable. Research has demonstrated low-cost spoofing against particular proof-of-learning schemes; this does not invalidate all cryptographic execution proofs, but it rules out treating plausible training checkpoints as sufficient evidence. [Fang et al., Proof-of-Learning is Currently More Broken Than You Think](https://arxiv.org/abs/2208.03567)

In the ideal architecture, providers may outsource proof construction while binding the claim to their chosen recipient. This improves device access but creates prover-service costs and concentration risks. Fees to proof and verification services come from a declared provider fee or separately funded service contract. Verification work does not automatically mint another training reward for every reward it checks.

## 11 Exact integer execution and Tern

Tern's integer execution can make campaign semantics precise across devices when the complete supported operation set behaves identically. Quantized or ternary weights can also reduce portions of model storage. Neither property automatically makes proof generation cheap: training still includes activation state, gradients, optimizer state, normalization, attention and data access.

A suitable Tern execution profile would commit both the inference components and the training machinery. The proof boundary must include actual learned-state updates, not only the compiled actors or skills invoked by a decoder. Dynamic execution requires bounded state transitions and authenticated control flow. GPU kernels must implement the same arithmetic relation as the verifier.

The existing project offers a limited engineering example. A MacBook and iPhone trained separate nine-step shards from a common checkpoint; the host's native replay matched all 435 output files for each device. The merged candidate's mean held-out loss across eleven equally weighted families fell from 3.088648 to 3.041219, while dictionary and language regressions caused the quality gate to retain the previous checkpoint. These are internal pilot measurements, not a decentralized adversarial evaluation or a generated tool-use success benchmark.

The underlying saved receipt has SHA-256 f8b86773b25b80824ed3c4d4d12a85e30583db07724b0027b0745c1d32953003. The receipt was inspected locally for this draft; the hash is a provenance commitment, not a public proof or a claim that the artifact has been published. The experiment supports exact cross-device replay and the separation of valid work from checkpoint adoption. It does not establish a secure work meter or economical cryptographic verification.

### Proposed matmul integration

The inspected Tern source at commit `14cbc506deaf880791cae536a5f3df207b9c733c` defines fixed-point training with int16 master parameters, int8 matrix copies, wider accumulators, rounded shifts and saturation. Its Metal GEMM also documents fixed-width wrapping behavior. This is not an all-ternary arithmetic system. Those explicit semantics provide a useful verification target, but a finite field is not interchangeable with a machine-integer ring. [Integer training reference](https://github.com/khalildh/ternary/blob/14cbc506deaf880791cae536a5f3df207b9c733c/tern/intref_hybrid.py), [Metal GEMM](https://github.com/khalildh/ternary/blob/14cbc506deaf880791cae536a5f3df207b9c733c/tern/metal/igemm.metal).

Our proposed integration places the certificate wrapper around the exact raw dot product. It applies to eligible forward and backward matmuls; it does not change the training objective or insert noise into learned activations.

1. Commit the campaign program, input checkpoint, data position, random-number state, arithmetic profile and canonical operation identifiers. Bind the actual operands to that execution through the transition verifier.

2. Derive domain-separated noise from the fresh public challenge and committed task and operands. A worker must not substitute unrelated matrices to earn credit.

3. Compute the prescribed noisy matmul and its intermediate accumulator transcript in the approved field.

4. Remove the noise, recover the exact signed product, and apply Tern's original rounding, scaling, wrapping or saturation in the specified order.

5. Continue the training transition, publish its output commitment and availability evidence, and submit both work and execution evidence.

6. Settle to the assigned compute provider once. Campaign checkpoint adoption remains a separate quality decision.

### Exact recovery before rounding

For a proposed rectangular extension, let A have shape m by k and B shape k by n. Choose factors E_L of shape m by r, E_R of shape r by k, F_L of shape k by r, and F_R of shape r by n. The following identity holds over a field; using it does not establish transcript hardness for these dimensions.

```math
E=E_L E_R,\qquad F=F_L F_R,\qquad C'=(A+E)(B+F)
```

```math
C=C'-(AF_L)F_R-E_L\bigl(E_R(B+F)\bigr)=AB
```

For bounded signed inputs with absolute limits a and b, each exact dot product is bounded by kab. A prime p greater than 2kab permits unique centered recovery of that product from its field residue. All masked operations must be genuine modular operations; ordinary hardware overflow is not modular reduction by p. Where a single convenient field is insufficient, multiple fields and reconstruction are a possible implementation route, with additional cost and a new security analysis. Restricting masks to small ternary values to preserve a fast kernel would change the noise distribution and cannot inherit the paper's assumptions automatically.

If the original operator intentionally wraps, reconstruct its required result and then reproduce that wrapping explicitly. If it rescales or saturates, recover first. For example, A=B=2 and E=F=1 give noisy output 9 and correction 5, recovering 4. Clipping 9 to 5 before removing the correction instead returns 0. The same issue applies to quantization and rounded shifts.

A small standalone CPU algebra check during this review recovered the direct product in 200 of 200 randomly generated rectangular cases over prime 2,147,483,647, using rank 2, dimensions 2 through 8, signed input bounds 127 and random seed 685. This checks only the recovery identity. It did not execute Tern's trainer, implement a cryptographic transcript, test attack resistance or measure GPU overhead.

### Transcript and execution evidence

An implementation needs a canonical sequence of intermediate tile accumulators, including reduction order, tile coordinates, arithmetic encoding and domain separation. Hashing only the final product discards the property this construction is intended to use. GPU tile sizes may differ internally, but the certified intermediate values must match the profile. Existing GEMM kernels cannot be assumed to expose them for free.

The proposed certificate must establish the required noisy transcript; the training verifier must additionally bind its recovered result to the actual forward or backward operation and the resulting checkpoint. The latter includes nonlinearities, normalization, gradients, optimizer updates, random draws and any actor or skill state affecting execution. A worker cannot earn a training reward by producing an unrelated hard matmul. A correct transcript alone does not establish that a useful output was delivered or that a full training step followed it.

For a public network, native replay is a reference verifier rather than a cheap decentralized settlement mechanism. A succinct proof could combine the transcript relation and the execution relation, but proof generation, data availability and verification economics must be measured. A full transcript, a hash commitment to it, and a sound proof about it are three different artifacts. A commitment alone does not establish correctness or expended work.

### Cost model and practical constraints

Our elementary cost estimate for the rectangular recovery above, reusing the generated F, is roughly 2r(mk+kn+mn) extra scalar multiply-accumulates for mask construction and removal, in addition to the masked mkn product. This excludes randomness generation, additions, modular reduction, hashing, proof generation, transfers and reconstruction. With square dimensions s, that arithmetic ratio is approximately 6r/s. It is an algebraic planning estimate, not a GPU speed prediction or a secure choice of r.

A complete r-by-r tile transcript contains mkn/r intermediate field elements when dimensions are divisible by r. Streaming those elements into a hash can avoid retaining all of them, but still incurs hashing and movement costs and does not by itself supply succinct verification. Small r lowers mask overhead while increasing transcript traffic; security requirements also constrain it. Padding and splitting must not create additional rewarded work.

| Tern property | Consequence for the proposed wrapper |
| --- | --- |
| Int8 or ternary operands and specialized kernels | Uniform field masks destroy the original low-bit representation; throughput and memory advantages may be lost. |
| Rectangular products and small token batches | The square-matrix asymptotic overhead may be misleading; measure actual layer shapes. |
| Paged mobile execution | Additional field buffers, transcript handling and proving may exceed the working-set budget. |
| Repeated weights and shared state | Public commitments may be cached; challenge-dependent work and reward credit must not be reused without an amortized security analysis. |
| Rounded and saturating training arithmetic | Recover exact raw products before applying the original semantics. |
| Actors, skills and nonlinear operations | Their execution remains part of correctness even when only eligible matmuls earn work credit. |

The target is one training execution that also generates work evidence, not an unrelated mining workload next to training. The isolated CPU prototype measurements in Section 19 show substantial overhead; optimized native, Metal and WebGPU certificate implementations remain unmeasured. Keep the ordinary fast trainer as the comparison baseline; comparing only two field-based implementations would hide the cost of losing low-bit kernels.

## 12 Campaign specific training and model adoption

Each campaign controls its own learning semantics. It may use synchronous gradients, local training followed by aggregation, pipeline stages, reinforcement-learning rollouts or another supported graph of transitions. These approaches cannot share an unspecified universal merge rule.

The demonstrated two-device campaign averages compatible learned training states and then applies a quality gate. That behavior must not be generalized into a rule that arbitrary checkpoints can be averaged. Model versions, tensor meaning, optimizer state, data weighting and local step counts determine whether an aggregation is valid. Independent local updates are not equivalent to the same number of sequential updates.

Under a fixed-completion contract, delivery earns the agreed credit even if the campaign later declines to adopt the candidate. Under a progress contract, a candidate must clear the pre-agreed score threshold to earn training issuance. In either case, the published terms let a provider determine its entitlement independently of the owner’s subsequent adoption decision.

An owner may adopt no candidate, create a new branch, or discontinue the campaign. Existing accepted claims remain payable. Private ownership or licensing of model artifacts is a campaign term, not something token possession automatically grants. A public verification profile needs available inputs; confidential campaigns require a separately specified privacy-preserving mechanism and its associated costs.

## 13 Economic behavior and self directed training

The economic reward is a share of finite issuance, not a guaranteed monetary wage. Let p_e be a hypothetical exchange value per coin, q a provider's credit, Q_- its competitors' credits, f any customer payment, and c its execution, proof, bandwidth, storage and service costs. A simplified participation calculation is:

```math
\Pi(q)\approx p_eB_e\frac{q}{\max(T_e,Q_-+q)}+f-c(q)
```

This is an explanatory model, ignoring integer rounding, not a price forecast. Above the work-credit target, more eligible competing work reduces reward per credit; below it, the rate is capped at B_e/T_e. Faster implementations can improve profitability; the protocol should not reward deliberately slow hardware. Device access, thermal limits, transfer overhead and memory capacity make equal earnings across heterogeneous devices unrealistic.

Owners who supply their own compute receive both a trained artifact and provider rewards. That is permitted by the design. It becomes an accounting exploit only when claimed credit is inflated, reused or acquired under false execution evidence. It can nevertheless create an economic selection problem: miners may prefer campaigns with the lowest cost per credit, including tasks with little outside demand.

If the network refuses to judge learning objectives, it cannot promise that every rewarded computation creates a socially valuable model. Work certificates can establish computational properties; they cannot manufacture demand. Genuine training customers may direct capacity through optional fees, while providers may subsidize models they personally value.

A network with no demand for its coin or services can issue tokens without financing sustainable operation. Long-term support may come from demand for training, compute reservations and other services, but that demand must be demonstrated. A declining issuance schedule also creates a transition problem: provider service payments must eventually replace lost subsidy or capacity may fall.

## 14 Security and failure analysis

| Threat | Required defense or explicit limitation |
| --- | --- |
| Many wallets or campaign registrations | No per-identity issuance or automatic capacity entitlement; additive credit |
| Splitting jobs to collect fixed bonuses | Canonical segmentation and no fixed reward per job |
| Replaying a claim | Unique assignment and certificate spent markers; domain-bound signatures |
| Reusing computation across apparently new jobs | Freshness and work-measurement argument; new IDs alone are insufficient |
| Trivial inputs or inflated instruction counts | Adversarial testing of the meter; execution correctness alone is insufficient |
| Colluding owner and provider | Owner approval cannot authorize issuance; common verification rules still apply |
| Colluding verifier identities | Sound proofs or a stated independent-challenger assumption, not headcount |
| Owner changes rules or rejects valid work | Immutable accepted assignment and execution-based reward eligibility |
| Output withheld after payment | Availability obligations established before final settlement |
| Flooding reservations or proofs | Bounded resources, admission fees or expiring bonds, and inexpensive prechecks |
| Poisoned updates | Verify prescribed execution; malicious owner-chosen data remains an owner policy issue |
| Hidden external state | Committed input transcripts or exclusion from the verifiable execution profile |
| Meter changes during a job | Pin meter version and honor the accepted version through settlement |
| Ledger censorship or reorganization | Explicit finality assumptions, claim deadlines and recovery rules |

Registration fees and reservation bonds are admission controls, not rewards for wealth. Their levels affect accessibility and require analysis. Timeouts should not be treated as proof of fraud: an offline phone, unavailable dataset and forged execution certificate are different failure classes.

Compute providers must sandbox owner-supplied programs, enforce memory and execution limits, and avoid exposing host secrets. A valid proof does not make a malicious program safe to run. Peer-to-peer distribution also needs integrity checks and clear bounds on inputs, outputs and decompression.

## 15 Settlement without agreement on a universal model

The network still needs agreement on balances, spent claims, accepted certificate rules, epoch membership and issuance limits. It does not need agreement on which model to train. Training state is partitioned by campaign; accounting rules are shared.

The white paper treats an ordering and finality layer as an explicit dependency. A contract on an existing ledger can implement native issuance for this network without making training that ledger's consensus mechanism. A sovereign ledger could use a separately specified consensus mechanism. Those choices have different costs, trust assumptions and infrastructure incentives; neither follows automatically from the proportional reward formula.

If training is also intended to secure a Nakamoto-style chain, an additional proof-of-work construction is required. Its analysis must address difficulty, mining across competing histories, precomputation, output reuse and adversarially chosen tasks. A valid training transition or an exact replay receipt is not a substitute for that analysis. The matrix-multiplication construction cited earlier is relevant research, but it does not by itself specify the complete multi-campaign ledger proposed here.

Consensus participants cannot mint training rewards merely for approving another provider. If a separate settlement layer pays validators under its own rules, that is outside this network's training issuance policy and should be disclosed rather than described as payment for model training.

## 16 Worked allocation and verification examples

All numbers in this section are illustrative calculations, not network measurements. In an epoch with 100 coins and verified credits of 60, 30 and 10, providers earn 60, 30 and 10 coins. If the first provider divides its 60 credits among ten wallets or sixty jobs, its total ideal reward remains 60. If a new provider contributes 100 additional valid credits, total credit becomes 200 and the original first provider earns 30 coins. This is dilution by additional accepted work, not by extra names.

For each fixed denominator, integer rounding obeys:

```math
\left\lfloor\frac{B a}{Q}\right\rfloor+\left\lfloor\frac{B b}{Q}\right\rfloor\leq\left\lfloor\frac{B(a+b)}{Q}\right\rfloor
```

Splitting additive credit therefore cannot increase a payout under this rounding rule. This limited property does not cover changed admission priority, meter manipulation or differential verification fees.

For a separate sampling illustration, suppose a committed transcript has 1,000 segments, exactly ten are invalid, thirty distinct segments are sampled uniformly, and checking a sampled invalid segment always detects it. The probability of detecting at least one invalid segment is:

```math
1-\frac{\binom{990}{30}}{\binom{1000}{30}}\approx 0.263608
```

That is only about 26.36 percent. The calculation assumes the invalid positions are fixed before sampling and says nothing about whether the other segments establish a globally valid training trajectory. A few random checks cannot be advertised as full execution verification.

Exact rational calculations checked the reward examples and splitting identities. A small exhaustive arithmetic check also confirmed the rounding inequality for selected positive integer inputs. These checks validate the examples, not the protocol's adversarial security.

## 17 Experiments required to qualify the design

The experimental program should test the assumptions that determine whether public issuance is defensible, rather than merely demonstrate another successful training run.

| Experiment | What must be measured or challenged |
| --- | --- |
| Cross-device execution | Exact transitions across supported CPUs, GPUs, browsers and edge arithmetic cases |
| Meter attacks | Zero, sparse, repeated and structured inputs; dead operations; useless loops; cached states; claimed credit per actual cost |
| Proof economics | Training time, prover time, verifier time, peak memory, proof size and network traffic separately |
| Identity and job multiplication | Hold actual work constant while changing wallets, campaign count and segmentation |
| Claim lifecycle | Duplicate settlement, expired leases, reassignment races, late evidence and cross-network replay |
| Verifier adversaries | Collusion, challenge withholding, selective delay and denial-of-service costs |
| Open scheduling | Campaign diversity, provider concentration, waiting time and starvation under self-directed mining |
| Campaign utility | Learning curves and cost per accepted checkpoint, measured separately from correctness |
| Output availability | Recovery after owner disappearance, provider departure and partial storage failure |
| Subsidy economics | Sensitivity to issuance, provider costs, optional customer payments and coin value assumptions |

Publish adversarial workloads as well as normal training workloads. Compare total system compute with conventional training; universal replay can make correctness easy to demonstrate while consuming the apparent outsourcing benefit. Optimizations must be evaluated for both honest execution and the cheapest accepted adversarial strategy.

No positive simulation result establishes a cryptographic lower bound. Formal analysis, reproducible benchmarks and external attack review serve different purposes and should be reported separately.

### Qualification of the proposed certificate path

Qualification should proceed through reproducible CPU arithmetic tests, attack analysis, full-step equivalence and then hardware measurements. Required artifacts are a versioned arithmetic and transcript specification; an independent verifier; adversarial operand and transcript tests; and benchmark reports tied to exact source, parameters and devices.

- Match original products and full training checkpoints exactly, including negative extremes, wraparound, rounded ties, saturation, stochastic rounding and transposed layouts.

- Challenge zero, identity, sparse, low-rank and repeated operands; transcript shortcuts; cross-job amortization; seed grinding; copied certificates; and owner-provider collusion. Passing these tests provides evidence, not a proof of the hardness conjecture.

- Measure mask generation, masked GEMM, recovery, transcript processing, proof generation and verification separately against unmodified Tern. Record peak resident memory, storage traffic, bytes transmitted and useful training tokens per second on CPU, Metal and WebGPU.

- Establish a separate security and credit policy for each permitted shape, field and transcript profile. Test segmentation and padding so an unchanged computation cannot gain credit by repackaging.

- Demonstrate that certificate acceptance binds the actual checkpoint transition and available output. Test rejection of a valid work certificate attached to an unrelated or incomplete training step.

- Keep model quality evaluation separate: arithmetic equivalence should preserve the baseline update, while the campaign decides whether that update improves its chosen metrics.

For the work-certificate path assessed here, production parameters, cross-profile reward weights and mobile proving costs remain open. Sections 32 and 33 report a separate implementation that proves specific classifier updates, evaluation scores and checkpoint openings.

## 18 Decisions and unresolved research

The original work-credit design uses global epochs, open campaign registration, additive credits and immutable assignment terms. Sections 25 and 29 retain open registration and capped budgets while changing what earns issuance. The shared-training test in Section 32 pays for progress against an agreed reference.

The largest unresolved issue is qualifying a work certificate for adversarial, owner-chosen inputs. Transcript-based noisy matmul is now a concrete candidate, with a proposed exact-arithmetic boundary for Tern. It changes the objective from detecting naturally hard inputs to enforcing costly certified computation. Its security assumptions, low-precision overhead, full-transition binding and verification economics remain unresolved; no secure issuance claim follows from the algebraic recovery check.

Other material decisions are the issuance schedule, supported execution profiles, proof or dispute mechanism, settlement layer, availability mechanism, reservation policy and treatment of confidential data. Each has a different security or economic role. None should be presented as settled by the successful two-device pilot.

The strongest defensible end state is a network in which owners freely choose learning objectives, providers choose work, and independent participants can validate both the computation and reward accounting. Equal payment per online identity is unnecessary. Equal guaranteed compute per freely created campaign is incompatible with resistance to registration multiplication. A fixed work-proportional pool is coherent, provided the protocol can justify its work credits.

## 19 Anti farming mechanisms and prototype evidence

The anti-farming requirement concerns a coalition controlling campaign ownership, providers and verifiers. Correct outputs alone do not establish costly computation. Transfers between the coalition's own accounts cancel; its direct token gain is aggregate newly issued rewards minus irreversible token expenditure. Account separation, larger verifier rewards and refundable deposits do not remove this attack.

Three mechanisms have different guarantees. The selected research direction is unpaid, vendor-independent training using cryptographic certificates; funded jobs and attested execution are comparison alternatives. None of the prototypes below establishes secure, efficient issuance for arbitrary training campaigns under the selected requirements.

| Mechanism | Protection | Material limit |
| --- | --- | --- |
| Rewards backed by irreversible burns | Aggregate rewards cannot exceed the coalition's burned coins. | No positive net subsidy; a spender can still disrupt allocation at a loss. |
| Fresh transcript certificates | Intended to require substantial work even on easy chosen inputs. | Depends on a concrete hardness assumption, including attacks across many instances; native performance and succinct verification remain unresolved. |
| Attested execution meter | An approved protected runtime reports only operations it actually executes. | Trusts hardware, firmware and measured software; real hardware validation and cost calibration are required. |

### Accounting bound for funded jobs

Let F_j be the native coins irreversibly burned for job j, and let R_j include every newly issued reward attributable to that job, across all roles. Enforce R_j at most F_j. For any coalition, internal payments disappear from its consolidated accounts, and total minted rewards minus total burns is nonpositive before compute costs. External grants, asset-price changes and sabotage benefits are outside this bound.

An epoch implementation can distribute min(B, sum F_j) proportionally to burns, rounding each payment down. A 20,000-case randomized integer-accounting test checked the issuance cap, burn cap, coalition accounting and job-splitting behavior. The algebra supplies the bound; the test checks the implementation. This is a funding rule for paid training, not a solution to free inflation-funded training.

### Proposed certificate settlement rules

A campaign does not choose the work-credit schedule. The network defines a certificate profile, including field, dimensions, transcript specification and freshness rules. A provider commits to a specific training transition and reward recipient before receiving the applicable unpredictable challenge. Certified operands must come from the committed transition; all accepted outputs must be available.

1. Derive noise using the network, epoch, challenge, arithmetic profile, canonical task, recipient and operator position, together with the operand commitments.

2. Generate the prescribed intermediate transcript, recover the exact product and complete the training transition.

3. Validate both the transcript and the resulting training state. A digest by itself is not a proof of either.

4. Consume the task's settlement identifier once. Display-name changes and additional wallets cannot create another entitlement for the identical registered task.

5. Derive credit from the verified profile rather than a claimant's declared FLOPs. Partition one entitlement among provider and verifiers; increasing verifier count cannot increase aggregate issuance.

A tiny CPU executable specification implements a bounded integer linear-training update with two wrapped products over the field with prime 2,147,483,647. It uses 4-by-4 matrices and rank-2 noise. Its replay verifier checks the entire transition and transcript. All 29 tests passed: exact transitions on dense, zero, identity and low-rank inputs; duplicate settlement; domain and epoch binding; copied claims; altered outputs; inflated claimed work; and verifier fanout.

A subsequent adversarial producer generated the same accepted certificate for an all-zero task using the low-rank factors directly and omitting result recovery. At the toy's 4-by-4, rank-2 setting, its counted scalar multiplications were 112 versus 256 for the straightforward producer, excluding debug checks: 56.25 percent fewer multiplications for the same entitlement. The unchanged replay verifier accepted the attack-generated claim. This is evidence against treating the toy's honest-producer cost as a minimum work cost; it does not refute the paper's asymptotic conjecture. Matching certificates were also tested at sizes 16, 32 and 64 with several ranks. Hashing, additions and memory traffic are excluded from the multiplication-count comparison. The toy profile remains ineligible for real issuance.

A subsequent same-backend CPU experiment evaluated four rectangular or square shapes at ranks 32 and 64. The honest producer and factored zero-input shortcut used the same finite-field BLAS implementation, challenge factors and SHA-256 transcript serialization. Every intermediate prefix was compared exactly outside timing; all timed zero-input producers also returned identical final transcript hashes. Five fresh-challenge repetitions per configuration used randomized producer order. Both dense and zero-input honest producers, recovery-skipping and factored-prefix paths were timed, for 160 timed producer runs.

| Shape m × k × n | Noise rank | Honest zero producer, ms | Factored shortcut, ms | Median ratio |
| --- | --- | --- | --- | --- |
| 128 × 128 × 128 | 32 | 8.61 | 3.33 | 2.59× |
| 128 × 128 × 128 | 64 | 2.48 | 1.30 | 1.91× |
| 313 × 512 × 512 | 32 | 81.52 | 44.34 | 1.84× |
| 313 × 512 × 512 | 64 | 76.09 | 31.37 | 2.43× |
| 313 × 768 × 2304 | 32 | 624.77 | 375.19 | 1.67× |
| 313 × 768 × 2304 | 64 | 393.29 | 206.31 | 1.91× |
| 128 × 6400 × 768 | 32 | 762.81 | 384.72 | 1.98× |
| 128 × 6400 × 768 | 64 | 475.84 | 257.27 | 1.85× |

These are medians on a shared host with substantial sample variation, not isolated performance guarantees. The factored path was fastest by median in all eight configurations; its measured advantage over the honest producer of the same zero-input transcript ranged from 1.67× to 2.59×. This is a concrete implementation comparison, not an upper bound on attacker speed. Arithmetic used one field of prime 65,521 and float64 accumulation within an exact-integer bound, with modular reduction between products. No CRT, native Tern training, succinct proof generation or live settlement was benchmarked. Complete samples and CPU scope are retained in field_shortcut_benchmark_results.json alongside the reproducible script.

#### Smaller-mask frontier and rank-one specialization

A follow-up sweep tested ranks 1, 2, 4, 8, 16 and 32 on 128 × 128 × 128 and 313 × 512 × 512 products, with 130 timed producer runs. Every compared transcript matched. Smaller ranks reduced the counted arithmetic difference between the generic and factored algorithms but did not reliably remove the measured runtime advantage. At rank one the zero-input transcript has the special form C_z = s_z M, where M is one fixed outer product and s_z is a scalar prefix sum. An explicit producer computes M once and scales it for each prefix; three small rectangular or square cases matched every intermediate prefix exactly.

The honest producer was then optimized as well: its rank-one steps use integer outer products instead of general float64 matrix multiplication. Dense-input output and transcript checks matched the original producer. Across seven interleaved repetitions per path and shape, the specialized shortcut remained faster by median: 22.17 ms versus 29.83 ms at 128 × 128 × 128 (1.35×), and 896.03 ms versus 1,088.75 ms at 313 × 512 × 512 (1.22×). These 28 additional timed runs narrow the measured gap relative to the generic baseline, but do not establish a bound on all attackers. Shared-host sample variation remains material.

At 313 × 512 × 512, rank one also expands the field transcript processed by hashing from 4.89 MiB at rank 32 to 156.5 MiB—32 times as much. These are streamed transcript bytes, not required resident memory or network-upload sizes. Thus reducing rank alone is not an established route to both efficient training and near-equal reward cost. Artifacts mask_rank_frontier.py, mask_rank_frontier_results.json and rank_one_optimized_results.json retain the implementations and samples. No parameter in this sweep is qualified for issuance.

These tests establish behavior of the settlement sketch, not computational hardness. The central missing requirement is a concrete bound against adaptive, multi-instance attacks that exploit preprocessing, shared work or cheap chosen inputs. The source paper explicitly distinguishes the simpler main-body definition from stronger streaming and parallel-instance security. A fixed profile reduces calibration ambiguity; it does not supply that missing bound. [cuPOW definitions and construction](https://arxiv.org/html/2504.09971v4).

The toy also omits a real beacon, consensus, signatures on assignments, succinct proofs and denial-of-service-resistant admission. Its verifier repeats the work. Valid-looking but invalid submissions therefore require a bounded, funded admission process or a sound inexpensive proof system before public deployment.

### Proposed attested execution alternative

A hardware-backed path would place the meter and receipt-signing key inside an approved protected runtime. Campaigns could choose models, data and objectives through a sandboxed execution interface, but could not replace the meter, inject arbitrary privileged code or access the signing key. Credits would describe a versioned executed-operation schedule, not owner-declared graph size, elapsed wall time or claimed energy.

The trusted dispatcher must account for the path actually executed. If an approved identity shortcut copies a matrix, it earns copy credits rather than the skipped dense arithmetic. If the runtime executes the full dense kernel on zero inputs, it earns the corresponding credits because that kernel actually ran. Cached results cannot receive fresh-execution credit. Compiler elimination, conditional execution, shared intermediates and fused kernels require accounting after those transformations.

A receipt would bind the fresh assignment, protected session key, meter policy, input state, output state, operation counts and recipient. Ledger consumption prevents replay. Rollback or VM cloning must not let the same completed computation be relabeled as a new assignment; the assignment must be bound before execution, and signed receipts must preserve that binding.

CPU and GPU attestation must cover the complete trust boundary. NVIDIA's documentation states that a successful GPU attestation does not establish the CPU environment or tenant workload, and that measurement coverage differs from software trust. An approved boot and workload-loading chain is therefore essential. The documented GPU route requires supported confidential-computing hardware and configuration; it does not qualify the existing Mac or iPhone browser clients. [NVIDIA trust model](https://docs.nvidia.com/confidential-computing/virtual-machines/threat-model), [GPU attestation prerequisites](https://docs.nvidia.com/attestation/attestation-client-tools-sdk/latest/gpu_and_switch_attestation.html).

A local policy simulation uses real Ed25519 signatures but a mock hardware authority. Nineteen tests passed, covering wrong images, debugging, stale or revoked evidence, unmeasured workloads, forged and modified receipts, replay and reward redirection. An identity shortcut received 144 primitive credits versus 256 for the dense example because part of the arithmetic was skipped. These numbers are toy policy units, not timings or measured economic cost. Hardware isolation, real attestation and the proposed Tern meter have not been validated by this simulation.

This path exchanges cryptographic work-hardness assumptions for trust in the protected implementation and platform. It still requires an audited operation-price schedule; attestations alone do not prove that all operation types cost the same or prevent hardware-specific advantages.

### CPU wrapper measurements

A separate M4 Pro benchmark compared native compiled Tern int8 matmul with a Python wrapper using Tern's exact float64-BLAS reference arithmetic over two small prime fields, 65,521 and 65,519. It generated masks, recovered signed results through the Chinese remainder theorem and optionally streamed the intermediate accumulators through SHA-256. The small-field profile was chosen for experimentation, not qualified as secure.

| Product dimensions | Native Tern median | Rank 32 wrapper with transcript | Ratio |
| --- | --- | --- | --- |
| 313 by 512 times 512 by 512 | 3.44 ms | 159.91 ms | 46.5 |
| 313 by 768 times 768 by 2304 | 10.13 ms | 1144.54 ms | 113.0 |
| 128 by 6400 times 6400 by 768 | 13.97 ms | 1522.72 ms | 109.0 |

All 72 timed wrapped runs across four shapes, three ranks and two transcript modes matched the native output exactly. The three larger rank-32 cases without transcript collection were approximately 25 to 44 times the native baseline. This comparison includes the prototype implementation difference; it is not a lower bound on an optimized native wrapper. Proof generation and verification are excluded. The shared host was busy: baseline rechecks changed by approximately minus 31 to plus 28 percent on the three larger cases.

The experiments support exact arithmetic recovery and expose a substantial implementation cost. They do not establish safe issuance. An inflation-funded, vendor-independent route remains contingent on both a defensible certificate-hardness argument and an economical implementation. Hardware-backed execution is an alternative trust model, not a completed replacement.

## 20 Research direction and issuance security requirements

The selected direction is training without mandatory campaign funding or manufacturer attestation. Campaign owners may choose their models and objectives, but cannot choose the certificate rules or mint rewards merely by registering a task. Burn-funded accounting and attested execution remain comparison cases, not the selected architecture. No current prototype qualifies for production issuance.

### What existing research supplies

[Proofs of Work from Worst-Case Assumptions](https://msabin.github.io/files/papers/BRSV18.pdf) establishes conditional, asymptotic resistance to batching prescribed random challenges. Its Definitions 2.1 and 2.12 concern completing independently sampled instances; transferring that guarantee to selected training jobs requires an additional argument. It provides neither a finite-size price for arbitrary matrix products nor a theorem for this proposed network.

[zkDL](https://arxiv.org/abs/2307.16273) addresses proofs of prescribed training arithmetic. [Verde](https://arxiv.org/abs/2502.19405) resolves execution disagreements with a guarantee conditional on at least one honest trainer. These approaches can help validate updates, but neither alone establishes the cost of a coalition's correctly computed, deliberately easy campaign.

[Proof-of-Learning attacks](https://arxiv.org/abs/2208.03567) motivate avoiding approximate checkpoint histories as evidence of costly work. Exact Tern arithmetic removes tolerance ambiguity, but not valid shortcuts. [Tools for Verifying Neural Models' Training Data](https://arxiv.org/abs/2307.00682) explicitly limits its fixed-data protocol's applicability to online and reinforcement learning; its precommitment argument cannot simply be transferred to campaigns with future unknown data.

The survey [SoK: Is Proof-of-Useful-Work Really Useful?](https://eprint.iacr.org/2025/1814) was also inspected beyond its abstract, including its economic assumptions and design recommendations. Effort equivalence and cheap verification are explicit assumptions there, so its model does not supply our missing adversarial work meter. Its recommendations support seeded tasks, incremental contributions and cryptographic verification. We do not adopt its difficulty-scaling statement unchanged: its Definition 1 gives bit difficulty D = log2(Pτ), whereas Hypothesis 2 states D proportional to P. At fixed interval, expected trial count 2^D—not bit difficulty—is proportional to hash rate P. This algebraic discrepancy limits its use as a quantitative calibration source; it is not a rejection of the survey's qualitative taxonomy.

### Nonlinear noise: a different candidate and an integer-adaptation obstruction

[Pearl’s September 2026 floating-point specification](https://pearlresearch.ai/Pearl_Whitepaper.pdf) proposes quantizing low-rank-noised operands before multiplication and deriving tickets from output tiles. Its security depends on a quantized-subspace hardness assumption. Useful outputs are recovered approximately; the specification does not promise equality with the original integer product. Its arithmetic also uses approved device and quantizer profiles. This is a distinct candidate worth examining, rather than a proof that the earlier exact-field construction is secure.

Our own integer-adaptation experiment used rounding to multiples of four, with ties toward positive infinity. All original operands already lay on that grid. Let X = A + N_A, Y = B + N_B, R_A = Q(X) − X and R_B = Q(Y) − Y. Removing only the original low-rank noise terms leaves the residual R_A Q(Y) + X R_B. Subtracting these two additional products restores AB exactly. They need not retain the original noise rank: ten of 54 sampled residual matrices had full rank, certified by modular elimination. A working correction algorithm is not a proof that its cost is unavoidable.

Across 54 CPU cases spanning sizes 8, 16 and 32, noise ranks 1, 2 and 4, zero and dense inputs, and three seeds, low-rank-only recovery disagreed with AB in every case. Adding the residual corrections restored every result exactly. This demonstrates a semantic obstacle to dropping nonlinear quantization into an exact Tern product; it is not an FP8 conformance or training-quality test.

A second experiment found an explicit shortcut for this integer quantizer. If N = L R has integer rank-r factors, the rounding error of a row depends only on that row of L modulo four. It therefore has at most 4^r row types. An explicit one-hot factorization of those error rows yields Q(N) with factor width at most r + 4^r, regardless of matrix size. Twelve products at sizes 64 and 128 with ranks 1 and 2 matched direct multiplication exactly through these factors. This is an algebraic counterexample to treating nonlinearity alone as a hardness guarantee. It does not apply automatically to Pearl’s FP8 quantizer, noise distribution or acceptance policy.

The implementations and complete results are retained in nonlinear_noise_exactness.py and nonlinear_noise_exactness_results.json. No issuance profile is qualified by these experiments. An approximate training profile would require its own explicit semantics and validation; exact integer training cannot silently substitute approximate recovery.

There is also a narrow algebraic obstruction to disguising this structure with modular representatives. If an entrywise encoding satisfies Q(x) ≡ x (mod M), then Q(E)Q(F) ≡ EF (mod M). For E = E_L E_R and F = F_L F_R, every reduced inner-prefix product can still be computed as E_L (E_R[:, :z] F_L[:z, :]) F_R modulo M. This follows from reduction being a ring homomorphism and holds for composite moduli as well as primes. Therefore changing representatives nonlinearly cannot remove the factorization when the certificate observes only reduced values.

The CPU check used a nonlinear representative map Q(x) = x + M((3x² + 7x + 1) mod 17), moduli 256 and 65,521, and three size/rank pairs. All 64 reduced prefixes matched the factorized computation, despite each unreduced full product differing. Artifacts congruent_encoding_check.py and congruent_encoding_results.json record the check. A certificate that instead commits to unreduced lifted intermediates falls outside this statement and needs a separate work-cost argument; the result is not an impossibility theorem for all exact encodings.

### Proposed quantitative security requirement

Let C be the coalition's total computational cost and W its aggregate accepted work credits over a bounded experiment. Both must use a declared computational model and horizon. Cost includes preprocessing, candidate generation, inspection of discarded challenges, solving, proof generation and any rewarded verification. Work performed once cannot be charged repeatedly merely because several wallets claim it.

The target is E[W] ≤ κ E[C] + ε Wmax, with an explicit finite-size factor κ, failure allowance ε and maximum possible credit Wmax for the experiment. Honest providers must also achieve a stated credit-per-cost rate, so a vacuous bound cannot pass by granting negligible rewards or tolerating enormous attacker advantages. These are proposed qualification criteria, not established bounds.

The adversary controls campaign programs, inputs, starting checkpoints, arbitrarily many identities and all provider/verifier roles within its coalition. It may inspect fresh challenges, abandon jobs, cache intermediates, reuse preprocessing and choose later campaigns adaptively. The guarantee must cover these choices and aggregation across arithmetic profiles. Defining one attempt per wallet does not restrict this adversary.

The bound concerns computational work in the chosen model. It is not automatically a bound on electricity, hardware purchase cost or wall-clock time. A separate analysis must connect accepted credits to the epoch's proportional payout, including adversarial timing and the honest work present in that epoch.

### Selective submission counterexample

Unique payouts and independent randomness are insufficient if easy instances are recognizable. In an illustrative cost model, 10 percent of challenges cost one unit to solve, the remainder cost 10,000, and inspecting any candidate costs one. Completing every assigned challenge costs 9,001.1 units per reward on average. Inspecting candidates until an easy one appears costs 11 units per reward, including discarded inspections: approximately 818 times more rewards per unit of work. Exact rational checks confirm this calculation. These stipulated costs are not measured Tern performance and do not constitute an attack on a cited construction.

### Full masks as a distribution baseline

For fixed operands A and B committed before independent uniform field masks E and F, the matrices X = A + E and Y = B + F are independent uniform matrices. Translation is a bijection, so chosen zero or identity inputs cannot bias this challenge distribution. The exact product is recovered as XY − AF − EY. Local checks covered 240 rectangular and square examples and all 6,561 translations of 2-by-2 matrices over the field with three elements.

This controls the input distribution, not the cost of solving a challenge. The ordinary recovery computes three matrix products, whereas the A = B = 0 case needs only EF and the known output zero. Crediting all three products as unavoidable work would overvalue the easy campaign. The source paper already identifies this full-mask recovery penalty; low-rank masks are intended to reduce it. The penalty is an efficiency limitation, not an impossibility theorem. [Full-mask baseline and low-rank construction](https://arxiv.org/html/2504.09971v4).

### Rotation-only candidate and reuse

A local analysis of diagonal-sign rotations finds that each summand of (AHD)(DHB)/n is independent of D because each sign squares to one. In the tested rotation-only construction, the full prefix transcript can therefore be cached across fresh sign challenges. Exact checks covered 64 identity cases and 16 general-matrix cases. Binding a fresh challenge into the digest still requires hashing the cached bytes; it does not restore fresh matrix multiplication.

A separate fast-transform implementation reproduced every prefix for 64 identity-input cases, including inner permutations that changed the transcript. These are local derivations and exact tests without external cryptographic review. Their scope is rotation-only masking. They do not break the main additive-mask construction, or a composition in which the appendix's call to cuPOW adds that construction again.

### Qualification decision

The current result is a settlement specification with tested binding rules and several rejected cost assumptions. Qualification still requires a concrete profile with a defensible adaptive reward-per-cost bound, exact training-transition verification, affordable proof generation and verification, and an implementation benchmark at that profile. More correctness tests cannot replace the missing hardness argument.

## 21 Separate execution and accounting networks

A proposed execution network performs training and checks results. A separate accounting network, potentially secured by conventional proof of work, agrees on accepted receipts, pricing rules and payments. This division separates execution validation from control of the reward ledger. Consensus can secure agreement on a pricing rule; it cannot establish that the rule measures unavoidable computation.

The accounting network would accept only claims bound to registered operands, program semantics, a pricing version and a settlement identifier. Anyone could submit an executable shortcut with a verifiable relation to the claimed computation. Accepted shortcuts would lower the applicable known-algorithm estimate. A fixed accounting target would replace any average derived from submitted jobs, since campaign creators could manipulate such an average.

### CPU accounting prototype

A finite-field matrix prototype checks receipts independently by full replay and partitions a fixed budget in proportion to accepted research credits. Eight baseline checks cover inflated zero-input claims, identity pricing, invalid shortcut witnesses, correct factorization discounts, stale higher prices, incorrect results, duplicate settlement and the allocation cap. An 8-by-8 rank-one example falls from 1,024 to 256 arithmetic units after a valid factorization witness.

Four dense, full-rank 32-by-32 input pairs constructed from signed Hadamard matrices exposed a further shortcut. Each pair has a known identity product. Constructing a fresh pair takes 4,096 field multiplications after quadratic one-time preparation, whereas the initial catalog assigned 65,536 arithmetic units. A verified fast-transform recipe lowers the catalog estimate to 7,168 units and causes the former higher claim to be rejected. That improvement still does not prove the new estimate is minimal.

### Joint work rather than summed job prices

Distinct jobs can share nearly all their computation. For operands of the form B_i = B_0 + t_i u v, one can compute A B_0 and (A u)v once, then form every output by scaling and adding the shared result. Different input hashes do not prevent this reuse.

In an exact CPU example with sixteen distinct 16-by-16 jobs, separate dense prices sum to 131,072 units. The joint recipe costs 16,896 units; the counted work to manufacture the related input matrices adds 8,192 units. All outputs match direct multiplication. A nominal 50,000-unit target would be reached under the separate-job estimate but not under the demonstrated joint recipe.

The prototype records shared recipe nodes across settlements. Splitting the known family into individual submissions and reversing their order leaves aggregate credit unchanged. Repeating settled tasks adds no credit. A malformed witness at the end of a submission leaves the whole settlement unchanged. These six checks cover two matrix sizes and this particular affine family; they do not establish invariance under arbitrary equivalent programs or hidden reuse.

### Security boundary

All figures above use a toy field-addition and multiplication schedule, not timings or energy measurements. Pricing excludes memory traffic, hashing, analysis, verification and discovery of shortcuts; input-manufacturing arithmetic is reported separately for the affine example. No actual network, proof-of-work consensus, succinct proof system or monetary payment is implemented by these tests.

The catalog provides upper bounds from known algorithms. Missing a better algorithm can still overpay an attacker. Private preprocessing, alternative factorizations, reuse across epochs and combinations of apparently unrelated jobs remain part of the threat model. Uniformly reducing every reward cannot fix a relative shortcut advantage: the multiplier cancels from the attacker-to-honest reward-rate ratio.

A conditional limitation follows from [Vaikuntanathan and Zamir’s trapdoored-matrix construction](https://arxiv.org/html/2502.13065v2). Under the stated assumptions, public matrices drawn from their construction are computationally indistinguishable from random matrices, while a hidden circuit enables faster multiplication. If a public-input-only price estimator reliably discounted those matrices while pricing random matrices highly, thresholding its output would distinguish the distributions. This inference rules out complete detection by such an estimator under those assumptions; it is not an impossibility result for all issuance protocols. Choosing a fresh second operand alone does not remove a trapdoor that supports arbitrary-vector multiplication. No concrete Tern attack or practical parameter set is established by this asymptotic result.

The two-network design is therefore an accounting and audit architecture, not a replacement for work-hardness evidence. Issuance qualification still depends on the quantitative requirement in Section 20.

## 22 Capped issuance and the remaining hardness premise

The revised allocation rule in Section 6 replaces full-budget proportional distribution with a capped rate. This closes a low-participation gap: with an allowance of 1,000 coin units and a target of 1,000 work credits, a sole contribution of one credit earns one coin unit, not the entire 1,000. Unused allowance expires; automatically redistributing it would defeat the cap.

For any coalition S, the sum of its payouts is at most (B_e/T_e) W_S, where W_S is its combined accepted credit. This follows directly from the denominator being at least T_e and rounding never increasing a payout. The bound holds even with no honest contributors. It does not depend on a measured average of claimant-reported runtimes.

If a separately justified certificate construction satisfies E[W_S] ≤ κ E[C_S] + ε W_max under the adversary and cost model in Section 20, the payout bound implies E[coins_S] ≤ (B_e/T_e)(κ E[C_S] + ε W_max). This is a conditional algebraic implication, not a proof of its certificate-hardness premise. Adversarial costs must include preprocessing, challenge selection, shared computation and coalition verification rather than only the final submitted run.

The CPU integer-accounting prototype passed 20,000 randomized cases checking aggregate budget conservation, coalition payout caps and identity-splitting behavior. These checks validate the implementation of the accounting rule; they do not establish computational hardness or a live consensus protocol. The prototype and results are retained as capped_issuance.py and capped_issuance_results.json in the research artifact directory.

This rule leaves substantial allowance unissued when participation is low. It does not detect fake credits, eliminate hidden fast algorithms, or guarantee equal returns across hardware. Future changes to the target require a separate manipulation analysis. In the proposed two-network architecture, proof-of-work consensus can enforce these settlement rules, but cannot supply the missing proof that a training credit represents unavoidable computation.

## 23 Two networks: ledger security versus payment-backed work

Separating execution from proof-of-work consensus does not itself make training credits trustworthy. If miners secure a shared issuance pool while allocations depend on manipulable training credits, an attacker can still capture that pool. For example, 1,000 honest credits and 1,000,000 cheap attacker credits allocate 1,000/1,001 of a proportional pool to the attacker, regardless of who mined the ledger blocks. The rate cap in Section 22 does not correct falsely inflated credits.

A different, optional construction binds a single-use hash ticket to each training receipt, beneficiary, epoch, beacon and fixed reward policy. Settlement checks both the ticket and the training transition. One ticket authorizes one entitlement; changing recipients, receipts or difficulty invalidates its binding. This introduces auxiliary proof of work rather than establishing the hardness of training itself. It is a comparison design, not a replacement of the selected useful-work research path.

A CPU prototype integrated SHA-256 tickets at toy difficulty with the existing exact-replay training verifier. Eight checks passed: cross-receipt reuse, invalid hash rejection before expensive replay, reward tampering, difficulty tampering, beacon tampering, incorrect training with a valid hash, duplicate settlement, and independent ticket requirements for an easy valid training job. The dense and zero-input fixtures each earned 100 units after separate accepted tickets. Their observed nonce searches are individual samples, not comparative performance evidence. Artifacts are pow_settlement.py and pow_settlement_results.json.

Under an ideal independent hash model with success probability p per fresh trial and fixed reward R, expected gross issuance is bounded by R p times the number of eligible fresh trials. If counting only prover hash queries, the bound must also include previously unqueried submissions: a claimant can send guessed nonces and make the verifier perform those trials. Thus the result does not certify which machine performed the work, or bound claimant energy expenditure without accounting for submission costs. Bounded payload admission and checking the cheap hash condition before full replay are necessary implementation protections, not a complete denial-of-service analysis.

Even with honest ticket mining, the efficiency tradeoff remains. In a common cost unit, let H be expected auxiliary-work cost and T be useful training cost. A zero-cost training shortcut has reward-rate advantage (H+T)/H over an honest provider. Limiting that advantage to 10% requires H ≥ 10T, leaving at most 1/11 of honest computation for training in this simplified model. If miners and trainers are separate businesses, mining cost moves between participants; it does not disappear. Independent miners also need an explicit compensation mechanism. No such economic policy is assumed approved here.

The next unresolved problem is therefore not how to split the ledger into networks. It is whether fresh, campaign-bound evidence can have a defensible work-cost bound while keeping most computation useful for training, including against private shortcuts, shared computation and selective submission.

## 24 Exact high-bit lifting: a conditional candidate

A separate candidate preserves a useful modular product while committing to a larger, unreduced product. Fix useful operands A and B before the challenge, choose modulus M, and sample fresh matrices R and S. Compute X = A + MR, Y = B + MS and the full integer product C = XY. Reducing C modulo M recovers AB modulo M. If a proven bound places the original signed product within the centered residue interval, that also recovers the exact integer product. Hashing only C modulo M would discard the work evidence; the candidate instead requires a binding commitment to the full C and verification of that relation.

There is a straightforward single-instance reduction when the challenge entries are uniform over a prime field F_p with gcd(M,p) = 1. Given independent uniform target matrices U,V over F_p, set R = (U − A) M⁻¹ mod p and S = (V − B) M⁻¹ mod p. For fixed A,B, these masks have exactly the required uniform distribution. A complete correct lifted product then yields UV simply by reduction modulo p. The conversion requires O(mk + kn + mn) additional modular operations; it does not require another matrix multiplication. Thus a solver for complete lifted products gives a solver for random matrix products with the same success rate in this single-instance model. No quantitative lower bound on that random-product problem is asserted.

The distributional reduction extends to an adaptive sequence with fresh independent challenges. Conditioned on the entire past, the next task A_i,B_i is fixed before U_i,V_i are drawn. The same affine bijections therefore produce uniform R_i,S_i independently of that past. Induction couples the entire interaction, including task choices, inspected challenges, abandoned jobs and the selected subset submitted for payment. Every complete correct submitted C_i yields the corresponding U_iV_i modulo p. Task precommitment and fresh challenge material are essential conditions.

An exhaustive scalar-field check enumerated all 81 equally likely two-job paths in each experiment, using task choices that depend on the first challenge and a selective-abandonment rule. The complete transcript distributions agreed, and every submitted output recovered the target product. This checks the coupling implementation, not computational hardness: these deliberately tiny scalar problems are easy. Artifacts adaptive_lift_coupling.py and adaptive_lift_coupling_results.json retain the experiment.

The cost of the reduction cannot be omitted. An eager simulator adds Δ = O(Σ_requested(mk + kn) + Σ_submitted(mn)) modular operations. If a separate random-product harvesting theorem established E[W] ≤ κ E[C_random] + ε W_max, then coupling plus a verifier-error allowance δ would give E[W_lifted] ≤ κ E[C_lifted + Δ] + (ε + δ) W_max. Section 22 would then convert this into a capped coin bound. This is a conditional implication, not a proof of the harvesting theorem. Even absorbing Δ into the provider's cost requires a justified access model; merely inspecting a few seed-derived entries need not incur the eager simulator's full transformation cost. Seed-derived challenges, quantitative constants and amortized hardness remain unresolved.

An on-demand refinement avoids transforming uninspected entries in an ideal random-entry access model. For each requested mask entry, the simulator reads the corresponding target entry and useful-input entry, then applies the affine transformation. Repeated reads remain consistent. If I counts actual mask-entry reads and O counts submitted output entries, the additional work is O(I + O) bounded-width operations. When the computation model charges the prover for these reads and output words, this gives constant-factor simulation overhead. It does not establish the unknown constant relating accepted credits to the difficulty of random products.

The lazy_lift_coupling.py experiment ran 64 adaptive job requests at each of sizes 8, 16 and 32, inspecting one mask entry before deciding whether to proceed. At size 32, four jobs were submitted and sixty abandoned; only 8,252 distinct target entries were generated, compared with 131,072 for eager generation. All selected full products reduced to their target random products. The results are retained in lazy_lift_coupling_results.json. This closes the eager-materialization accounting gap only in the stated ideal access model. It is not a proof that an adversary receiving a public SHAKE seed has the same capabilities as one using that oracle, nor a hardware-cost or work-hardness guarantee.

A CPU implementation checked both recovered products in 24 cases across two useful moduli, two challenge primes, three shapes and zero or dense useful operands. Artifacts raw_lift_reduction.py and raw_lift_reduction_results.json retain the reduction checks. These checks concern explicit independent matrix challenges, not a deployed seed-derived challenge mechanism or a proof system.

The construction still has a concrete asymmetry. When A = B = 0, the entire unreduced product is M²RS. The provider can multiply the narrower random operands and scale the answer, obtaining the identical full-product commitment. With M = 2¹⁶, a separate Python arbitrary-precision study tested sizes 32, 64 and 128 with 8-bit or 16-bit random operands. All useful recoveries and raw-commitment comparisons matched. Across 84 timed runs, the shortcut-to-reference comparison ranged from 0.96× to 1.54× in reference time divided by shortcut time; five of six median comparisons favored the shortcut. Both paths used the same scalar multiplication loop, and measurements include output hashing. These shared-host timings are neither native Tern performance nor hardness bounds. Artifacts raw_lift_check.py and raw_lift_results.json retain the samples.

### Faster correctness checking for the lifted product

The full raw product can be checked with [Freivalds’ matrix-product verification](https://classes.csail.mit.edu/6.856/current/Notes/n11-fingerprint.html): compare X(Yv) with Cv for random vectors v, requiring quadratic rather than cubic arithmetic for square matrices. Our prototype uses two vectors over the prime field P = 2¹²⁷ − 1. It validates matrix shapes, integer types and nonnegative entry bounds, and requires twice the maximum allowed product entry to be less than P. Consequently an incorrect bounded integer entry cannot disappear merely by reduction modulo P.

Vectors are derived from a domain-separated commitment to the complete statement, including context, shapes, arithmetic bounds and X,Y,C. For a fixed false statement and truly independent uniform vectors, the false-acceptance probability is at most P⁻². Modeling the result-bound challenge derivation as a random oracle gives a union bound of (Q + 1)/P² over Q adaptive candidate queries, plus hash, commitment and pseudorandom-generation failure terms. This is a conditional analysis; finite tests do not measure that probability, and the concrete SHA-256/SHAKE implementation still needs a complete protocol security review.

At sizes 32, 64 and 128, median full replay times were 1.84, 13.70 and 106.07 ms, compared with verifier times of 0.88, 3.14 and 11.91 ms. Seven randomized-order repetitions per path were used. Verification includes statement serialization and challenge generation. These Python scalar-loop, shared-CPU measurements are not native Tern benchmarks. The supplied matrices occupied approximately 35, 138 and 553 kB as JSON, excluding surrounding context; this is not a succinct proof.

Thirteen targeted checks covered altered entries, out-of-range field aliases, malformed shapes, noninteger values and challenge ordering. In the ordering example, a small nonzero error annihilated both fixed public check vectors and passed; the result-bound verifier rejected it. Correct products passed. The implementation and samples are in lift_freivalds.py and lift_freivalds_results.json. Authentication of assignments and derivation of the lifted inputs from the committed training job remain outside this isolated verifier.

### Integrated receipt and research-settlement prototype

The isolated components are now connected in lift_receipt_protocol.py: signed job registration, challenge derivation, canonical lifted inputs, full-product verification, useful-result recovery, and one-time capped settlement. Real Ed25519 signatures bind registrations and claims to provider keys. The ledger fixes the budget and payout target at epoch creation; receipts include that policy. The challenge is unavailable until registration closes. Display-name aliases cannot register the same computation twice within the epoch.

For bounded signed-int8 operands, useful modulus 2³² recovers signed-int32 products. The verifier derives the lifted operands from the registered inputs and the epoch context, rather than accepting provider-supplied replacements. The raw verifier's configurable input bound accommodates these wider operands and is included in its verification statement. The default earlier verifier path remains covered by a regression check.

Twenty targeted checks passed, covering phase ordering, duplicate aliases, challenge replacement, changed epoch/provider/profile/policy, wrong signatures, inflated credits, changed raw or useful outputs, moving a raw product to another valid job, receipt replay and repeated settlement. Rejected receipts leave the accepted set unchanged. Two accepted products with eight provisional credits each received sixteen research units from an allowance of one hundred; the remainder stayed unissued. The preset payout-per-credit cap therefore survives the integrated flow.

The independently generated narrow-arithmetic zero-input shortcut also produced a valid signed receipt and was accepted. This is intentional evidence of the remaining gap: signature and correctness checks must not be confused with equal work cost. Shape-derived credits remain provisional. The public settlement entry point rejects production mode; only an explicit research simulation can calculate payouts. No coins were minted.

The ledger is local authoritative state, and its beacon is a fixed test value. The experiment does not implement distributed consensus, a secure public randomness service, physical-machine attribution, a complete model-training proof or cross-epoch duplicate handling. Artifacts lift_receipt_protocol.py and lift_receipt_protocol_results.json record the integrated checks.

#### Complete lookup tables and the meaning of a work receipt

For fixed finite inputs, correctness can be checked by an authenticated precomputed table: (hash(A), hash(B)) maps to the stored hash of AB. A complete CPU example enumerated all 6,561 pairs of 2-by-2 ternary matrices, audited every stored result against multiplication, and rejected one altered result for every pair. Packed actual outputs require 26,244 bytes, whereas storing only 32-byte result hashes requires 209,952 bytes; naïvely storing both input hashes with each result hash requires 629,856 bytes. These counts exclude interpreter and indexing overhead. Small answers can therefore be cheaper to store than their hashes. Table correctness and protection from modification are separate requirements from lookup itself.

The table was also used inside the lifted-receipt experiment. Sixteen claims supplying only the cached useful answer as the full raw product were rejected. Sixteen providers then combined cached AB with fresh challenge-dependent terms to construct C = AB + M(AS + RB) + M²RS; all full products and receipts matched. For ternary A,B, the two cross terms can use sign selection and addition. The prototype paid 128 research units for those sixteen receipts under its preset cap, with production issuance disabled.

This is an explicit limitation on what the receipt means: it certifies the fresh lifted relation, not that the original useful multiplication was executed afresh. Precomputation can remove useful work while the provider still performs challenge work. Any issuance-cost argument must include this strategy and its amortized table-construction cost. Fresh randomness prevents this small useful-answer table from directly containing every lifted answer, but does not by itself prove a lower bound on producing those answers. Artifacts ternary_lookup_receipts.py, ternary_lookup_receipts_results.json and ternary_2x2_products.bin retain the exhaustive table and receipt experiment.

#### Novel hashes and structural shortcut filters

Canonical hashes must encode matrix shape and mathematical values consistently across input and output storage types. On all 6,561 pairs of 2×2 ternary matrices, rejecting output equality with either input removed 662 cases; 5,899 fresh triples remained, including 993 with a signed-permutation operand. Replaying the surviving triples was rejected by a local duplicate set. Hash bit-distance samples for one-entry changes, row permutations and general products overlapped substantially; these measurements do not establish a hardness classifier.

A stronger positive shortcut test normalizes integer row and column directions by their greatest common divisor and sign. It rejects a verified product when every output row is a scalar copy of an input B row, or every output column is a scalar copy of an input A column, allowing zero vectors. This removed another 4,299 cases and all remaining signed-permutation cases, leaving 1,600 pairs. Survivors are not certified expensive. Multiplication correctness remains a separate check.

Dense, full-rank inputs can still pass both filters cheaply. Let H be a symmetric Sylvester Hadamard matrix of order n and L,R diagonal sign matrices. Set A=LH and B=HR. Then AB=nLR, so constructing and hashing explicit matrices takes O(n²) entries without performing a general dense multiplication. Twenty-four examples at n=4,8,16 passed the filters and matched independently computed products. For fixed H there are 2^(2n) distinct input pairs and 2^n distinct outputs; exhaustive enumeration at n=4 confirmed 256 triples and 16 outputs. Therefore even requiring a never-before-seen output hash leaves an exponentially large cheap family. A specialized Hadamard filter could catch this family, but a finite catalogue of such filters is not a general work-cost guarantee.

Reward consequence: novelty prevents exact replay but supplies no multiplier from quadratic data-handling cost to dense-multiplication cost. Rewarding nominal n³ operations for these products can overvalue them relative to their explicit quadratic construction, within applicable dimension limits. This is an algorithmic comparison, not a hardware timing claim or a zero-cost attack. The experiments do not break the fresh random challenge wrapper; that wrapper still requires its own work-hardness argument. Reproduction artifacts: hash_filter_audit.py, structural_filter_audit.py, their result files, and novel_output_family_results.json.

This candidate makes the remaining assumption more explicit, but it does not establish low overhead or fair issuance. Honest arithmetic operates on wider values; MAC counts alone conceal that cost. We still need a multi-instance bound covering selective submission, preprocessing and shared computation, a challenge-generation argument, consensus-authenticated assignment state, credible public randomness and production-qualified verification, and a concrete ratio between honest cost and the minimum accepted-work cost. Capped settlement from Section 22 can use qualified credits only after those questions are resolved. The construction is not approved for issuance.

## 25 Proof of work governed training allocations

Proof-of-work participants allocate a fixed issuance allowance among permissionless training proposals. This section gives the allocation rule and the original experiments with fixed completion prices. The recommended rule for new training contracts uses the same capped budgets and prices each additional unit of approved progress as described in Section 29. A provider may use an efficient implementation that satisfies the contract. Section 26 describes duplicate-payment prevention across campaigns.

### Allocation rule and conditional guarantee

Freeze the epoch work set before voting. Let B be the epoch allowance, w_i each participant's uniquely credited work weight, W the total accepted work weight including abstentions, and T a positive work target fixed before the epoch. Participant i allocates nonnegative voting fractions v_ic with sum over campaigns at most one. Campaign c receives floor(B × sum_i w_i v_ic / max(T,W)). With W=0, no allocation is made. The target prevents a tiny amount of work in a quiet epoch from allocating the full allowance. Unallocated allowance and rounding dust remain unissued; they are not automatically redistributed or carried forward.

A coalition controlling fraction alpha of W can direct at most alpha B through its own ballots, regardless of how many accounts or campaign names it creates. If noncoalition ballots additionally direct fraction beta of total work weight to coalition-controlled campaigns, their total allocation is bounded by (alpha+beta)B, capped at B. This is an accounting bound, not a guarantee that honest voters recognize misleading proposals. It also does not bound an attacker’s earnings from legitimately providing work to other campaigns.

The strengthened rule also bounds a coalition's own directed allocation by B × W_A / max(T,W), hence by (B/T) × W_A, where W_A is its accepted work weight. In 5,000 randomized accounting checks, the total cap, coalition bound and invariance under splitting work across identities held. With B=100,000 and T=100, one accepted work unit allocated at most 1,000 units; zero work allocated zero. Artifacts pow_allocation_target.py and pow_allocation_target_results.json test this accounting refinement. The later signed_governance_integration.py connects it to provider settlement. The target-setting rule itself must resist manipulation. Accepted PoW weight is not a measurement of provider energy, and guessed submissions can cause verifiers to perform hash trials; neither this accounting bound nor its tests establish a physical cost lower bound.

Work weight must represent uniquely accepted proofs at the prescribed difficulty; raw ticket count is appropriate only at equal difficulty. A deployed protocol must specify authenticated ballot ownership, the work cutoff, finality, fork handling and replay protection. The prototype models these consensus properties locally rather than establishing them.

### Provider payment and verification

PoW ballots approve a hash-committed campaign manifest specifying task definitions, verification rules and fixed result prices. An authorized scheduler reserves the voted price against the campaign's frozen allowance before assigning the task; it cannot alter the approved task or price. Signed receipts bind the provider, epoch, task, campaign, authorized price, budget and allocation snapshot. Verification checks the assigned computation; successful settlement pays the provider key, consumes the receipt once and stays within the campaign allowance. Unfinished assignments receive nothing. The prototype supports a bounded list of explicit matrix jobs. A full adaptive training campaign would need a committed job generator, model and dataset references, verifier and pricing rule. Provider scheduling can affect access and liveness, but is not authorized to override these payment constraints.

### Useful training and campaign evaluation

A training proposal should commit to its starting checkpoint, data provenance and access rules, training procedure, requested budget, intended capabilities and evaluation plan. Allocators should assess evidence of learning, preservation of existing capabilities and cost per useful checkpoint before funding further rounds. Campaign-specific objectives preserve permissionless experimentation without requiring network consensus on one universal model or benchmark.

Provider payment and checkpoint adoption remain separate decisions. Providers fulfilling the approved execution and delivery contract receive its agreed reward; an individual update need not improve every metric to qualify. Held-out evaluations determine whether to adopt a checkpoint and inform subsequent allocations. Any outcome-contingent payment rule must be explicit before assignment rather than imposed after work is completed. Safeguards against evaluation leakage, benchmark gaming and allocator-provider collusion remain research requirements. Neither the local settlement tests nor the small-model experiments establish that these incentives already work.

The approved-manifest regression passed seven checks: changed manifests, scheduler price overrides, substituted tasks, incorrect results and replay were rejected; an approved trivial product received exactly its voted price, paid only to the provider. One accepted proof against target 100 authorized ten units from a 1,000-unit epoch allowance, and 990 stayed unissued. Artifacts approved_manifest_settlement.py and approved_manifest_settlement_results.json preserve this test. The earlier signed-governance and pricing experiments below show intermediate designs and their limits; the selected baseline uses approved fixed prices, not an unimplemented auction.

The signed integration passed 13 local checks. Ed25519 signatures bind work ownership and ballots to the epoch budget, work target and difficulty. An allocation snapshot hash binds the resulting budget to provider receipts. With ten accepted proofs against target 100 and allowance 1,000, campaigns received allowances 80 and 20; one accepted provider receipt paid 20 and 980 remained unissued. Tests rejected forged ballots, changed budget and target policies, repeated proofs and ballots, late phase actions, overspending and a changed allocation snapshot. This replaces the earlier modeled ballot authentication, but still uses authoritative local state, a fixed test beacon and low test difficulty rather than a deployed consensus network.

A separate lowest-bid pricing experiment selects the lowest eligible bid below a preapproved reserve and pays that bid only upon verified completion. Seven explicit examples and 5,000 randomized selection checks enforce the reserve and selection rule. They also show the limitation: a private shortcut holder can bid just below competitors, while colluding providers can bid at the reserve. Prices therefore do not establish unavoidable work or truthful cost disclosure. A zero bid can win without establishing that the bidder will complete the job. Signed bid protocols, default recovery and resistance to repeated fake identities have not been integrated; no claim of auction equilibrium or permissionless liveness follows from these checks.

The local allocation test used 100 equal-difficulty proofs. A coalition with 20 proofs split its votes over 2,000 campaigns and still allocated exactly 20% of the allowance. Forty abstaining honest proofs did not enlarge that share. An integration test carried an 800/200 allocation into signed product receipts: 600 of 1,000 research units were paid, 400 stayed unissued, and 12 checks covered budget overruns, changed campaign and price fields, duplicate computations, receipt replay, unfinished work and repeated settlement. Real Ed25519 signatures and the existing product verifier were used; no full training update or real currency transfer occurred.

### Remaining security boundary

A coalition can fund cheap valid work within its authorized share; this is permitted under the selected policy. Governance capture, bribery, vote markets and persuading other miners to allocate funds can increase that share, so the accounting guarantee is conditional on which votes authorize funding. Arithmetic verification cannot establish the social value of a campaign. In the specified baseline, PoW supplies allocation influence and all modeled coin payouts go to providers of accepted results: there is no automatic campaign-owner or separate mining payout. A miner may also provide approved results. Participation incentives, external vote trading and any future change to monetary policy require further economic analysis, but do not alter the tested fixed-policy accounting invariant. Section 27 makes this incentive question the primary next experiment and separates integrated miner-provider profit from independent allocator and provider incentives.

Random bundles of three training tasks can reduce selection of entirely cheap assignments in a fixed pool, but cannot replace allocation controls. In the independent sampling model, a cheap assignment fraction f gives probability f³ for one all-cheap bundle. Many identities can obtain many attempts, and mixed bundles still offer savings. The accompanying exact probability and selection-cost tests distinguish these effects rather than treating f³ as an issuance-security guarantee.

Reproduction artifacts: pow_campaign_allocation.py, governed_provider_settlement.py, pow_allocation_target.py, signed_governance_integration.py, provider_price_audit.py, random_bundle_audit.py and bundle_selection_bound.py, with their result files. These are local research prototypes. The earlier random-challenge hardness research remains a separate candidate; its unresolved assumptions are not made true by this governance mechanism.

## 26 Duplicate payment prevention and optional reuse

The default settlement policy pays once per canonical approved computation across campaigns and epochs within the same network registry. Before assigning rewarded work, the scheduler checks the persistent payment record. An already-paid computation cannot earn another ordinary computation reward, whether its result is cached, unavailable or requested under another campaign. An unpaid computation may earn the approved reward only after authorization and verification. Novelty alone never authorizes payment. Result reuse is an optional execution optimization, not a requirement to populate or preserve a universal matrix cache.

The computation ID commits to the operation and semantic version, ordered input hashes, dimensions, data types, rounding and overflow rules, and every state or random-seed input that affects the result. It excludes campaign names, provider identity, epoch and display metadata. A result ID commits to the computation ID and output hash. Campaign delivery and retention requirements govern availability of the actual output; the settlement record must survive eviction of optional cached bytes. A changed alleged result cannot create a new payable computation. Supported arithmetic profiles must be protocol-defined rather than arbitrary salts chosen to evade deduplication. The matrix prototype illustrates this identity rule; defining canonical full training-job identities remains integration work.

The verified result commitment, campaign debit and unique payment record must commit atomically. A competing submission rechecks the global record before payment. The first valid finalized transaction wins; receipt replay, a different provider, a new campaign or a later epoch cannot reset the record. Concurrent assignments may waste duplicate computation, but cannot both earn the ordinary reward. Scheduling reservations can reduce that waste. Local caches may return available verified outputs, but cache insertion, eviction and recovery cannot create a new payment entitlement.

The local SQLite prototype passed eleven checks with real signed requests and results and exact CPU product verification. A computation paid ten units in campaign A was reused by campaign B, which offered ninety units, without executing its compute callback or receiving another payment. Two simultaneous submissions through separate database connections paid exactly once. Restart and a new epoch preserved the record; changed inputs remained eligible as new approved work. Invalid results could not populate the cache, failed budget checks left no result or payment, and missing or corrupted cache data failed closed without reopening payment. Four distinct accepted computations paid 35 research units in total. Artifacts pay_once_cache.py and pay_once_cache_results.json preserve the implementation and evidence.

These tests use one persistent authoritative SQLite registry and trusted campaign-approval fixtures representing finalized allocations. They establish local transaction behavior, not distributed consensus, cross-network deduplication or full-model execution. A deployed network must preserve the same unique payment invariant across finality and recovery. A stored output hash detects accidental corruption only against an authoritative commitment; it is not a substitute for initial computation verification.

Independent replication, availability recovery, storage and delivery can be separately approved services. Such exceptions must explicitly state what additional service is purchased and its own reward authorization; they must not mint an ordinary computation reward by renaming the original task. The prototype does not implement these exception payments. Cache sharing also requires an authorized data-access domain; a private campaign cannot automatically expose its inputs or outputs to unrelated participants.

The universal matrix cache is excluded from the proposed network. Exact large-product reuse was rare in the measured training traces; the favorable 500×500 cache timing assumed an existing local result and excluded network retrieval. Maintaining every novel result would consume storage without establishing demand. Small SIMD tables and selective local caching remain optional optimizations when measured savings justify their costs. The network retains payment commitments and campaign-required artifacts, not every intermediate matrix. Approved training budgets and settlement rules, rather than exhaustion of easy computations, control issuance.

## 27 Incentive compatibility

Accounting security, allocation authority, and economic value are separate requirements. A network can enforce the first two while rational participants prefer cheap, valid computations over useful training.

| Requirement | What the mechanism establishes | What it does not establish |
| --- | --- | --- |
| Accounting security | Approved budgets cannot be overspent; a canonical computation cannot be paid twice. | A novel computation is valuable. |
| Allocation authority | Credited PoW determines who can authorize campaign budgets under Section 25. | Allocators choose productive campaigns. |
| Economic value | A proposed incentive mechanism must make productive participation competitive with extraction and nonparticipation. | Arithmetic correctness or PoW alone supplies this incentive. |

The primary research objective is now incentive compatibility: can people directing issuance capture enough incremental benefit from useful models to prefer productive training, without requiring campaign owners to finance rewards? Correctness proofs, consensus and result availability remain necessary security work. The selected policy does not require every approved training operation to resist shortcuts.

### Three strategies under the same rules

| Strategy | Allocation and execution | Economic objective |
| --- | --- | --- |
| Productive | One economic entity directs its allocation toward useful training and supplies the compute. | Earn approved rewards and benefit from an improved model. |
| Extractive | One economic entity directs its allocation toward cheap, distinct, valid computations and supplies the compute. | Maximize profit within its authorized budget. |
| Cooperative | PoW participants allocate funds to useful campaigns executed by independent providers. | Allocators benefit from models; providers earn computation rewards. |

All three face identical issuance, PoW, verification, canonicalization and deduplication rules. Distinct trivial tasks may be eligible if approved; novelty alone never authorizes payment. An extractive strategy winning economically is not by itself an accounting failure.

### Illustrative payoff comparison

Assume an approved payout of 1,000 units, allocation PoW costing 200, useful training costing 500, and cheap valid computation costing 50. Prices are expressed in a common monetary numeraire and assumed fixed. Verification, storage and other overheads are assumed equal and omitted from this illustration.

| Integrated strategy | Reward | PoW cost | Execution cost | Captured model benefit | Net benefit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Productive | 1,000 | 200 | 500 | 0 | 300 |
| Extractive | 1,000 | 200 | 50 | 0 | 750 |

With equal payouts and other costs, productive execution needs 450 additional units of privately captured model benefit to tie extraction. If either strategy has different verification, delivery or financing costs, the threshold changes by that cost difference. This arithmetic illustrates an incentive gap; it is not an observed market equilibrium or a completed adversarial experiment.

Independent cooperative participants have separate participation constraints. In this example the allocator receives no issuance and has net benefit equal to its incremental model benefit minus 200. The provider receives 1,000 minus 500, before omitted overheads. Their combined surplus does not establish that both will participate: each must beat its own outside option, including abstention or integrated extraction when available. Benefits obtainable without contributing must be subtracted when estimating the incremental benefit of participation. Total social model value cannot be substituted for privately captured value.

### Decisive experiment

The next experiment should compare all three strategies in one settlement simulation connected to executable training jobs. Its primary outcomes are verified training progress per unit of subsidy and participant profit, not the number of novel matrix results stored. It should preserve the existing budget and pay-once invariants and distinguish integrated ownership from independent allocator and provider identities. The extractive strategy tests whether allocation incentives still favor cheap valid but unproductive work; removing cache rewards does not itself solve that problem.

1. Freeze campaign manifests, prices, evaluation sets and comparable starting PoW influence. Use useful training transitions and cheap distinct valid jobs, both subject to the same approval and verification rules.

2. Measure execution, verification, cache maintenance, storage, transfer, failed-job and PoW costs. Record transfers and consolidated coalition profit separately so an internal payment is not counted as new value twice.

3. Track held-out model changes independently of accepted computation receipts. Sweep the useful-to-trivial cost ratio, approved prices, provider competition, allocation concentration and incremental captured model value.

4. Include nonparticipation, self-allocation, collusion and public-model free riding as alternatives. Changes to prices, token demand or vote trading require explicit assumptions rather than being inferred from the fixed-payoff example.

5. Report profit by role, coalition profit, held-out model improvement per unit of subsidy, approved and unissued budgets, and accounting failures separately. Treat cache hit rates only as execution diagnostics.

A successful mechanism must make useful participation attractive under defensible benefit and cost assumptions while retaining the accounting invariants. Passing replay and deduplication checks alone is insufficient. Section 31 reports an exhaustive finite game comparing productive, extractive and cooperative strategies under stated payoff assumptions. A broader end-to-end market qualification remains outstanding; the CPU results in Section 28 test execution and reuse, not market behavior.

### Candidate mechanisms

| Research option | Potential benefit | Constraint |
| --- | --- | --- |
| Shared model ownership | Allocators may capture part of model value. | Rights and enforcement must be defined. |
| Open models with downstream benefits | Useful models can benefit contributing businesses and users. | Noncontributors may capture the same benefit. |
| Optional inference revenue | Customer demand can provide continuing economic value. | Requires actual customers and a specified revenue allocation. |
| Competitive computation pricing | Competition can reduce excessive payouts for cheap jobs. | Low execution cost does not establish usefulness. |
| Voluntary public-good allocation | Participants can support useful open campaigns directly. | Depends on preferences and willingness to bear costs. |

These are research options, not adopted rights, revenue streams or monetary rules. The baseline retains permissionless proposals, capped PoW-directed budgets and issuance only for eligible compute providers, with no separate mining or campaign-owner reward.

## 28 Training evidence and limits of local caching

The training experiments establish limited trainability and execution evidence. The cache experiments explain why a universal matrix-result cache is not the network objective: fast local reuse under guaranteed hits does not establish natural reuse, economical network retrieval or useful training. The measured results are retained as supporting evidence for optional implementation optimizations, not a separate source of rewards or a proof of incentive compatibility.

### Small model training and natural reuse

A fully ternary-operand classifier with 32 inputs, 64 hidden units and 8 classes trained for 128 updates in each of four runs. Accuracy on a fixed 2,048-example evaluation set rose from 13.38% to 76.76–77.93%. Forward and backward matrix operands were ternary and products accumulated in int32; floating-point master weights, scaling, loss and SGD remained outside those products. This was a small generated teacher task, not the full M5c model.

On a held-out fourth training stream, after caching three independent streams, sampled nonzero 2×2 operand-pair hits reached 100%, 4×4 hits reached 4.77%, and 8×8 and 16×16 hits remained zero. Of 7,700 matching 4×4 pairs, 7,695 came from the hidden-activation gradient operation. Whole products did not repeat. Thus this reuse was concentrated in a particular small-block gradient distribution.

The actual M5c mixed-integer training trace showed much less reuse: after three builder streams, sampled nonzero probe hits were 0.351% for 2×2, 0.00396% for 4×4, 0.000202% for 8×8, and zero for 16×16. No nonzero whole-call probe repeated across runs. These are sampled trace measurements, not universal rates.

### Ideal cache on the small training task

A separate 128-update CPU timing experiment prefilled all future 16×16 partial products, guaranteeing hits. One seed measured 18.70 ms with direct SIMD, 17.94 ms with the current SIMD lookup kernel, 15.20 ms with prearranged cached-result IDs, and 18.19 ms with actual operand-key lookup. A second seed showed the same ordering. Full loss histories and final weights matched.

Prearranged IDs omit identification of current input values and provide an optimistic bound. Practical lookup includes operand packing, hashing, exact key comparisons and accumulation. Prefill time was excluded; the recorded stream contained 14,336 distinct block products. Even perfect hits therefore did not beat the current lookup kernel in this small training workload. The current kernel's small SIMD lookup tables are arithmetic decompositions, not a growing cache of past training jobs.

### Repeated 500 by 500 products

A larger CPU microbenchmark multiplied two uniformly random ternary 500×500 matrices, with int32 output. Three independent operand pairs were each timed in 31 shuffled rounds on an Apple M4 Pro. The table reports the median of the three per-pair median latencies.

| Method | Latency in ms |
| --- | ---: |
| Direct SIMD | 2.182 |
| Current SIMD lookup kernel | 1.207 |
| Cached 16×16 partial products with supplied IDs | 0.252 |
| Cached 16×16 partial products with operand lookup | 0.694 |
| Cached entire result with supplied ID and output copy | 0.019 |
| Cached entire result with input hashing, exact key checks and output copy | 0.274 |

Whole-result lookup was about 4.4 times faster than the current kernel and 8.0 times faster than direct SIMD, conditional on the exact product already being cached in local RAM. It included SHA-256 hashing of both operands, exact operand-byte comparisons and a fresh output copy. The supplied-ID variants omit current-operand identification.

The whole-result cache held 1.5 MB of input and output payload per pair, plus small metadata overhead. Initial direct-SIMD computation and insertion took 2.44–2.59 ms and was excluded from hit timing. At median measured costs, roughly three total requests for the identical pair amortize that fill against the current kernel. This crossover is specific to the measured fill implementation. The 16×16 partial-product cache held 32,768 unique entries, about 13.76 MB of accounted storage, and took 23.74–24.70 ms to fill with the existing builder.

All timed outputs matched independent int64 multiplication exactly, and whole-result lookup rejected a changed operand. The experiment measured neither training throughput nor naturally occurring 500×500 repeats, and excluded network retrieval, distributed verification and untrusted-cache checks. Larger repeated products can profitably amortize local lookup overhead; whether training provides enough exact repeats remains an empirical question.

Local reproduction artifacts are under `/tmp/tern-issuance-design/`: `fully_ternary_cache/` and `cross_run_cache/` contain the training traces and reports; `ideal_lookup16_speed/` contains the small-training cache benchmark; `lookup500/bench.py`, `lookup500/results.json` and `lookup500/REPORT.md` contain the larger-product experiment. These local paths identify experimental provenance, not publicly hosted artifacts. A portable reproducibility release remains necessary for independent replication.

## 29 Progress rewards and adversarial tests

### Proposed mechanism and assumptions

For new training contracts the proposed network conditions issuance on measured progress toward a work-approved objective. Anyone may propose a model or training regime. Only verified compute providers receive issuance. Campaign owners need not finance rewards. A contract fixes its payment terms before work begins. A provider who accepted an earlier fixed-completion contract keeps the terms it accepted.

Each objective has a canonical evaluation track: an independently admitted baseline, data distribution, scoring procedure, resource limits, protected capabilities, fixed marginal reward rate and persistent record of rewarded progress. Several architectures and campaigns may compete on one track. A new campaign name, provider or epoch cannot reset its reference. A genuinely different capability or resource constraint requires explicit track admission, not a caller-selected identifier.

For an exact score q, previous paid frontier h, reward rate λ and remaining approved budget B, the proposed settlement amount is min(B, λ × max(0, q−h)). Settlement requires approved execution and delivery evidence; the frontier advances with a paid improvement. The amount is divided among verified contributing providers using shares fixed before execution. The local prototype represents valid provider receipts as a trusted input; it does not prove training provenance or run distributed settlement.

With a fixed rate and exact scores, total rewards telescope to the highest paid progress above the admitted reference, capped by the budget. Splitting an improvement across steps or identities, degrading and restoring a model, and repeating an already-paid result cannot increase the total. A shortcut that really improves the approved outcome remains eligible. Arbitrary new matrix products do not.

This construction draws on the connection between loss improvement, participant profit and bounded aggregate subsidy in [Abernethy and Frongillo's Crowdsourced Learning Mechanism](https://proceedings.neurips.cc/paper/2011/file/4edaa105d5f53590338791951e38c3ad-Paper.pdf). Their mechanism uses wagers; the positive-progress rule tested here is a distinct adaptation with different risk and participation properties.

### Evaluation and repeated attempts

A candidate model must be committed before its independent evaluation samples are selected. The prototype requires a positive conservative paired improvement over the incumbent and a conservative absolute score. It uses two one-sided Hoeffding bounds with a shared per-query risk allowance αᵢ = 6α/(π²i²). A global query index across identities prevents resetting the statistical allowance with new accounts. Under fresh IID samples and fixed submitted models, summing those allowances bounds the probability of any confidence failure by α.

This is a conditional statistical guarantee, not a claim that repeated testing becomes harmless. A public or leaked holdout does not satisfy the independence assumption. [Blum and Hardt's Ladder](https://proceedings.mlr.press/v37/blum15.html) addresses adaptive leaderboard overfitting; the prototype uses fresh samples and conservative bounds instead of implementing Ladder. Evaluation capacity also needs a budget to prevent denial of service.

The bounds can be expensive for small gains. At the first query with total α = 0.01, making the paired Hoeffding margin smaller than one percentage point requires more than approximately 115,920 examples. This is a bound on the margin, not a guarantee that a true one-point gain will pass. Sequential or variance-aware tests may reduce cost but require their own adaptive-validity analysis.

### Local results

| Test | Observed result |
| --- | --- |
| Exact-score accounting | Ten checks passed, including duplicates, invalid execution, budget caps and provider-share conservation. |
| Campaign and identity splitting | 1,000 fresh computation and campaign identities at unchanged quality earned no additional reward. |
| Progress decomposition | 5,000 randomized exact-score sequences paid only their final high-water progress. |
| Resetting a campaign-local baseline | Rejected design paid 600,000 units across 100 resets for one 6,000-point improvement; a shared track paid 6,000 total. |
| Degrade then restore | Naive positive-only step rewards paid repeatedly; the shared frontier paid no additional cycle reward. |
| Repeated noisy estimates | 999 of 1,000 simulated null campaigns found an apparent gain above five points when given 100 independent 256-example estimates. |
| Conservative fresh-sample gate | Zero false passes in 2,000 null paired tests; the confidence claim depends on the stated assumptions, not on observing zero. |
| Actual small CPU training | All eight useful runs earned progress rewards; eight random-label runs and eight no-ops earned none. |
| Training replay | All eight useful runs reproduced their final master-weight hashes exactly. |
| Fresh evaluation | Useful-run accuracy ranged from 76.09% to 78.47% on 8,192 examples; all eight 64-to-128-update refinements passed the paired gate. |
| Public-test memorizer | An evaluation-only attack fixture scored 100% on public examples and 15.21% on fresh examples. |

The CPU model is the 32→64→8 classifier with ternary matrix operands and floating-point master weights and optimizer. Its labels come from a generated teacher task. It is not M5c, and the test uses a trusted evaluation fixture rather than live PoW, an authenticated distributed training proof or real currency. The pure accounting model is sequential and in memory. Prior SQLite tests remain the evidence for local concurrent duplicate settlement.

### A conditional reward range

For a fixed prospective reward R, let p_H and C_H be the useful provider's acceptance probability and marginal cost, and p_A and C_A those of an unproductive attack. Honest participation and nonprofitable extraction require p_H R ≥ C_H and p_A R ≤ C_A. For positive probabilities, a feasible interval exists only when C_H/p_H ≤ R ≤ C_A/p_A. Every alternative attack contributes another upper bound. An empty interval means price tuning alone cannot repair that evaluation mechanism.

For the illustrative integrated costs C_H = 700 and C_A = 250, assumed probabilities p_H = 0.95 and p_A = 0.01 permit rewards from approximately 736.84 to 25,000 units. At R = 1,000 the expected nets are 250 and −240. These prices and probabilities are hypothetical, not estimates from eight training runs or a market-equilibrium result. An exact-fraction audit checked the inequalities over 10,000 generated cases.

With provider-only costs of 500 and 50, the corresponding interval is approximately 526.32 to 5,000. If an attacker instead costs one unit while retaining a 1% pass probability, its upper bound becomes 100 and the interval is empty. A zero-cost attack with any positive acceptance probability cannot be made nonprofitable by a positive reward. Already-sunk PoW must not be counted again as a marginal cost of each submission.

A lifetime confidence-failure allowance α and finite at-risk budget B can bound erroneous expected payout by αB under the evaluation assumptions. This bounds leakage; it does not prove every cheap attack unprofitable. The allowance and budget must not silently reset with new identities or funding rounds. An unconditional stipend can also restore farming: in the integrated example a 250-unit stipend makes the 1%-acceptance extractor profitable by ten units.

### Boundaries that the tests do not solve

Independent evaluation is necessary but not sufficient. An admission authority that approves ten equivalent objectives as separate tracks allowed the local counterexample to pay 60,000 units for one underlying task while satisfying its accounting rules. Hashes cannot determine semantic equivalence. A measured score can also improve while an unmeasured capability collapses. Track admission, protected capabilities and evaluation validity therefore remain economic and governance assumptions.

More generally, if useful and useless activity produce identical evidence observable to settlement, a payment rule using only that evidence cannot reward them differently. If the useless activity costs less, equal rewards favor it. This is an observability argument for requiring external evidence of utility, not a claimed impossibility theorem for all training incentives.

Pure allocators receive no issuance under the user's requirements. An independent allocator with zero incremental model benefit loses its PoW cost and rationally abstains; an integrated allocator-provider may earn progress rewards. Cooperative allocation requires enough incremental model benefit or another explicitly authorized incentive. Open models can create substantial social value without making that value privately capturable. Token demand and a sustainable exchange value are additional assumptions, not consequences of minting.

Outcome-contingent payments move failed-experiment risk onto providers. Long training runs need milestone contracts and a defensible way to finance exploration without creating a recurring stipend farm. Verification and availability costs also need funding within the provider-only issuance rule. These issues remain unresolved. Checkpoint logs alone are not a substitute for a robust provenance mechanism: [Fang et al.](https://arxiv.org/abs/2208.03567) demonstrated spoofing weaknesses in proposed proof-of-learning schemes.

### Next qualification step

The next implementation target is a representative Tern skill track using fresh procedurally generated tasks with exact verifiers, explicit resource constraints, protected capabilities and authenticated training commitments. It should preserve the negative admission, proxy and cheap-attack cases, and test whether measured verification costs and attack rates leave a viable reward interval. General language quality will require additional evaluation evidence.

The broader productive, extractive and cooperative market experiment in Section 27 remains incomplete. The work here establishes a conditional candidate and local counterexamples, not a permissionless utility oracle or a solved market equilibrium. Local artifacts are in `/tmp/tern-issuance-design/incentive_progress/`: `mechanism.py`, `audit.py`, `training_test.py`, `frontier_risks.py`, `price_feasibility.py`, their JSON results and `REPORT.md`.

## 30 Qualification findings and an alternative funding rule

### Tern skill evaluation exposes the baseline problem

A repository-based adapter generated 6,144 fresh tasks from `tfs.task_fuzz`, with 1,024 examples in each of six patterns: single calculations, chains, fork/join, mixed calculator/sort, sort/reduce and division errors. Six scripted policy fixtures were committed before selection of the test seed. These fixtures test the evaluator; they are not trained language models. The future-beacon behavior is represented by a trusted deterministic fixture.

| Fixture | Macro accuracy | Result against restricted baseline |
| --- | ---: | --- |
| Calculator-only baseline | 66.67% | No improvement |
| Existing exact solver | 100.00% | Passes progress gate |
| Zero answer | 18.67% | Rejected |
| Public-task memorizer | 22.18% | Rejected |
| Broken graph dependencies | 41.28% | Rejected |
| Solver losing division-error handling | 83.33% | Rejected by protected-capability check |

The exact solver is already available in the repository. Including it in the admitted baseline roster leaves all six fixtures with zero new qualifying progress. Paying the apparent improvement from 66.67% to 100% would reward an artificially weak reference. An evaluation must compare against available methods satisfying the same resource and capability contract; it must not arbitrarily exclude efficient solvers to manufacture a learning advantage. Explicit arithmetic graphs alone do not establish new general language-agent capability.

The memorizer still answered 98.05% of division-error cases correctly, illustrating that fresh task hashes need not imply a difficult or diverse distribution. The protected-capability fixture used a prespecified 15-point tolerated regression with conservative confidence checks; this loose tolerance is a test parameter, not a production recommendation.

Signed-envelope verification and exact reference scoring took median 31.50–40.57 ms per full batch, depending on fixture, over seven timing repeats. Generation took 479 ms. Six representative traces were separately replayed through actual exported calc/sort circuits: all 419 next-token positions matched. That compiled subset took 5.762 seconds, excluding 16.686 seconds of export/load. The whole batch was not compiled-circuit replayed.

Signature checks rejected changes to the challenge, policy commitment and answer. Those signatures authenticate a result envelope, not model training. These measurements cannot establish an end-to-end training verification price or a viable production reward range. Files `incentive_progress/skill_track/run.py` and `results.json` record the profile, policies, source hashes, timing and scope.

### Usage-backed issuance as an alternative

A separately tested alternative ties training issuance to irreversible usage-fee burns. It preserves owner-free proposals and provider-only issuance, but changes the current pure-issuance funding model and is not adopted.

Let a usage payment return service fees to its compute provider and irrevocably burn D coins. The customer earmarks that burn to a canonical training objective. At most κD coins, for fixed 0 ≤ κ < 1, become eligible for future training rewards on that objective. Payment still requires its PoW-approved budget, verified eligible training results and duplicate-payment checks. One burn cannot create new credit through another campaign, epoch, receipt or track.

Consider a coalition controlling the customer, serving provider, trainer and allocator. Internal fee transfers cancel. If it funds D burned coins and captures every reward enabled by those burns, its net coin change is at most −(1−κ)D, before compute and other costs. This narrow bound makes self-funded reward farming lose coins even when computation is free. It requires irreversible, unrefunded burns, final ledger integrity and accounting for every rebate or subsidy.

| Self-funded example | Naive usage subsidy | Burn-limited subsidy |
| --- | ---: | ---: |
| Customer fee | 1,000 | 1,000 |
| Returned to colluding service provider | 900 | 900 |
| Irreversibly burned | 100 | 100 |
| Training issuance | 200 | At most 80 |
| Coalition net before costs | +100 | At most −20 |

Eight local ledger checks passed, including 10,000 randomized self-funding coalitions at zero compute cost, burn replay, earmarking, exhausted credits, invalid claims and receipt splitting. No randomized coalition gained coins; the least-negative observed net was −2. These are sequential integer-ledger tests with trusted finalized-burn and approval fixtures, not a deployed blockchain.

The bound covers rewards enabled by the coalition's own demand. It does not cover stealing rewards backed by other customers, false progress evaluations, governance capture, outside bribes or price manipulation. Honest demand credits must remain earmarked, and execution and usefulness checks remain necessary. Paying a fee is not proof of social value, and demand for a current model does not automatically justify a particular training update.

[Transaction Fee Mechanism Design](https://arxiv.org/abs/2106.01340) motivates analyzing miner-user coalitions rather than identities separately. [Barriers to Collusion-resistant Transaction Fee Mechanisms](https://arxiv.org/abs/2402.08564) establishes limits for specified combinations of incentive properties in transaction-fee mechanisms. Neither paper proves this training proposal; the coin-conservation argument above is deliberately narrower.

### Remaining funding choice

Pure issuance with independent evaluations can subsidize models before customers exist, but retains evaluation, admission and speculative-funding risk. Usage-backed issuance can bound self-funded demand farming, but requires real paying users and does not fund a model with no demand. A hybrid can reserve a capped research pool, but that unrestricted pool cannot inherit the burn-limited pool's anti-farming bound.

This design selects pure issuance for the research protocol. Customer-funded alternatives above remain comparison cases. A campaign can therefore begin before it has customers. Cold-start demand for the currency, the cost of independent verification and the incentive for independent allocators to buy useful progress remain open. The demand-matching experiment is available in `/tmp/tern-issuance-design/incentive_progress/demand_matching.py`, `demand_matching_results.json` and `FOLLOWUP.md`.

## 31 Exhaustive finite market test

A finite game now compares productive, extractive, cooperative, provider-only and abstaining strategies while retaining issuance exclusively for executing providers. The standard case has one miner-only participant and three compute-capable participants. Each miner supplies one credited work unit and authorizes one distinct job; allocation-only participants outsource to provider-only participants. No available provider means no outsourced execution.

The hypothetical allowance is 4,000 units, with PoW target four, mining cost 200, useful training cost 500 and extractive cost 50. Default useful acceptance is 0.95 and extractive acceptance is 0.01. A miner's approved share is 4,000 divided by the larger of four and total credited work. These costs, acceptance rates and coin value are assumptions, not estimates from CPU timings or the eight learning runs.

All 250 pure-strategy profiles and unilateral deviations were checked in each standard scenario. A case in which all four participants can integrate mining and training checks 625 profiles. An additional 45 sensitivity scenarios vary acceptance rates and privately captured model value. Idle, indifferent providers are retained in the equilibrium results.

| Scenario | Pure-equilibrium result |
| --- | --- |
| Completion-only payment | Three compute agents extract; miner-only agent abstains; zero useful work. |
| Independent progress gate | Three compute agents mine and train productively; expected net 250 each and 2.85 useful jobs. |
| All four can mine and train | All four choose productive work; expected net 250 each and 3.8 useful jobs. |
| Independent allocator with zero model benefit | Allocator abstains. |
| Allocator values each useful job at 300 | Four equilibria: three involve independent cooperation, while the noncooperative integrated-provider equilibrium remains. |
| Captured evaluation, or extractive acceptance 0.60 | Extraction is the unique pure equilibrium. |
| Useful acceptance 0.60 with no model benefit | All eight pure equilibria have zero useful work. |
| Additional verification cost 500 per job | All eight pure equilibria have zero useful work. |

The test also exhausts two-, three- and four-player joint role deviations from selected pure equilibria, allowing transfers within a coalition. The default progress-gate and all-integrated cases have no profitable deviation within this action set. Completion-only and captured-evaluation equilibria can also be coalition-stable while remaining entirely extractive. Stability alone is not usefulness.

With useful acceptance 0.60 and private model benefit 300, zero-work pure equilibria admit a joint deviation worth up to 240 additional units. Unilateral Nash checks can therefore miss a cooperative opportunity. Conversely, positive model value does not guarantee coordination into the cooperative equilibrium.

Under the existing pure-issuance requirement, the strongest supported research direction is to let compute providers earn their own PoW allocation rights, combine them with non-resettable independent progress evaluation, and qualify the resulting reward range including verification costs. Separate mining issuance is unnecessary in this conditional game. Independent allocation-only participants can remain optional; their participation cannot be assumed free.

The finite game does not model Sybil entry, changing PoW quantities, arbitrary evaluator capture, repeated-game strategies, endogenous token prices or the full continuous strategy space. Its approved jobs and acceptance probabilities are externally supplied. It establishes conditional equilibria, not a live permissionless market or a general incentive-compatibility theorem. The admission and evaluation counterexamples in Sections 29 and 30 remain valid. Local evidence is in `incentive_progress/role_game.py`, `role_game_results.json`, `role_coalitions.py`, `role_coalition_results.json` and `ROLE_GAME_REPORT.md`.

## 32 Two workers train one model and receive payment

Two CPU worker processes on one Mac started from the same 40-centre integer classifier. One received the 1,912 even-indexed training examples and the other the 1,911 odd-indexed examples. Each made one supervised Lloyd update, assigning digits to centres of their class and updating those centres. The coordinator replayed both updates and took the equal-weight mean of each pair of coordinates, rounding halves up.

The local chain checked five Groth16 proofs. Two bound the worker outputs to their respective shards and common parent. A third bound the merged checkpoint to those exact outputs. The last two established the parent and merged scores on the same 1,797 public test digits. The contract fixed two payee addresses and a rate of one unit **per worker** per additional correct answer, capped at 350 units each.

| Checkpoint | Correct out of 1,797 | How the score was checked |
| --- | ---: | --- |
| Common parent | 1,386 | On-chain score proof |
| Worker 0 alone | 1,667 | Independent Python audit |
| Worker 1 alone | 1,657 | Independent Python audit |
| Equal-weight merge | 1,657 | On-chain score proof |

**Both workers received 271 transferable test units**, for total issuance of 542. Their contract priced the team’s gain of 271 over the parent. Worker 0 alone scored ten higher than the merge, so the trial also exposes a limitation of equal team payouts. The payment measures team progress and leaves each worker’s marginal contribution undetermined. The contract rejected ten invalid claims, including a missing shard, a genuine score proof for an unrelated checkpoint and repeat payment. A fresh local setup reproduced the result. The shared round used its own contract and reference. Under Section 29’s proposed network-wide rule, a track that had already rewarded a score of 1,686 would pay zero for 1,657.

The two shard submissions and final settlement used 1,861,466 EVM gas in total, excluding deployment. In the separate single-model experiment summarized in the abstract, the candidate’s 384-byte score proof took 2.21 seconds to generate after setup and 2.05 milliseconds to verify natively. Its on-chain settlement used 412,284 gas after the two baselines had been certified. Those timing figures describe one score proof. Both experiments used public data and a single-party trusted setup.

## 33 Paying hosts from transfer fees

### Tested rule — one reserved unit per successful day

The hosting contract charged one existing token unit on each positive token transfer. Thirty test transfers funded a 30-unit reserve before one host’s lease began. For each of 30 simulated days the host could earn one reserved unit by responding before the deadline. Once the lease was funded, a day’s transfer volume had no effect on its payout. Application transfer fees funded the reserve. The chain accounted for EVM gas separately.

Each challenge used a future block hash to select a 256-byte chunk of the accepted checkpoint and one of its five training proof receipts. The host submitted the bytes, a proof binding them to the checkpoint and the requested receipt. A wallet also fetched and checked the complete 2,560-byte checkpoint and all five receipts over loopback HTTP.

**The host earned 29 units in 30 simulated days.** On day 13 the HTTP process was stopped and no response was submitted. After expiry the unused unit returned to the fee pool. Total supply stayed at 542. On a separate snapshot, the host submitted cached bytes on time while HTTP was still offline and earned that day’s unit. Payment therefore certifies timely delivery in a transaction. Continuous public HTTP service, independent storage and full-node operation would require other evidence.

Successful daily responses averaged about 399,000 EVM gas each, excluding setup and other transactions. The transfers that funded this lease were generated for the experiment. Real fee demand, host operating costs and profitability remain unmeasured.

### Proposed rule — a share of each day’s collected fees

Under the proposed rule, the hosting pool receives a preannounced fraction of eligible application transfer fees actually collected each finalized day. Each contracted slot has a weight set before the day opens. The weights sum to one across all contracted slots. A timely valid response earns the slot’s weight times that day’s hosting allocation, claimable once after the day closes. A missed share stays in the pool. A day with zero fees earns hosts zero for that day. Host payments create no new tokens.

For example, suppose a day collects 100 units in eligible fees, the hosting fraction is 20%, and two slots have equal weights. If both respond, each earns 10. If only one responds, it earns 10 and the other 10 stays in the pool. **Twenty percent is illustrative.** The local experiment implemented only the fixed daily lease. Testing the proposed rule requires several hosts, days with varying or zero traffic, and explicit treatment of rounding and finality.

### Reproduce the results

The experiment directory includes the contracts, verifier code, proofs, independent score audit and transaction receipts. From `experiments/score_proof`, `python3 shared_round.py --hosting` replays the recorded proofs on a fresh local Anvil chain with Python and Foundry. `shared/reproduce.sh --hosting` also rebuilds the training and proofs from the original data with Go. [Reproduce the shared training and hosting rounds](../experiments/score_proof/README.md)

## 34 Conclusions

A chain can pay two workers for improving one shared checkpoint and use fees on transfers of the earned tokens to pay a host for serving evidence about that checkpoint. Each payment has a checkable basis. The remaining economic test is whether independent participants choose objectives that produce models others use, and whether ordinary transfer traffic covers the cost of keeping those models available. The fixed lease establishes the accounting for one small model. Comparing it with the daily percentage rule under the same demand would show who bears the cost of quiet days.

## References

1. Satoshi Nakamoto. [Bitcoin A Peer-to-Peer Electronic Cash System](https://bitcoin.org/bitcoin.pdf), 2008. Computational issuance incentives and proof-of-work ledger consensus.

2. John R. Douceur. [The Sybil Attack](https://www.microsoft.com/en-us/research/wp-content/uploads/2002/01/IPTPS2002.pdf), IPTPS 2002. Multiple identities in decentralized systems.

3. Ali Ghodsi et al. [Dominant Resource Fairness Fair Allocation of Multiple Resource Types](https://www.usenix.org/legacy/events/nsdi11/tech/full_papers/Ghodsi.pdf), NSDI 2011. Scheduling across heterogeneous resource demands.

4. Congyu Fang et al. [Proof-of-Learning is Currently More Broken Than You Think](https://arxiv.org/abs/2208.03567), IEEE EuroS&P 2023. Spoofing attacks against specific proof-of-learning schemes.

5. Ilan Komargodski and Omri Weinstein. [Proofs of Useful Work from Arbitrary Matrix Multiplication, arXiv v4](https://arxiv.org/abs/2504.09971v4), November 13, 2025. Sections 2 and 6–7 examined for this revision. Also listed as [Cryptology ePrint 2025/685](https://eprint.iacr.org/2025/685); the December 2025 archive revision was also inspected through a [PDF mirror](https://opencryptology.org/2025/685.pdf), including the security definition and streaming-security discussion. That discussion still states a conjecture. Source PDF SHA-256: 9ace5d5ffe56fc5af8d11f3380ce94e766daaf8ca07a93adca69aa73c77c508a.

6. Oğuzhan Ersoy. [Verde Verification System In Production](https://www.gensyn.ai/research/verde-verification-system-in-production), Gensyn, November 24, 2025. Execution verification and refereed disagreement resolution.

Section 11 describes the Tern pilot, Section 28 reports CPU training and cache measurements, and Section 29 reports progress-payment experiments and counterexamples. The finite market in Section 31 tests assumed participant payoffs. The experiment directory linked in Section 33 contains the local verifier contracts, training and hosting receipts, independent score audit and reproduction scripts for Sections 32–33. The percentage fee rule and the participation of economically independent operators remain open to experiment.
