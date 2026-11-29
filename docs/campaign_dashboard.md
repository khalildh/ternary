# Campaign round history

The campaign dashboard reads the active attempt's `device-status.json` for
current jobs, workers, events and traffic. It never fills gaps with the last
round's device records. During preparation, an absent snapshot means there are
no current assignments to display.

Previous rounds come from `receipts/*/receipt.json` and their saved device
snapshots. A guarded, verified receipt authorizes the displayed replay and
quality results; an interrupted attempt cannot display its uncommitted outcome
as an approval. Multiple attempts at the same round remain separate records.

Held-out losses are reconstructed from the saved Q16 sums and token counts.
The displayed mean gives each family equal weight, matching the gate's macro
comparison. Per-device training losses remain labeled as self-reported. These
measurements are policy likelihoods, not generated tool-use success rates.

`campaign_server` uses this projection directly. For an existing campaign whose
server source is already pinned, the optional compatibility entrypoint is:

```
python -m scripts.webgpu_train.campaign_dashboard CAMPAIGN CAMPAIGN_ID STATE --port PORT
```

It overrides only the dashboard method on the original server class. Copy the
new dashboard module and HTML into the frozen source tree without changing its
pinned files. Replace only the front-end process while no donor is transferring
work; retain the receiver and guard. The original campaign, checkpoint,
verification and evaluation pins still must pass. The dashboard never changes
receipts, checkpoints or quality decisions.
