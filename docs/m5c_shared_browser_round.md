# Shared browser rounds

Set `workers_per_round: 2` in a newly pinned campaign to split the balanced
18-example schedule into two contiguous nine-example shards. Each includes its
own training data and the retention validation example, and starts from the same
approved package. Devices must use different worker names. A name is assigned to
only one shard; reconnecting that name returns its existing assignment.

Both uploads must be staged before host verification begins. The host releases
the upload receiver, replays each job serially, compares every mutable output
file exactly, and performs one equal-weight merge of the raw replay states in
lambda/master space with reset momentum. It evaluates the combined candidate
once using the existing pinned gate. Neither shard is individually promoted.
One missing or invalid shard cannot promote a partial combined result.

The accepted-upload timestamp is part of the pinned staged handoff, allowing
replay after the admission deadline without allowing new late uploads. Failed
staged attempts are retained under the receipt directory for operator recovery.
Partial receiver-process restart/resumption before both handoffs exist is not
automatic; those files remain recoverable, and the controller may start a new
attempt. The 25% free-memory guard and serial native GPU verification still apply.

`/llm` shows worker names, reported GPU adapters, shard assignments, reported
steps/loss, upload status and last-report age. Telemetry requires the assigned
worker's upload ticket and is display-only; it does not authorize verification
or promotion. Status snapshots remain available while the receiver is offline.

The training page keeps its worker in a persistent navigation shell. Campaign
and device dashboard views are same-origin frames inside that shell; history
navigation and returning to training preserve the worker and its state. Reloading,
closing the tab, leaving the app, browser termination or device suspension can
still interrupt training. The page requests a browser warning on unload during
active work; that warning is not guaranteed on mobile.

Validation uses two real tiny CPU donor processes over HTTP, recovery from
pinned staged handoffs after lease expiry, exact native replay of both jobs,
the existing integer merger, a rejecting fixture gate, corrupt-upload rejection,
and telemetry ownership checks. Browser tests exercise persistent navigation
and OPFS cleanup in Chromium and WebKit. These fixtures do not establish a
completed physical MacBook+iPhone shared full-model donation; that requires the
two devices to finish the newly prepared round.
