# Stage 1 native follow-up

Version2 trit-native runtime and unrolled training: [latent_stage1.md](latent_stage1.md).
The section below records the original PR284/version1 serve implementation and its limitations.

# Latent reason_more (the integer hybrid's optional recurrence)

Status: the recurrence runs in the numpy reference (tern/intref_latent.py) AND in the compiled decoder itself
(examples/hybrid_int_gen.tern serve=1 `reason`: the compiled program loads STEP/latent/, captures h, computes the
update and re-encodes the slot; no z from Python), checked step for step against the reference on the CPU
(tests/test_hybrid_latent.py, opt-in TERN_LATENT_SERVE_BIN, TERN_DEVICE=cpu). The GPU route is written (below) and NOT
run (no GPU here). The parameters are NEW and UNTRAINED: no checkpoint has a trained one.

## What a step is

One actor, one row. p = committed length, t = the last committed token (slot p - 1), h = the decoder's final residual
of the last position (Decoder.xlast), z (D,) int64 the actor's working state (0 at start / reset).

    (q, a)  = inorm(h_k, g_lat)                                   tern/intref_train.inorm (every BitLinear input)
    z_{k+1} = clampc(z_k + lin(q, a, W_lat, e_lat, 16, I32MAX), I32MAX)          tern/intref_hybrid.lin
    h_{k+1}, logits_{k+1} = forward(t at position p - 1 over cache [0, p - 1);
                                    residual after layer L_lat += z_{k+1}, clamped)   Decoder.steer / set_steer

- No token consumed, pos stays p, no slot added; slot p - 1 is RE-ENCODED (K / V of layers > L_lat rewritten under
  z, layers <= L_lat bit-identical). Context is reread (attention over [0, p - 1)); nothing external, no weight change.
- logits_{k+1} are the actor's ONE action distribution: reason_more, call, spawn, recv, answer or text are all chosen
  from it; there is no halt gate. The runtime intercepts a chosen reason_more before committing a token and calls
  reason_step instead.
- commit (a real token chosen): k (steps since commit) resets; z persists and steers every position fed after it
  (exactly hybrid_int_gen `steer=F start=S`). reset: z = 0, steering off.
- z = 0 steers nothing: zero parameters (make_params init="zero") are the plain decoder, logit for logit.
- Budgets: kmax steps between commits (latent.json, 1..64), total_max per state; past either LatentBudget.
- Refusals (Unsupported): a checkpoint without STEP/latent/ (old checkpoints: reason_more unsupported, never a
  thought token), a wrong latent.json version / shape, rows > 1, user steering on the same decoder.

## Parameters (opt-in, versioned)

STEP/latent/latent.json {kind: latent, version: 1, layer, kmax, trained, D}; lat.npy (D, D) int16 master (W8 =
rshr(P, 8)); lat.e.npy (D,) exponents; lat.g.npy (D,) Q16 gains. Written by intref_latent.save into a directory the
caller chooses (refuses an existing one); the checkpoint's own files are never touched. Default inference of every
checkpoint is unchanged (the only decoder change: forward_rows records xlast / tlast, bookkeeping).

## Actor state / save-load

State (z, k, total, total_max) is per actor: State.to_arrays / from_arrays. An actor's saved cache must carry it with
the decoder cache AND xlast / tlast (the re-encoding needs t and h). Isolation: each actor its own decoder (copy.copy
sharing weights, private K / V) and its own State; apply(d, lp, st) before feeding an actor's tokens points steering
at that actor's z (refuses another actor's / user steering).

## Compiled serve protocol (examples/hybrid_int_gen.tern serve=1)

    latent            -> latent <loaded 0|1> <layer> <kmax> <k> <total> <total_max> <h_valid> <version>
    reason [temp=0]   -> t <argmax>  /  end reason <k> <total> <sum of logits> <sum_i (i+1) z_i> <cached>
                         errors: `error latent unsupported` (no latent/), `error latent no_hidden` (no fed token since
                         reset / a load without state), `error latent_budget ...`, `error reason: greedy only`
    latent_reset      -> latent_reset 0   (z = 0, k = 0; h and total kept, as LT.reset)
    gen ...           commit: k = 0; ids fed steered by z (z = 0: unsteered); h captured after the reply when the
                      decoder's position is the cache's; steer= while z != 0 -> error
    save pre=PRE      also PRE_latent.npy: [version, k, total, total_max, h_valid, layer, n, ids checksum] + z + h
    load pre=PRE      restores it only if it belongs to the loaded cache (same n and ids checksum); absent or
                      stale: the zero state, no h; reset: the zero state
    gen ... steer=F   marks the actor user-steered: reason -> `error latent steered` until a gen without steer=
    serve option latent_total=N (default 256) = total_max.

Without STEP/latent/ every old request answers as before (gen / save / load / reset byte-identical behaviour; no
PRE_latent.npy written). CPU: h = d.X.X[NL] (cpu_step's, or prefill's pf_copy of the last row), update with
HM.inorm / HM.lin (the decoder's own integer ops), re-encoding = set_pos(p - 1) + Dec.feed under set_steer.
Where each op runs (TERN_DEVICE=gpu: written, NOT run; no GPU here):
- re-encoding of slot p - 1 (embed, every layer, attention over the cache, the steering add, final norm, head):
  the decoder's own step, Dec.feed -> mv_step / gpu_step on the GPU with the existing steer_add kernel, in its own
  gpu_batch_begin / _end; cpu_step on the CPU. The head is forced full (set_lazy false) before it.
- capture of h: d.X.X[NL], written by every step path (cpu_step; mv_step's dn_cube / gpu_step's last layer on the
  GPU; prefill's pf_copy of its last row), read with a tensor op (slice + contiguous) after the batch ended; a tensor
  op on a buffer queued work writes waits for it (docs/LANGUAGE.md "GPU batches"), so it is not a stale read. The
  copy is on the host (shared memory).
- the update z' = clamp(z + lin(inorm(h))) and the argmax: HOST tensor ops (HM.inorm, HM.lin's `@`, clamp), one row
  of D; not a GPU kernel, not labelled GPU-native. Moving it on-device (a mvlin with the latent matrix uploaded like
  the decoder's) is an optimization, not needed for correctness.
- h is invalid (reason refuses: no_hidden) when the decoder ran past the reply (GPU sampling chunks that stopped
  early: Dec.position > the cached count) or after a load without state.
- two-level heads (cfg NG > 0) are refused (`latent` reports 0; the reference raises), as the lazy head and greedy2
  differ from the flat argmax.

## Adapter interface (for tfs/act_rt.py; not wired yet)

    lp = LT.load(step, cfg)                 # None: latent = False (keep the unsupported_latent guard)
    st = LT.new_state(cfg, total_max)       # per actor, in RefPolicy.new
    LT.apply(dec, lp, st) before prefill    # every choose() with a feed
    lg = LT.reason_step(dec, lp, st)        # on <|act_think|>: replaces the pending logits; feed nothing
    LT.commit(st) after a real token        # LatentBudget -> <|act_err|> latent_budget

## Missing (honest)

1. GPU: run tests/test_hybrid_latent.py with TERN_LATENT_SERVE_BIN and TERN_DEVICE=gpu on a Mac (not run here); the
   source contract is checked (test_serve_source_device_contract), the bits are not.
2. Runtime: tfs/act_rt.py ServePolicy / RefPolicy wiring (interface above; serve: send `reason` on <|act_think|>,
   treat `error latent_budget` as <|act_err|> latent_budget, keep unsupported_latent when `latent` reports 0).
3. Sampled reason (temp > 0) is refused; greedy only, as ServePolicy.
4. Training: a backward through the recurrence (z feeds the residual of a re-encoded position; BPTT over k steps) in
   examples/hybrid_int_train.tern / tern/intref_bwd.py, and SFT/RL data where reason_more helps. Until trained, W_lat
   is identity (zero) or random, and nothing shows the model benefits from thinking.

## Training plan (not implemented; scope)

The recurrence is differentiable with pieces the integer trainer already has; what is missing is the unrolled graph.
Per reasoning site (position p - 1 of a document, K latent steps, the loss on the action token chosen after them):

1. Forward tape: the ordinary sequence forward (Trainer.forward) gives h_0 = the final residual at p - 1. Each step k
   is ONE extra row: token t at position p - 1, attending to the keys / values [0, p - 1) of the sequence and to its
   own, with z_k added after layer L. This is the shape of the BD3 training rows (mixed=, Trainer(mixed=M,
   dmode="bd3"): extra rows with their own mask over a clean prefix), so the extra rows reuse that masking route
   rather than a new attention kernel.
2. Backward, per step from K down to 1: the head / final-norm backward (ihead_bwd, inorm_bwd) on the row's loss;
   the row's layers > L (the existing per-row block backward, attention via iattn_bwd: gradients flow into the
   prefix's K / V as for any query row); at layer L the residual gradient IS dz_k (the steering add is the identity;
   the clamp's saturation masks it); dz_k -> the update's BitLinear backward (bitlinear_bwd / inorm_bwd with
   W_lat, g_lat) -> dh_{k-1} -> the previous row (or the sequence's row p - 1 for k = 1). z_{k-1}'s path is the
   identity plus the clamp.
3. Rows of the re-encoded slot seen by LATER positions (after a commit, positions >= p attend to slot p - 1 encoded
   under z_K): v1 truncates this (the loss only on the choice after the K steps; later tokens trained as ordinary
   rows with slot p - 1 as fed) and says so; v2 makes slot p - 1's K / V at layers > L the last step row's.
4. Parameters: W_lat (D x D int16 master + e, the integer rule like every matrix) and g_lat (a gain); the rest frozen
   in v1 (the model's tool / text behaviour unchanged), unfrozen in v2.
5. Data: act traces where the expert's choice at a site needs computation the prefix does not show (e.g. the tool or
   child to pick depends on a hidden composition), with K in 0..kmax and the K = 0 control; success = higher choice
   accuracy at K > 0 than K = 0 on held-out sites, not lower loss alone.
6. Order of work: numpy reference backward (tern/intref_latent_bwd.py) checked by finite differences of the
   float shadow and by exact integer replay; then examples/hybrid_int_train.tern latent= rows on the CPU against it;
   then the GPU trainer path. Estimated scope: the reference and its tests are a bounded change (~400 lines); the
   .tern trainer integration is larger (the extra rows touch the batched attention / tape code).
