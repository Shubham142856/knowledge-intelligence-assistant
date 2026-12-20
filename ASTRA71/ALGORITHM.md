# Candidate algorithm • selective correction with a bounded exact cache

The target is a context suggestion. The exact application path remains independent. Benchmark methods may only use state charged to their method. A hidden copy of all old labels would invalidate the experiment.

## Variables

Use normalized key x ∈ Rᵈ, one-hot value y ∈ Rᶜ and session-local fast and slow matrices F,S ∈ Rᶜˣᵈ. Maintain velocities U,V of matching shape, a bounded cache of verified key/value pairs, and a small set P of protected keys drawn from that cache. Cache entries include age and update count. Start tensors at zero. Separate offline parameters θ from transient session state. Generate x from a shared deterministic ID encoder for the first comparison. A learned encoder is a later crossed factor.

For each matrix M define prediction Mx and loss ½‖y−Mx‖². Surprise r = ‖y−Fx‖²/2. A surprising unconfirmed event has zero write permission. Repeated high surprise can indicate bad inputs or collisions. Track these separately.

## Interference and candidate updates

A delta write ΔM = η(y−Mx)xᵀ perturbs another key z by η(y−Mx)(xᵀz). For a protected set P with weights aᵢ ≥ 0, measure **actual** candidate damage

    D = Σᵢ aᵢ ‖ΔF zᵢ‖² / max(ε, Σᵢ aᵢ)

Exclude the edited key. Use equal weights first. Select protected keys from most recent distinct cache entries without future queries. Report empty-set frequency. Inspect damage on separate unseen probe keys in the evaluator only.

Compare three write directions or corrections separately.

1. Standard delta uses u=x. Keep this as the default.
2. Protected-direction control uses A = λI + Σᵢ aᵢ zᵢzᵢᵀ and u = solve(A,x) / (xᵀsolve(A,x)). This minimizes uᵀAu subject to xᵀu=1 by a Lagrange multiplier. λ>0 regularizes the solve. Compute once and reuse. This is related to [IA-DeltaNet](https://arxiv.org/abs/2611.34985). The bounded sample differs from its full history. For large d compare a diagonal solve and record when it degenerates to ordinary delta, as can happen with equal-magnitude sign vectors.
3. On an edit with an exact cached prior y_old, test ΔM=(y−y_old)xᵀ. This is inspired by [Exact-Diff](https://arxiv.org/abs/2612.13272). It cancels opposite edits only if the feature is stable and the intervening operations preserve that linear contribution. On a miss, use ordinary delta and count the miss. Give other cache methods the same old-value access. Disable decay and momentum for the clean comparison.

## Two timescales

For each trace j independently use its own residual and candidate direction. Begin with fixed coefficients. Then replace the coefficients by a small shared gate taking log(1+r), cache-hit flag, change flag, normalized age, current margin and collision proxy max |xᵀzᵢ|. Never pass ground-truth future labels.

    H'_j = β_j H_j + η_j (y − M_j x) uᵀ
    M'_j = (1 − α_j) M_j + H'_j

H denotes velocity. Constrain 0≤β<1, 0≤η≤1 and 0≤α<1. Choose slower learning and smaller decay for S. A rejected candidate freezes both velocity and weights. Compute D on the final proposed displacement including decay and momentum. Cap norms and reject nonfinite values. Unit step on an isolated normalized key gives exact recall only for the plain no-decay, no-momentum update.

## Deterministic reference controller

```text
on event(e):
    verify scope, generation, consent and sequence
    if deletion: invalidate generation and rebuild permitted state, then return
    if unconfirmed or duplicate: return unchanged
    old = cache.lookup(e.key) before replacement
    protect recent distinct keys except e.key
    propose fast and slow updates without mutating stored state
    if proposed damage is within calibrated budget: commit fast candidate
    otherwise: preserve fast state and record deferred write
    if independently repeated confirmation agrees and slow damage passes:
        commit slow candidate
    if correction invalidates a prior value:
        invalidate its slow suggestion until rebuilt or revalidated
    cache.replace(e.key, e.value) even when both proposals fail
    commit sequence and state atomically
```

If a cache entry hiding stale latent state is evicted, suppress neural reads for that key using a charged invalidation marker. When marker space is exhausted clear the affected trace and velocity. Use a generation reset for deletion. A stale trace must never be revived by a later cache miss. Replaying the same event is not independent confirmation.

At query time return exact hits first. For a miss compute logits ℓ = ρFx + (1−ρ)Sx. Begin with ρ=0.75. Calibrate temperature T on development requests. Reject empty state, invalidated keys, unknown scope and insufficient top-two probability margin. Use held-out unknowns to fit a separate acceptance threshold. A high softmax alone cannot prove prior membership. When unsure ask for the slot explicitly. All suggested choices require confirmation.

## Training plan

1. Implement scalar reference and vectorized PyTorch versions. Compare per-step states in float64 before optimizing. Keep inference state float32. Separate batches by session and mask padding, resets and rejected updates.
2. Overfit 16 training families to test gradient flow. Generate fresh training streams with gaps 0–4. Preregister extrapolation gaps. Train only the coefficient network first, then a learned projection in a separate experiment. Use truncated backpropagation every 32 events. Detach across windows, reset at true boundaries.
3. Minimize mean query cross-entropy on known keys plus binary known/unknown loss, average protected damage and an expected-write penalty. Start weights 1, 1, 0.1 and 0.01. Use soft update gates in training and report the gap to hard decisions. Do not backpropagate through permission checks. Exclude cache-only answers from the auxiliary latent recall head evaluation only when explicitly reporting cache misses. Also report all-query performance.
4. Start AdamW at 0.001, gradient norm limit 1, batch 8. Track gate saturation, update norms, numerical failures, per-gap errors and memory use. Compare to matched training with writes disabled and a same-checkpoint freeze. Select on development only.
5. Budget for two traces with momentum is 4cd floating-point numbers before encoder, cache, gate and metadata. A dense solve uses O(d³) time and O(d²) workspace. Prefer diagonal or ordinary updates when the measured cost outweighs benefit. Use the same dynamic-state cap for every admissible method.

## Failure and recovery

If all writes are rejected, inspect scaling and empty protection sets. If all writes pass, compare damage by collision quantile and remove the controller as a control. If slow state blocks legitimate changes, reset slow state on correction and compare with one trace. If overfit fails, check feature collisions, target alignment and reset masks before increasing compute. If old values leak after deletion, disable all learned reads and replay the isolation suite.
