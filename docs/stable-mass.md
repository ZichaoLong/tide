# Stable mass reductions in the current instance

This implements the fixed Aggregate and KV Full formulas with stable local
arithmetic. It does not introduce positive-support floors, change allocation,
change epsilon, or add parameters/state. The fixed `math/` snapshot remains
`4f5b9f20a4030d68ee66ae2d26e34659a5e37234`. Qualification belongs to the recorded
source and device, not to the existence of these formulas.

## Reception

For nonnegative masses `m[..., E]` and transformed contents `v[..., E, D]`, let
`M=sum(m)` and `u=sum(m*v)/M` for `M>0`. `weighted_mean.py` scales masses by their
largest value before normalization. Binary mantissa/exponent contractions retain
the scale until the final product/reduction, so an intermediate `m*v`, `1/M`,
or `p*v` need not be representable separately. The result stays in FP32 for
FP32/BF16 payloads; CPU FP64 remains an optional diagnostic.

For incoming cotangent `g` the first-order composite VJP is

```
dm[i] = dot(v[i] - u, g) / M
dv[i] = (m[i] / M) * g
```

Centering and scaled contractions precede final conversion to each root dtype.
One positive mass has exactly zero self-mass derivative; other real zero-mass
edges retain their right derivatives. At `M=0`, the existing denominator-one
branch remains: `u=0`, `dv=0`, `dm[i]=dot(v[i],g)`. This is the declared branch
derivative at the origin. Structural padding is masked before this helper and
has zero derivative. Its static mask also reaches the helper, which removes
nonexistent padding mass roots before exponent restoration and range checking.
The existing clamp of negative raw mass remains outside.
Broadcast/shared uses sum their contributions; original source tensors retain
autograd version guards. Nonfinite public results or adjoints raise explicitly.
Those finite checks introduce host synchronization on accelerators; cost must
be measured and is not inferred from reduced arithmetic.

`scaled_arithmetic.py` normalizes the binary fraction and splits exponent
restoration into two bounded powers. The first product remains a normal number;
only the last rounds into subnormals. This avoids a device `ldexp` forming
`2^128` as a separate FP32 infinity when the actual product is representable.
True public overflow still reaches the explicit range guard.

A broadcast mean has one fraction per reception row and feature. The scale
helper decomposes these fractions before applying the per-edge exponents.
For large first-order calls the backward splits independent reception rows
until a block fits 32 Mi elements or every remaining axis belongs to one
shared-source reduction. A 32 Mi-element FP32 temporary occupies 128 MiB.
Weights, activations, gradients and other live tensors also contribute to the
device peak. Each broadcast source is fully contracted in binary parts inside
its block. The independent CPU checks include opposite user gradients above
the FP32 range whose sum is zero, a real range error, and restoration of a
Timed model and its AdamW state. [Gradient cases](../tests/test_stable_reception.py)
· [Optimizer continuation](../tests/test_weak_log_mass.py)

### Reception backward capacity measurement

The local D256-X_reverse mixed9 screen used a global batch of 64, four
Ascend ranks and 16 examples per rank. Two development seeds reached the
same mean-fraction decode in backward. A 2.58 GiB allocation failed with
2.49 and 2.03 GiB free respectively. These observations refer to the
original operator and that runtime. The requested allocation and free space
describe the point of failure. A successful end-to-end peak requires a
completed run. [Consumer calibration record](../../tide-learning-lab/docs/r3-local-window.md)

The following local CPU comparison used one fresh process per revision,
PyTorch `2.12.0+cpu`, four ATen threads, FP32 mass `[24,128,64]`, content
`[24,128,64,256]`, and cotangent `[24,128,256]`. With seed 62, the inputs
were generated in that order as `0.3 + rand`, `randn`, and `randn`.
After forward and a host allocator trim, a sampler read process RSS every
5 ms during `torch.autograd.grad(output, (mass, content), cotangent)`.

| Implementation | RSS before backward (MiB) | Sampled peak RSS (MiB) |
|---|---:|---:|
| Original `3ba32bb3` | 2,964.2 | 3,852.2 |
| Decode shared fractions first `8b472923` | 2,965.5 | 3,850.6 |
| Also tile independent rows `63377f15` | 2,964.0 | 3,314.5 |

The byte digests of the output and both source gradients matched across all
three executions. Run the independent oracle and forced-tile cases with
`python -m pytest -q tests/test_binary_parts.py tests/test_stable_reception.py tests/test_weak_log_mass.py`.
The 2026-12-02 CPU numerical regression list at `63377f15` passed 331 cases
and retained three known strict xfails. A separate small FP32 fresh-process
test restored the exact saved data and next forward, then advanced AdamW.
[Numerical regression list](../tests/numerical-regressions.txt) · [Fresh-process test](../tests/test_training_paths.py)

On December 3, 2026 both original 1 Mi-token development parents completed a
four-rank local Ascend screen with these two operator files from `63377f15`
applied to the frozen consumer source. Each seed trained on 131,072 tokens and
evaluated 16,384 selection tokens. The first seed saved all four ranks after
four updates and continued in fresh processes. A CPU readback verified that
each final rank consumed its own predecessor and reached the 16th update.

| Development seed | Train tokens/s | Selection NLL | Peak allocated / reserved (GiB per rank) | Sampled process HBM (GiB per rank) |
|---|---:|---:|---:|---:|
| 2026112001, with restart | 146.74 | 5.48546 | 56.57 / 57.60 | 58.32 |
| 2026112002, continuous | 185.46 | 5.40506 | 56.81 / 60.23 | 60.95 |

Each column reports its maximum across ranks and generations. Training rate
uses synchronized optimizer time and excludes restart and evaluation. The
consumer uses the continuous observation for its initial throughput estimate
and 62,409 MiB per card for admission. These measurements qualify this
model's short local screen. Target-site paired quality and timing determine
its formal recipe. [Run and restart evidence](../../tide-learning-lab/docs/evidence/r3-v6-reception-capacity.json)

## KV Full

`weighted_attention(..., mass_scaled=True)` composes, for each visible row,

```
M = sum(mask * w)
a = min(M, 1)
p = softmax(logit + log(w); mask and positive support)
y = a * sum(p * v)
```

This option preserves the original KV `clamp(max=1)` derivative at `M=1`.
It is distinct from pool allocation's first-branch `min` convention. Real zero
priors in a nonempty row retain their right derivative; entirely empty rows
use the Attention primitive's zero VJP. Structural masks remain structural.

The explicit math/tiled backward uses the unscaled output cotangent. Weak priors
are first rescaled by their row maximum; direct weighted exponentials avoid an
unnecessary log/exp round trip through tiny weights. The prior VJP combines
`a*exp(logit-logZ)` and `dot(g, v-mean)` with ordinary products where representable
and signed log-space otherwise, then adds the total-mass derivative. Weak Q/K/V
products retain binary scale until multiplication. This avoids the known
huge standalone prior derivative and prematurely underflowed `a*g` cases.
Tiling bounds temporary query/key/feature products; it does not promise that
arbitrary logits, centered dot products or final sums fit the requested dtype.

Ordinary native Attention kernels remain available. With `auto`, any visible
positive prior below `sqrt(finfo(accumulation_dtype).tiny)` selects the explicit
stable tiled path in inference and training. This is an execution threshold,
not a floor: no prior is replaced or dropped. Explicit native requests reject
that range. The bounded admission rule does not protect all possible extreme
logits/cotangents on native paths. BF16 payloads retain FP32 mass arithmetic and
mass-scaled output. FC's proven unit-prior binding retains its existing path.

## Historical origin and remaining boundary

- `169bf675` introduced a centered Aggregate VJP in the retired base.
- `2c11695c` introduced scaled means and fused mass Attention together with an
  explicit Shannon storage policy. Only stable-evaluation ideas are adopted
  here; `positive-floor-v1` is not adopted.
- `d21658c6` captured real downstream pool quotient-backward overflow;
  `d089dd05` repaired that independent implementation's multiplication order.
  Current regression checks reconstruct bounded arithmetic witnesses; retired
  full training checkpoints are not available and are not claimed replayed.

FP32's minimum positive subnormal is `2^-149`, not `finfo.tiny`. Truly
unrepresentable positive senders still fail under the current strict
Shannon/pool contract. Public values/gradients with genuinely excessive range
cannot be repaired by reordering. This work does not qualify new storage
policies, all extreme domains, higher-order derivatives, or task quality.

The Attention range checks cover the expanded Q/K/V roots, before later
autograd sums into a broadcast source or shared parameter. They do not guarantee
the range of every later shared-gradient accumulation or cancellation. Its
centered backward also uses the first stored value as an arithmetic anchor,
which may be structurally masked; an extreme finite masked anchor can exceed
an intermediate range even when the visible formula is finite. This is a
static implementation limitation, not a newly measured failure or proof that
every range exception represents a mathematically unrepresentable final VJP.
The composite hardening applies to mass-scaled KV Full. Ordinary native
amplitude multiplication and non-mass-scaled Attention retain their existing
range limits; the weak-prior fallback covers a whole call, not individual rows.
Scaled reductions still use finite-precision summation: extreme cancellation
can lose small terms even when the real result is representable, without
triggering a nonfinite check. Reception sums broadcast roots before its range
guard, but this does not qualify subsequent linear/shared-parameter accumulation.

Source/device qualification, retained deviations, small-graph repair costs and
retired-payload availability are recorded in the
[2026-11-19 evidence](evidence/stable-mass-20261119.md).

## Reproduction

In the matching private environment, directed checks are

```
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q tests/test_stable_reception.py tests/test_mass_scaled_attention.py
```

The same bounded primitive tests accept `TIDE_STABLE_DEVICE=npu:0` inside an
admitted frozen device job, keeping FP64 oracle calculations on CPU. The
`scripts.qualify_stable_mass` driver reuses the existing training-path checks
for inference, grad-enabled forward, repeated VJP, three continuing AdamW
updates and an actual fresh-process restored update. It records the selected
small diagnostic FFN/KV widths, unchanged thresholds and finite deviations;
these are mechanism cases, not the 9B performance workload. Submit through
`scripts/launch.py` with a fixed revision, new output path and explicit budgets.
