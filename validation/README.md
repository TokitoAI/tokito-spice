# Comparing the solver with ngspice

Run this Linux development harness on a trusted upstream source checkout. It uses Python 3, Git, rustc and a separate ngspice reference executable. The library never launches these tools. The runner sets resource limits and filters deck instructions. It does not sandbox either executable.

From this repository root run

```sh
export NGSPICE_SOURCE=/absolute/path/to/ngspice-source
export NGSPICE=/absolute/path/to/ngspice
validation/verify.sh
```

Use ngspice 47 with XSPICE and CIDER enabled for the broadest coverage. The harness compiles the solver directly from the working tree. Use a clean checkout to match the recorded revision. The command overwrites previous output. Use a separate copy to preserve a run.

Each generated CMC case records the temperature, fixed biases and AC stimulus. The generator expands all temperatures and bias-list entries in each specification. DC decks sweep the full range. AC and noise decks cover every sweep point separately.

The inventory records source decks, generated device cases, non-deck files and reasons for exclusions. Some upstream control programs are converted into analysis cards for comparison. Their rows carry the mode `control-derived`. A pass on such a row covers the derived circuit only. It cannot establish script compatibility.

Read `REPORT.md` alongside `inventory/exclusions.tsv` and `results/results.jsonl`. The report returns nonzero while any row is missing, excluded or short of a full numerical match. For a short diagnostic use `verify.sh --only '^tests/filters/'`. The report still counts every unrun row. Use `--keep-all` to retain raw files and probe output for passing cases too.

The comparison divides absolute error by the sum of the absolute floor, a relative term and a scale term. A ratio above one misses the tolerance. Magnitude and phase are checked separately, with a relative amplitude cutoff for undefined phase. Missing vectors and reference integration discrepancies remain visible. A passing waveform alone does not validate measurement output, application behavior or every dialect of a model.

Rows marked `include-derived` expand plain relative model includes from the trusted reference checkout. The harness rejects absolute paths, paths that resolve outside the tree, recursion, excessive input and included control blocks. Both solvers receive identical flattened text. This measures model and solver behavior independently of Studio's file picker.

For `control-include-derived` rows the harness translates analysis requests before resolving model includes. The comparison covers the resulting dot cards. It does not test the original control program. The runner checks the SHA-256 of the inventoried input before execution.

Rows marked `library-derived` resolve `.lib filename section` at the call site, including inside subcircuits. Section names are case insensitive. The probe receives the selected cards in `deck.cir`. The reference runs `reference.cir` with native ngspice library selection. The runner copies complete libraries to private filenames and rewrites dependency paths. For `control-library-derived`, both inputs first undergo the same control translation. The comparison covers the requested analyses and excludes script assertions.

The JSON inventory and result record the source and derived SHA-256 digests. The `library` field lists input paths, file digests, staged names and digests, and the source line, destination and section of each selection. Root line numbers refer to the translated input when control translation applies. The runner checks provenance again before launching either solver. Changes to an unused section also require a new inventory.

Paths must be literal, relative to the containing file, inside the checkout and free of symlinks. Inputs are limited to 1 MiB, 128 files including the deck, and 16 nested calls. Repeated expansions count against these limits. The resolver rejects recursive selections, ambiguous or missing sections, unsupported directives, plugins, file operations and control blocks in library files, including unused sections. Missing PDKs and variable paths stay excluded.

With the environment above, run `python3 -m unittest test_includes` in this directory for resolver tests. Use `verify.sh --only '^tests/regression/lib-processing/ex' --keep-all` for an inspectable comparison of the upstream examples.

A deck that occurs in multiple directories runs once per eligible path. The JSON inventory records the first path with matching file bytes as `same_content_as`. This identifies repeated inputs even when the paths resolve different local libraries. Count distinct file hashes separately when assessing test diversity.

### Solver paths and regression checks

The direct operating-point solve is available with both `Limits::Bounded`
and `Limits::Unbounded` for eligible networks of positive resistors,
capacitors and independent sources. Ideal voltage sources must fix distinct
nodes to ground-referenced voltages. The solver checks voltage and current
corrections and falls back to the general solver for unsupported or poorly
conditioned networks.

Linear transient steps can reuse factors in either limit mode for eligible
circuits with independent sources, resistors, capacitors and inductors,
including mutual inductance. A change in the integration coefficient requires
new factors. Bounded runs cap pivot fill. Shunts, explicit pivot settings and
unsupported devices use the general path, as do steps that fail the guarded
solve.

For eligible unbounded voltage or current source sweeps with resistors,
independent sources and supported diodes, DC continuation reuses the stamp
layout, free-node ordering, precomputed linear Jacobian entries and band
workspace. Each Newton correction rebuilds the reduced numerical Jacobian
with the current diode conductances and factors it in place.

The reusable AC path requires an unbounded sweep with at least five
frequencies in one grid and plain sparse stamps of suitable bandwidth. It
reuses the ordered matrix layout and checks each solution against the
original equations. Unsupported sweeps and rejected solutions use the
ordinary solver.

For `.ac` with plain sparse stamps, if nonzero conductance or capacitance
coefficients in a row differ by more than eight orders of magnitude within
their own group, the solver rebuilds the stamps with compensation and carries
the low-order terms through complex sparse elimination. This path works in
both limit modes, honors explicit pivot options and factors each frequency
separately. It can cost more than the ordinary sparse solve. Dense systems and
sparse stamps requiring frequency-dependent fixups are outside this path.

Separate diagnostics compared three saved node voltages at all 66 frequencies
of two RC ladder circuits with an 80-digit complex tridiagonal solution. Across
both ladders and their tested solver configurations, the maximum relative
magnitude error was `7.09e-15` and the maximum absolute phase error was
`8.25e-13` degrees.

In the separate direct comparison with ngspice, the less extreme ladder met
the existing tolerance with a maximum error ratio of 0.85. The extreme-scale
ladder still exceeded that tolerance, with a maximum ratio of 2.43 in both
tested configurations. For that ladder, ngspice's maximum relative magnitude
error against the 80-digit solution was about 1.23%, and its maximum absolute
phase error was about 0.335 degrees.

Run the focused tests from the repository root. The tests use analytic
solutions, general-solver comparisons and stored reference values.

```sh
cargo test --offline --test resistive_op --test dc_speed --test ac_speed \
  --test linear_transient --test bjt_latch --test disto_ac
cargo test --offline --lib five_pin_evaluation_preserves_channel_derivatives
NGSPICE_SOURCE="${TMPDIR:-/tmp}" \
  python3 -B -m unittest discover -s validation -p test_soi_alias.py
```

The distortion cases check DC bias with `ac=` resistors and small diode and
MOS harmonics and intermodulation products. Differences remain in extreme
`ac=1T` cases and in very small higher harmonics. The BJT cases cover latch
startup, substrate leakage and multiplier scaling. The five-pin SOI check
compares the reduced derivative evaluation with the full evaluation.

The `.sens` analysis uses the general DC bias solve before differentiating
device residuals. Roundoff in the direct resistive solve could introduce a
small voltage drop across an unloaded resistor and make a zero derivative
appear nonzero. The `resistive_op` regression checks that the output voltage
of an unloaded RC network has exactly zero DC sensitivity to its resistor.

### Standalone diodes in deep reverse bias

The general DC solver and eligible unbounded DC continuation limit Newton
corrections using the intrinsic diode junction voltage. This allows large
steps deeper into reverse bias while limiting entry into and changes within
forward bias. With `rs`, the intrinsic voltage is measured behind the linear
series contact. Beyond the usual 1 MV device voltage check, the model accepts
finite reverse-junction voltages for standalone diodes without breakdown or
tunneling. Current-driven circuits with little reverse leakage can reach
these voltages through `gmin` alone.

Each active standalone diode receives one junction `gmin`, independent of
`area` and positive `m`. Physical terms retain their scaling, including
saturation current, series conductance and depletion capacitance. Explicit
`m=0` uses negligible physical scaling and a negligible shunt to keep any
internal node connected. A tiny positive `m` still receives the full `gmin`.
In a separate eight-point reverse sweep of an `m=3` series diode, the maximum
error against ngspice 47 across two saved voltages was 0.00187 of the existing
DC comparison tolerance in each limit mode.

In a separate check with a 100 µA reverse current source and the default
`gmin`, the DC source-current sensitivity was about `-1e12 V/A` with either
`rs=0` or `rs=13` ohms. DC sensitivity to the source, operating-point voltage,
AC magnitude and transient voltage agreed with ngspice within `1e-5` relative
in this check. With `rs=13`, the DC sensitivity to the diode's `rs` differed.
Tokito reported about `-1e-4 V/ohm`, while ngspice reported zero for that
partial in the reference run.

For AC sensitivity to `rs`, the direct contact derivative uses the forward
and adjoint currents through the intrinsic junction admittance. A finite
difference accounts for the bias shift. In a separate reverse-bias check
with a 1 µA AC drive and unit contact scaling, the expected derivative has
magnitude `1e-6 V/ohm` and phase 180°. The probe reported `1e-6 V/ohm` at
`rs=0` and `9.9998873e-7 V/ohm` at `rs=13`, both at 180°. The underlying
AC solve remains ill-conditioned in the nonzero-resistance reverse-bias case.

Run the diode and compensated AC regressions offline from the repository root.

```sh
cargo test --offline --test dc_speed --test multiplicity --test ac_speed
cargo test --offline --lib prepared_diode_reuses_private_junction_across_bias_and_refreshes_on_edits
```

The diode tests cover reverse DC continuation and forward reentry, DC
source-current sensitivity, AC and transient startup, and the effects of
`area`, fractional `m` and explicit `m=0`. The AC regression checks magnitude
and phase against the closed-form response of a series resistor chain with
an end capacitor, with and without explicit pivot options.

The `dc_speed` AC sensitivity regressions check magnitude and phase at
`rs=0` and `rs=13` in both limit modes. They cover reverse current bias,
area, multiplier and temperature scaling, AC source phase, and forward bias
with depletion capacitance and diffusion charge. The recorded AC sensitivity
test run passed 979 tests across 27 targets.

### HiSIM2 cutoff AC diagnostics

In eight investigated HiSIM2 PMOS cutoff AC cases, subtracting nearly equal
surface potentials produces different rounded channel voltage drops. The
largest resulting terminal current discrepancy in those cases was about
`7e-17 A`. This accounts for the magnitude and phase failures in those rows.

### Stock bounded comparison

The completed comparison against ngspice 47 used the same 14,204 eligible
cases for baseline `17cfde2` and candidate `7cf6390`, with 1,344 inventory
entries excluded. Both used the stock comparator and tolerances from
`17cfde2`.

| Outcome | Baseline | Candidate |
| --- | ---: | ---: |
| `PASS_FULL` | 13,867 | 13,868 |
| `BOTH_REJECT` | 76 | 76 |
| `FAIL_NUMERIC` | 115 | 118 |
| `NEAR_MISS` | 16 | 16 |
| `PASS_PARTIAL` | 34 | 34 |
| `PROBE_ACCEPTS_REF_REJECTS` | 11 | 12 |
| `PROBE_REFUSED` | 16 | 17 |
| `PROBE_TIMEOUT` | 17 | 14 |
| `REF_NONDETERMINISTIC` | 4 | 4 |
| `REF_TIMEOUT` | 46 | 43 |
| `REF_TOO_LARGE` | 2 | 2 |
| **Total** | **14,204** | **14,204** |

All 13,867 baseline full matches held. A serial baseline rerun reproduced
all seven changed outcomes, each of which had timed out in the original
baseline. The extra full match also occurred in the baseline rerun.
The sensitivity check in `fam/multi_analysis_all` had 26 passes and 35
missing vectors.

The upstream BSIM3 SOI `ring51.cir` decks yielded no usable comparisons.
The probe timed out for FD and PD, and ngspice timed out for DD.

### SOI comparator alias check

For real transient plots the updated comparator can match ngspice's
`v(@m1[vbs])` to Tokito's `@m1[vbs]` when the exact reference name is absent
from the probe and the alias is unambiguous. A separate check with this alias
passed both reference signals for PD `RampVg2.cir` at the existing tolerances.
The stock bounded comparison recorded `PASS_PARTIAL` because the probe output
lacked one vector under its reference name.

### BSIM3 SOI iteration and ring oscillator diagnostics

Eligible unheated BSIM3 SOI FD and PD devices with no resistive body contact
or internal drain or source series nodes use device-local voltage limiting.
Startup uses the signed threshold and supports instance `icvgs`, `icvds`
and `icvbs`. The `off` flag affects PD startup, while FD ignores it.
Transient prediction and retries use accepted device history, including the
floating film bias. DD, BSIM4SOI and other supported devices outside this
scope use general iteration. Instance IC parameters remain unsupported
outside the eligible SOI path. The small neutral-body recombination cutoff
applies only to BSIM3 SOI PD. BSIM4SOI retains the term.

Eligible unbounded sparse transient Newton solves reuse a verified stamp
sequence and can replay the sparse solve order with current coefficients.
A changed stamp sequence falls back to ordinary stamping. If sparse solve
replay is declined, the solver uses ordinary sparse factorization. Bounded
runs use ordinary stamping and retain their entry limits. SOI model
coefficient lookup preserves exact parameter names. Saved voltages for
internal nodes containing `#` resolve once, while recognized device
diagnostic fields still use diagnostic reads.

Separate unbounded diagnostics ran the FD and PD `ring51.cir` transients to
50 ns with an extended wall-time allowance outside the stock bounded
harness and its 30-second limit. These measurements used an earlier probe
from this change, before the recombination cutoff was restricted to PD.
The probe took 24.32 s for FD and 104.34 s for PD, including the PD DC sweep.
The timing diagnostic linearly interpolates only rising crossings of 1 V
on `v(out25)` in both decks. Periods are intervals between those crossings.

| Deck | Rising crossings (ngspice / Tokito) | Last three periods, ngspice (ns) | Last three periods, Tokito (ns) |
| --- | ---: | --- | --- |
| FD | 22 / 22 | 2.2538, 2.2531, 2.2456 | 2.2433, 2.2357, 2.2406 |
| PD | 30 / 30 | 1.6236, 1.6323, 1.6294 | 1.6275, 1.6366, 1.6347 |

The strict waveform comparison failed on 57 of 60 common FD transient
signals and 161 of 165 common PD transient signals. All 165 common PD DC
signals passed. The PD DC and transient plots each had 19 reference-only
diagnostic vectors.

After a failed Newton solve, transient retry restores the last accepted
solution if machine epsilon times the magnitude of any failed iterate value
exceeds `reltol` times the magnitude of the corresponding accepted value plus
`vntol` for a voltage or `abstol` for a current. Smaller iterates are retained.

In separate ngspice 47 diagnostics, the 41-stage PD ring run to 0.6 ns
matched all 25 accepted points with a worst sampled voltage difference of
`2.4e-12 V`. The 51-stage PD ring run to 3 ns matched all 142 accepted points
with a worst voltage difference of `5.3e-9 V`. The 10 ns run still differed
in accepted point count (1,043 for ngspice and 1,056 for Tokito). In the
31-stage PD ring run to 3 ns, ngspice rejected a step that Tokito accepted
after 79 iterations. Roundoff grew within that solve, before retry could act.

The offline regression uses the 41-stage ring to check accepted and rejected
point counts, accepted times and four sampled voltages against stored
ngspice 47 values. The recorded retry checks passed the full Rust test suite,
Clippy with `-D warnings` and formatting.

```sh
cargo test --offline --test soi_iteration step_after_a_divergent_solve_keeps_the_accepted_bias
```

### Larger-deck checks

The larger-deck checks used the harness at `83dd242` and a probe built from
`b89822e`. The diff between these revisions affects only an AC row pivot test.
Of the 19 decks, 14 passed the numerical comparison. The bounded probe
refused the other five at the 4,096-device expansion limit. In the separate
paired controls, `grid40`, `tran_pwl_rc` and `rc100_tran` failed the
byte-for-byte output check against the baseline
preflight. Corresponding numeric values differed by at most `4.92e-15`.

In a separate unbounded run at `b89822e`, all five decks refused by the
bounded probe passed the numerical comparison. Both engines exited
successfully and reported the same number of points on each deck. Wall times
and peak resident memory are from this run.

| Deck | Points | ngspice wall (s) | Tokito wall (s) | ngspice peak RSS (KiB) | Tokito peak RSS (KiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `grid60` | 1 | 5.656 | 1.087 | 22,184 | 17,680 |
| `rc4000_ac` | 251 | 1.021 | 7.595 | 18,936 | 20,120 |
| `rc4000_tran` | 2,069 | 11.042 | 6.194 | 19,244 | 23,808 |
| `rc8000_ac` | 251 | 0.885 | 5.170 | 27,248 | 33,628 |
| `rc8000_tran` | 2,069 | 30.191 | 33.791 | 27,196 | 40,856 |

### HICUM/L2, MESFET and HFET iteration

With `NGSPICE_SOURCE` and `NGSPICE` set as above, use ngspice 47 at revision
`a80f6e3` for this comparison. Run from the repository root.

```sh
validation/verify.sh --only '^(tests/(mes|mesa|hfet)/|examples/hicum2/|fam/(bjt_hicum|hfet|mes)|qa/hicum2/)'
```

The HICUM/L2 iteration holds junction voltages, the internal base-resistance
drop and the temperature rise. It limits junction and breakdown voltages and
predicts junction voltages from accepted transient points. This path applies
to eligible NPN models. PNP and some substrate, avalanche and self-heating
configurations use the general solver. The HICUM/L2 `uic` startup on the
limited path uses terminal node voltages. Instance `ic*` values combined with
`uic` are rejected with an error.

The Statz MESFET uses gate-junction and channel limiting and reuses accepted
gate charge. HFET1 (level 5) tracks separate capacitive contact voltages.
HFET2 (level 6) applies gate-junction limiting. Both HFET levels cover `off`
startup and instance `icvds` and `icvgs` under `uic`. MESA levels 2 through 4
are included in the comparison and use the general solver.

The command selects 1,467 cases. Before and after these changes, 1,462 of them
recorded `PASS_FULL`. The same five exceptions appear in both runs, as
described below.

Both runs recorded `FAIL_NUMERIC` for `tests/hfet/inverter.cir`. ngspice 47 can carry HFET1's inverse flag from a
reverse-biased instance into a forward-biased instance. The offline
mixed-instance check tests both instance orders against ngspice currents
obtained with each instance isolated.

Both runs hit the 30-second probe limit for
`examples/hicum2/hic2_tran.sp`. For `examples/hicum2/hic2_noise.sp`, the
common vectors met the comparison tolerances, and missing individual
noise-source vectors left the result at `PASS_PARTIAL`. Both runs also
recorded reference timeouts for `tests/mesa/mesa-12.cir` and
`tests/mesa/mesa12.cir`.

Run the offline Rust checks from the repository root. They use stored
reference values and require no ngspice executable.

```sh
cargo test --offline --lib hicum
cargo test --offline --test hicum_iteration
cargo test --offline --test zfet_iteration
cargo test --offline --test multiplicity fet_junction_gmin_scales_once_with_m
```

The HICUM/L2 iteration tests run ten synthetic NPN transients. Each test
checks the accepted point count and compares six sampled points with ngspice 47
to within 1e-8 relative in time and 1e-7 V in node voltage. The circuits cover
amplifiers, switching, `uic`, `m=3`, self-heating, delayed charge, breakdown,
tunnelling and the collector barrier. Separate checks cover `off` startup,
rejected `ic` values and a PNP operating point that mirrors the NPN result.

These samples do not establish complete HICUM/L2 transient parity. Separate
exploratory circuits, outside the 1,467 cases, still differ from ngspice 47.
Examples with non-quasi-static delay (NQS) or without `cjci0` drift by up to
about 70 microvolts. Long amplifier runs with `m=3` or `area=3` accept a
different number of time points. The comparison tolerances are unchanged.

The HFET and Statz cases check transient time grids and sampled voltages.
The multiplicity check covers junction `gmin` for Statz MESFET, JFET level 2
and MESA levels 2 through 4, including fractional multipliers, area scaling
and high-impedance gate bias.

### Digital event listings

For reviewed XSPICE stimulus, RAM and state-machine programs, the harness checks
the upstream program digest and the inventory hashes of its sibling tables.
Both engines receive those tables in a temporary directory. Each event must
match in sequence, state, strength and time (within 1e-17 s or 1e-9 relative).
The state-machine program also redirects VCD output. This command is excluded
from both runs and recorded in the result, so matching events there count as
`PASS_PARTIAL`. No expected event data is embedded in the probe.
