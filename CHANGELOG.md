# Changelog

## 0.1.1 - 2027-01-01

- Return a parse error for malformed nested current probes in expressions
  that previously caused a panic.
- Solve eligible grounded resistive operating points directly and reuse
  factors across eligible linear transient steps. Both paths support bounded
  and unbounded runs and fall back to the general solver when their checks fail.
- Reuse topology, precomputed linear Jacobian entries and band workspace for
  eligible unbounded DC source sweeps. Rebuild and refactor the numerical
  Jacobian for each Newton correction.
  Reuse the sparse matrix layout for eligible unbounded AC sweeps and verify
  each frequency solution against the original equations. Use compensated
  stamping and elimination for strongly imbalanced plain sparse AC matrices.
- Preserve the DC bias when `.disto` uses a resistor's `ac=` value. Improve
  the extraction of small harmonics and intermodulation products.
- Use the general DC bias solve for `.sens` to avoid spurious derivatives
  from roundoff at zero resistor voltage drop.
- Allow large reverse-bias DC corrections for standalone diodes without
  breakdown or tunneling, including models with series resistance. This also
  improves the bias used by sensitivity, AC and transient startup.
- Apply one junction `gmin` per active standalone diode. Physical current,
  series conductance and charge retain their multiplier scaling. An explicit
  `m=0` disables the instance.
- Calculate AC sensitivity to standalone-diode `rs` from the intrinsic
  junction currents, including at `rs=0`, and account for the change in bias.
- Check BJT startup convergence per transistor copy and exclude substrate
  current from the collector or base convergence test it enters.
- Evaluate derivatives only for the active pins of eligible unheated,
  fully depleted BSIM3 SOI devices.
- Add device-local voltage limiting, startup biases and accepted-history
  prediction for eligible unheated BSIM3 SOI FD and PD devices. Other
  supported SOI configurations use general iteration. Apply the small
  neutral-body recombination cutoff only to BSIM3 SOI PD and retain the term
  in BSIM4SOI.
- Reuse verified stamp sequences and sparse solve order for eligible
  unbounded transient Newton solves, with ordinary stamping and
  factorization as fallbacks when replay cannot be used.
- Retry a failed transient Newton solve from the last accepted state when
  roundoff in the failed iterate exceeds the voltage or current convergence
  tolerance at that state.
- Resolve saved internal-node voltages once and preserve exact SOI model
  parameter names in coefficient lookup.
- Record the completed stock bounded comparison against ngspice 47 at
  `7cf6390`. All 13,867 full matches from `17cfde2` held across 14,204 eligible
  cases. A serial baseline rerun reproduced all seven outcome changes.
- Match both PD `RampVg2.cir` signals in a separate comparator alias check.
  The stock comparison recorded a partial pass for this deck.
- Verify that all five oversized decks refused by the bounded probe pass
  the numerical comparison in a separate unbounded run at `b89822e`.

- Add Newton iteration for eligible HICUM/L2 NPN models, with junction,
  breakdown and temperature-rise limiting and transient bias prediction.
- Divide the HICUM/L2 substrate resistance `rsu` by the instance multiplier
  `m`, and exclude its dissipation from self-heating. The device temperature
  now approaches its 600 K limit smoothly.
- Align HICUM/L2 base-current crowding at low current and the condition for
  solving the stored hole charge with ngspice 47.
- Add device-local iteration for the Statz MESFET (level 1) and HFET levels 5
  and 6. The Statz MESFET reuses accepted gate charge. HFET1 tracks its
  capacitive contact voltages separately, and HFET2 limits its gate junctions.
- Correct gate-junction `gmin` scaling with instance multiplier `m` for the
  Statz MESFET, JFET level 2 and MESA levels 2 through 4. The conductance is
  applied once per junction per device copy, independent of junction area.

## 0.1.0

First standalone release of the Tokito circuit simulator. Includes in-memory
netlist execution, plot and trace data, progress reporting, cancellation,
caller-supplied model libraries, seeded Monte Carlo runs and selectable limits.
