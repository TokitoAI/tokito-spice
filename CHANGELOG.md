# Changelog

## Unreleased

- Solve eligible grounded resistive operating points directly and reuse
  factors across eligible linear transient steps. Both paths support bounded
  and unbounded runs and fall back to the general solver when their checks fail.
- Reuse topology, precomputed linear Jacobian entries and band workspace for
  eligible unbounded DC source sweeps. Rebuild and refactor the numerical
  Jacobian for each Newton correction.
  Reuse the sparse matrix layout for eligible unbounded AC sweeps and verify
  each frequency solution against the original equations.
- Preserve the DC bias when `.disto` uses a resistor's `ac=` value. Improve
  the extraction of small harmonics and intermodulation products.
- Check BJT startup convergence per transistor copy and exclude substrate
  current from the collector or base convergence test it enters.
- Evaluate derivatives only for the active pins of eligible unheated,
  fully depleted BSIM3 SOI devices.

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
