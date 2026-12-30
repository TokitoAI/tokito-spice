# Circuit reference tests

Run `cargo test -p tokito-spice --test reference`. All inputs and expected
values are local. The test never starts a second solver.

The 31 decks were evaluated independently with ngspice 42 before integrating
the Rust implementation. Reference runs used reltol=1e-9, abstol=1e-15 and
vntol=1e-12, or 1e-6, 1e-14 and 1e-9 for transients. The reference generator
also checked default solver settings against the tolerances. Closed-form checks
in the Rust suite cover KCL, series and parallel reductions, frequency response
and phase without relying on the recorded answers.

Each row in expected.tsv gives the circuit, analysis, vector, inner and outer
coordinates, absolute and relative tolerances, then the expected complex points
as real,imaginary pairs. A dash means no coordinate or an empty set of roots.
Frequencies are in Hz. Pole and zero coordinates are in inverse seconds.
A comparison passes when the magnitude of the difference is at most the larger
of the absolute tolerance and the relative tolerance times the expected
magnitude. Only time-domain samples are interpolated. A nested DC sweep must
match both coordinates. Root order is immaterial, but multiplicity matters.

The integrated noise check uses output noise. On the RC deck the reference
simulator's input-referred integral differs from the analytic value by 12%.
The AC sensitivity references use the AC derivative vectors. The reference
simulator also writes DC vectors with zeros after the first sample.
