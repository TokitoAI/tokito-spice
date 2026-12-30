# Model and reference credits

Tokito SPICE uses the SPICE netlist conventions. Device equations and parameter
names follow the model families identified in the source, including UC Berkeley
SPICE3, BSIM and CIDER. See the module comments for the implemented generations
and approximations.

The test suite includes numerical reference results generated with ngspice.
The [reference notes](tests/reference/README.md) describe test settings and
the [benchmark record](benchmarks/README.md) identifies the executable used
for performance measurements. The library does not link ngspice. Upstream
source trees and model libraries used with the development tools remain
under their respective licenses.
