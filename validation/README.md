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

### Digital event listings

For reviewed XSPICE stimulus, RAM and state-machine programs, the harness checks
the upstream program digest and the inventory hashes of its sibling tables.
Both engines receive those tables in a temporary directory. Each event must
match in sequence, state, strength and time (within 1e-17 s or 1e-9 relative).
The state-machine program also redirects VCD output. This command is excluded
from both runs and recorded in the result, so matching events there count as
`PASS_PARTIAL`. No expected event data is embedded in the probe.
