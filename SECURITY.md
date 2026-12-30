# Reporting a security issue

Use [GitHub private reporting](https://github.com/TokitoAI/tokito-spice/security/advisories/new)
to share a minimized input, version, platform and expected behavior. Remove
customer models and other confidential data. Please keep reproductions out of
public issues until a fix is available.

## Running untrusted input

Use the default bounded entry points. For an application accepting uploads,
run the solver in an isolated process with OS memory and time limits. A
cancellation request takes effect at the next solver checkpoint. The caller
controls file selection and must authorize any library content it supplies.

The programs under `validation/` execute external development tools. Use them
only with trusted checkouts. They are outside the library and its input policy.
