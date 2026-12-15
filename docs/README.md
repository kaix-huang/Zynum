# Zynum documentation

Choose the guide for the full development component or stage the independent
source package for downstream use.

| Task | Guide |
| --- | --- |
| Bring Zynum into a Zig, C, C++ or Fortran project | [User guide](users/README.md) · [Source staging](standalone.md) |
| Build and validate the full checkout | [Development setup](development_and_usage.md) · [Contributor checks](contributors/README.md) |
| Work on the C resource/provider ABI or generated interfaces | [Heteris provider](native_runtime_provider.md) · [Interop](interop/README.md) |
| Review numerical coverage and evidence | [Capability map](scientific.md) · [Scientific validation](scientific_validation.md) |
| Change a numerical domain or execution route | [Architecture](architecture.md) · [Internal guides](internals/README.md) |
| Compare kernels or inspect historical data | [Performance](performance/README.md) |
| Prepare a standalone release | [Release checklist](open_source_release_checklist.md) |
| Understand current priorities | [Roadmap](roadmap.md) |

Keep general application recipes in the standalone guides. Keep full-checkout
test and migration directions here. Record implementation details with their
owning algorithm or interface. The checked-in benchmark artifacts are curated
evidence of measured revisions. Keep host-local notes, temporary binaries,
raw benchmark runs and profiler captures out of the published tree.
