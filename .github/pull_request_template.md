## Summary

Describe the observable change and why it is useful.

## Validation

- [ ] Run `zig fmt --check build.zig build.zig.zon src test bench examples tools`.
- [ ] Run the numerical tests for the affected profiles and report the target and optimization modes.
- [ ] Check compatibility headers and a relocated consumer when changing an ABI.
- [ ] Run the GPU host checks for GPU changes. List real devices tested separately.
- [ ] Update examples, documentation and the changelog for user-visible changes.
- [ ] Preserve licenses, attribution and the source manifest.

Include commands, results, platform limitations and any checks you skipped.
For performance changes, include numerical tolerances, hardware, the work
inside the timer, sample counts and results for each comparator.

## Compatibility

Describe API, ABI, ownership, workspace and platform impact.
