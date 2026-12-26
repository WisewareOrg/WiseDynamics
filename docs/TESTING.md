# Testing

What each tier covers in WiseDynamics, and when each of its tests runs. How one test works is in its own
docstring; what each check does is in wise-ci's documentation of that check.

## Tiers

Every test is in `tests/`, in a file named `*_test.py`. The tree does not separate the tiers: a test belongs to the
tier of what it runs (TST-3), so a module whose tests run different amounts of the product holds tests of more than
one tier, such as a case with the tool it calls mocked beside cases that run the tool. The repository has no
requirements tree, so every test is verified against the design or an interface.

| Tier | What it covers here |
|---|---|
| unit | One part on its own, against its design: the thread-state hold, with the interpreter's calls mocked; the vehicle and scenario registries' rule for what a module registers; the run-file writer, read back with h5py |
| integration | The package's own parts working together: `Scenario.run` with a vehicle, `FswHost`, grounds, recorders, the compiled integrator and the thread-state hold; a case's allocations layer by layer; the pytest plugin with the scenarios, vehicles, sessions and run files, through real pytest sessions in subprocesses; the `%%monte_carlo` magic and `load_runs` with the plugin and the sessions, in an IPython shell, in a real Jupyter kernel, and as a real campaign read back from a second kernel |
| contract | The package against Basilisk, its simulation host: the compiled integrator bit for bit against Basilisk's own and refusing a library Basilisk cannot run; `FswHost` as a Basilisk module, ticked by Basilisk's scheduler and reading and writing its messages; each vehicle's and scenario's keywords and placement reaching the Basilisk objects, its readers and writers on Basilisk's messages, and Basilisk's noise and wheel models; each fidelity's truth within its budget of `hi` |
| system | None. Every test runs the source checkout or the package installed from the commit, not the product as built for release, and there are no requirements to verify a system test against. `wise-ci.toml` states `[tests] system = []` |

Three kinds of test run inside those tiers:

- **Allocation tests** count, with memray, the native allocations a code path makes per tick: none per step of the
  compiled integrator, none per tick of `FswHost`'s call into a build, and each layer's exact budget by function.
- **Parity tests** compare a run bit for bit with the same run on Basilisk's own integrator.
- **Statistical tests** judge a spread or an agreement over many samples or draws, from fixed seeds.

## The `unmeasured` mark

A test marked `unmeasured` is left out of the C and C++ measured run, which builds the integrator with the sanitizers
and with coverage counters. The mark's registration in `pyproject.toml` states which runs it is for, and each mark
gives its own reason. A marked test still runs in the Python check and in the `checks.yml` `pytest` job, and a line or
branch of the integrator that only a marked test reaches fails the coverage read of the measured run.

The allocation tests are not marked. In the measured run's sanitized build they fly their paths and judge that each
path ran, then skip with what memray measured, since under AddressSanitizer `operator new` goes to the sanitizer's
allocator, which memray does not count (`skip_if_address_sanitized` in `tests/allocations.py`); the coverage build and
every other run judge them.

## Test plumbing

`tests/conftest.py` (the shared fixtures), `tests/mocks.py` (the mocks several modules use) and `tests/allocations.py`
(the memray helpers the allocation tests use) only serve the tests. Their paths name them test code, so no coverage
report counts them. They have no tests of their own: each is shown to work once, on the pull request that adds or
changes it, by a run against a seeded defect it must expose and a valid variant it must pass, recorded in the pull
request's description with the seed, the command and the result. A mock that one module needs lives in that module.

## When the tests run

When each run happens is its workflow's triggers: `.github/workflows/wise-ci.yml`, copied from wise-ci, for the
`wise-ci` and `codeql` jobs, and `.github/workflows/checks.yml` for the `pytest` job. No test runs only before a
release: a release is cut from a revision on which all of them have passed (TST-7).

| Run | Tests | Built as |
|---|---|---|
| `wise-ci` job, Python check | Every test | The editable checkout, under coverage |
| `wise-ci` job, C and C++ check, the `[cpp] test` command | Every test not marked `unmeasured`; the allocation tests skip in the sanitized build | The integrator built twice, with the sanitizers and with coverage counters |
| `codeql (c-cpp, manual)` job | Every test not marked `unmeasured` | The `[cpp] test` command's build, under CodeQL's tracer |
| `checks.yml` `pytest` job | Every test | The package installed from the commit as a git pin, as a consumer installs it |

How each check works is in wise-ci's documentation of it (`wise_ci/python/README.md`, `wise_ci/cpp/README.md`);
how to run the checks, here and locally, is in the README's "Recipes and CI".
