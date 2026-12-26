# Testing

What each tier covers in WiseDynamics, and when each of its tests runs. How one test works is in its own
docstring; what each check does is in wise-ci's documentation of that check.

## Tiers

Every test is in `tests/`, in a file named `*_test.py`. The tree does not separate the tiers: a test belongs to the
tier of what it runs (TST-3). Each module is listed at the highest tier its tests run; a test of it that runs less,
such as one part with the tool it calls mocked, belongs to the tier below. The repository has no requirements tree, so
every test is verified against the design or an interface.

| Tier | What it covers here | Modules |
|---|---|---|
| unit | One part on its own, against its design: the thread-state hold, with the interpreter's calls mocked; the vehicle and scenario registries' rule for what a module registers; the run-file writer, read back with h5py | `thread_state_test.py`, `vehicles_test.py`, `scenarios_test.py`, `vehicle_test.py` |
| integration | The package's own parts working together: `Scenario.run` with a vehicle, `FswHost`, grounds, recorders, the compiled integrator and the thread-state hold; a case's allocations layer by layer; the pytest plugin with the scenarios, vehicles, sessions and run files, through real pytest sessions in subprocesses; the `%%monte_carlo` magic and `load_runs` with the plugin and the sessions, in an IPython shell, in a real Jupyter kernel, and as a real campaign read back from a second kernel | `scenario_test.py`, `case_budget_test.py`, `pytest_plugin_test.py`, `sessions_test.py`, `notebook_test.py` |
| contract | The package against Basilisk, its simulation host: the compiled integrator bit for bit against Basilisk's own and refusing a library Basilisk cannot run; `FswHost` as a Basilisk module, ticked by Basilisk's scheduler and reading and writing its messages; each vehicle's and scenario's keywords and placement reaching the Basilisk objects, its readers and writers on Basilisk's messages, and Basilisk's noise and wheel models; each fidelity's truth within its budget of `hi` | `runge_kutta_test.py`, `fsw_host_test.py`, `imu_spacecraft_test.py`, `imu_wheel_spacecraft_test.py`, `leo500_test.py`, `leo400_test.py`, `fidelity_test.py` |
| system | None. Every test runs the source checkout or the package installed from the commit, not the product as built for release, and there are no requirements to verify a system test against. `wise-ci.toml` states `[tests] system = []` | none |

Three kinds of test run inside those tiers:

- **Allocation tests** count, with memray, the native allocations a code path makes per tick: none per step of the
  compiled integrator, none per tick of `FswHost`'s call into a build, and each layer's exact budget by function.
- **Parity tests** compare a run bit for bit with the same run on Basilisk's own integrator.
- **Statistical tests** judge a spread or an agreement over many samples or draws, from fixed seeds.

## The `unmeasured` mark

A test marked `unmeasured` is left out of the C and C++ measured run, which builds the integrator with the sanitizers
and with coverage counters. Its verdict is about the shipped build's arithmetic or allocations, which the instrumented
build does not share: the parity tests, and the allocation tests, since memray counts `malloc` and under
AddressSanitizer `operator new` goes to the sanitizer's allocator. Each mark gives its own reason. A marked test still
runs in every other run below, and a line or branch of the integrator that only a marked test reaches fails the
coverage read of the measured run.

## Test plumbing

`tests/conftest.py` (the shared fixtures), `tests/mocks.py` (the mocks several modules use) and `tests/allocations.py`
(the memray helpers the allocation tests use) only serve the tests. Their paths name them test code, so no coverage
report counts them. They have no tests of their own: each is shown to work once, on the pull request that adds or
changes it, by a run against a seeded defect it must expose and a valid variant it must pass, recorded in the pull
request's description with the seed, the command and the result. A mock that one module needs lives in that module.

## When the tests run

Every test runs on every change, again when it is merged, and on `main` every week. No test runs only before a
release: a release is cut from a revision on which all of them have passed (TST-7).

| Run | When | Tests | Configuration |
|---|---|---|---|
| `wise-ci` job, Python check | Every pull request and merge-queue entry, every push to `main`, and weekly | Every test | The editable checkout, under coverage.py with branch coverage, which fails under 100 % of the product code |
| `wise-ci` job, C and C++ check, the `[cpp] test` command | As above | Every test not marked `unmeasured` | Twice: with AddressSanitizer and UndefinedBehaviorSanitizer in a fresh worktree of the tracked files, then with coverage counters in the tree, which gcovr fails under 100 % of the integrator's lines and branches |
| `codeql (c-cpp, manual)` job | As above | Every test not marked `unmeasured` | The `[cpp] test` command, plain, under CodeQL's tracer; a failing test fails the job |
| `checks.yml` `pytest` job | Every pull request and merge-queue entry, and every push to `main` | Every test | The package installed from the commit as a git pin, as a consumer installs it, with no coverage tracing; `WISE_DYNAMICS_EXPECT_INSTALL=pinned` makes the suite fail if the editable checkout is what it runs |

Locally, `uv run pytest` runs every test against the editable checkout, and `uv run --locked wise-ci` runs every
check, the two runs of the `wise-ci` job included.
