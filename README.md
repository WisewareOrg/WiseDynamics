# WiseDynamics

WiseDynamics is a thin wrapper over Basilisk
([ADR 0001 rev 1](docs/decisions/0001-basilisk-simulation-host.md)). It provides reusable
vehicles and prebuilt scenarios, each scenario an operating environment that builds and places
its vehicle. A pytest plugin exposes them to a consumer's tests: for each case it builds a
scenario, with its vehicle, from the case's own random streams, and the case writes one HDF5
run file. WiseDynamics holds no flight software and does no analysis of the run files.

Vehicles live in `wise_dynamics/basilisk/vehicles/` and scenarios in
`wise_dynamics/basilisk/scenarios/`, one module each, registered by name in `SCENARIOS`. A scenario
flies the vehicle it is given, which the `sim_vehicle` mark names. A consumer picks a scenario with the
`sim_scenario` mark, reaches its vehicle as `scenario.vehicle`, and reads the parameters of either
from its class attributes and class docstring.

## Using it

A consumer depends on a tag:

```toml
[project.optional-dependencies]
sim = ["wise-dynamics"]

[tool.uv.sources]
wise-dynamics = { git = "https://github.com/WisewareOrg/WiseDynamics", tag = "v0.1.0" }
```

Installing it compiles its integrator, so the machine installing it needs a C++17 compiler on its
`PATH`. It installs on Linux x86_64 only.

Installing it registers the pytest plugin. Each consumer test that uses a `sim_` fixture is one
Monte Carlo campaign, configured by marks (see the basilisk README); `-n` runs workers in parallel
and needs `pytest-xdist`, which the consumer adds itself:

```sh
pytest --sim-session first
pytest tests/sim -n 8 --full-monte-carlo
```

Without `--full-monte-carlo` each test flies at most two cases, into the `scratch` session.

Run files are kept in named sessions, which the basilisk README documents; a consumer adds the
one-line `just session [name]` recipe that this repository's `justfile` has.

The `notebook` extra adds a `%%monte_carlo` magic and `load_runs`; see the basilisk README.

[`wise_dynamics/basilisk/README.md`](wise_dynamics/basilisk/README.md) is the reference: the
modules, what a vehicle and a scenario are, the plugin's marks, fixtures and case seeding, and a
worked example.

WiseDynamics depends on no flight software; flight software depends on WiseDynamics.

## Layout

- `wise_dynamics/` — the installed package: the pytest plugin and its sessions, and the `basilisk` subpackage below.
- `wise_dynamics/basilisk/` — the vehicle and scenario interfaces, the vehicles, the scenarios and the flight-software host.
- `native/` — the compiled Runge-Kutta integrator ([ADR 0004](docs/decisions/0004-compiled-basilisk-modules.md)).
- `tests/` — the test suite.
- `wise-ci.toml` — what the shared checks read about this repository.
- `.python-version`, `mise.toml`, `mise.lock` — the interpreter, and the tools and compiler, every run uses.
- `justfile` — the `session` recipe.
- `docs/` — the [documentation index](docs/README.md) and this repository's ADRs in `docs/decisions/`.

## Recipes and CI

How to take part is the [organization contributing guide](https://github.com/WisewareOrg/.github/blob/main/CONTRIBUTING.md).

`wise-ci.yml` runs on every pull request, on `main` and weekly. Its `wise-ci` job
runs `uv run --locked wise-ci`: every check wise-ci holds, one verdict each, the same command and the same
closure as a local run. `wise-ci` is the dev dependency in `pyproject.toml`, whose `rev` Renovate moves; `mise.toml`
pins `uv` and the C and C++ compiler, and `mise.lock` locks their downloads. The `codeql-analysis` job analyzes each
language the `codeql-matrix` job names, and the `codeql` job uploads each analysis.
The branch name, pull request title and repository floor are `wise-ci` checks too.

`checks.yml` runs the `pytest` job: `uv run pytest`, the full suite, against the project installed from the
commit, as a git pin, which is how a consumer installs it. The suite also runs under coverage in the `wise-ci`
entry, against the editable checkout; the `pytest` job is the only run that holds the installed package and its
recorded commit (`WISE_DYNAMICS_EXPECT_INSTALL=pinned`), and it is the one without coverage's tracing.

Locally, run `uv run --locked wise-ci` and `uv run pytest`. The type check resolves the `notebook` extra
through the `dev` group, so no extra flag is needed.
`uv sync` compiles the integrator in `native/` with the first `c++` on `PATH`, which is the pinned compiler once
`mise install` has run and mise is active in the shell.

`.python-version` states the one interpreter every run uses: the newest CPython release Basilisk admits. That
departs from LANG-12, which asks for the latest stable release: the latest is a 3.15 release, and `bsk` 2.12.2 states
`requires-python <3.15`. A `bsk` pin that admits 3.15, as 2.13.0 does, lifts the departure. `wise-ci.toml`
holds what the checks read: the `[cpp]` keys. `test` is the measured run of the C++ check: it builds the
integrator with the sanitizers and coverage counters (`-C cmake.define.WD_MEASURED=ON` lets the build keep the
environment's flags, which a normal build never does) in a throwaway environment, and runs the unit, integration and
contract tests that load it. The tests marked `unmeasured` (the bit-identical runs against Basilisk's integrator and
the native-allocation tests), the fidelity budget and the memory-profiling tests are left out of it: the first two
are parity runs and the memory profiler cannot count allocations under the sanitizers. `compile-commands` is the
database that build leaves in `build/`. No `flight` key is stated, since the integrator is not flight code built on F
Prime. The `[[advisory]]` table records the Pillow advisory the dependency audit reports, with its reason.
