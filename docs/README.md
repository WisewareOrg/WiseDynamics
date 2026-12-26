# Documentation index

Every tracked Markdown document is claimed by one row below, and wise-ci's `docs_index` check fails on
a document with no row or a row that names none.

The repository keeps no requirements tree, so no document below states a requirement; issue 144, "Repository keeps no
requirements tree", is where one is added.

| Document | Guarantees | Excludes |
|---|---|---|
| [`../README.md`](../README.md) | *Description, procedure:* What WiseDynamics is, the layout of the repository, how a change is checked, and the entry point to every other document | A decision's rejected alternative (an ADR); how one piece of code works (the document beside it) |
| [`decisions/`](decisions/README.md) | *Record:* Each decision with a rejected alternative, as a versioned ADR, with the rules for revising and citing one and the template a new ADR copies | A decision with no real alternative considered (belongs in a commit message) |
| [`TESTING.md`](TESTING.md) | *Description:* What each tier covers in this repository, the `unmeasured` mark and the test plumbing, and when each test runs | How one test works (its own docstring); what a check does (wise-ci's documentation of that check) |
| [`../wise_dynamics/basilisk/README.md`](../wise_dynamics/basilisk/README.md) | *Description:* The vehicles, the scenarios that place them and the flight-software host in `wise_dynamics.basilisk` | Why Basilisk is the simulation host (ADR 0001 rev 1) |
