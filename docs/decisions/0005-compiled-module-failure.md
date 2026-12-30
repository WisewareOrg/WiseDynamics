# 0005 — Fail a compiled module's call back to its Python caller, never by ending the interpreter

**Status:** accepted
**Decided:** 2026-12-26 (pull request 139, wise-ci language checks)
**Rev:** 1

## Revisions

- **rev 1** — 2026-12-26 — first written (issue 138, wise-ci language checks).

## Question

A compiled module ([ADR 0004 rev 1](0004-compiled-basilisk-modules.md)) runs inside the Python
interpreter that loaded it: a scenario's process, a Monte Carlo worker, a notebook kernel. When a
call cannot be carried out (a bad argument, a tableau that cannot be built, a state the module
assumes that does not hold), the module either hands the failure back to its caller or ends the
process. The organization's C and C++ standard adopts, at order 2, JPL D-60411 and *The Power of
Ten*, whose assertion rules ask for assertions and for a recovery action when one fails. The choice
is what a module does on a failure, and so whether assertions are compiled into the shipped module.

Criteria, fixed before the options were weighed:

1. **The order-2 text.** *The Power of Ten* Rule 5: "When an assertion fails, an explicit recovery
   action must be taken, e.g., by returning an error condition to the caller of the function that
   executes the failing assertion. Any assertion for which a static checking tool can prove that it
   can never fail or never hold violates this rule." JPL D-60411 Rule 16 says the same with
   "should", and Rule 15: "The validity of function parameters shall be checked at the start of
   each public function."
2. **What the host keeps.** The process, the other Monte Carlo cases, and a message the caller can
   read and record.
3. **Reachable.** Every failure branch is reached by a test, through the module's C entry or the
   Python API, with no branch exempted from the measure but the standard's own.
4. **Build facts.** The module's recorded build facts agree with Basilisk's, as ADR 0004 rev 1's
   refusal on a mismatch relies on.
5. **The step.** Nothing changes the arithmetic or adds work to a step.

## Options

- **A. Assertions live in the shipped module; a violated one aborts.**
- **B. Assertions live only in the measured test build, disabled in the shipped module**, as *The
  Power of Ten*'s rationale allows: "they can be selectively disabled after testing in
  performance-critical code".
- **C. No aborting assertion.** Each entry checks what can fail as a Boolean test whose failure
  returns the entry's failure value (null, false), which the Python wrapper raises on, the form
  both rules give (`if (!c_assert(e)) return ERROR;`). Code the host calls with no channel back to
  its caller is given preconditions that hold by construction, fixed where the object is built and
  refused there.
- **D. Throw a C++ exception that Basilisk's binding turns into a Python one.**

## Method

Engineering judgement against the criteria, scaled to the decision: the rule texts read from the
published documents, the module and its hosts read at the commits below, and probes in the
repository's environment on 2026-12-26 (Basilisk 2.12.2, bsk-sdk 2.12.2).

## Evidence

As found on 2026-12-26.

- **A**, as built at
  [5cd2003](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/CMakeLists.txt#L45-L47),
  which stopped defining `NDEBUG`. Criterion 1: an abort is not a return to the caller. Criterion
  2: a Monte Carlo case that raises leaves a crash record holding its exception
  ([pytest_plugin.py#L295](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/wise_dynamics/pytest_plugin.py#L295));
  a worker that dies leaves only pytest-xdist's report of the crash
  ([#L323](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/wise_dynamics/pytest_plugin.py#L323)),
  the assertion's text going to the worker's stderr; a process with no xdist controller (a script,
  a kernel calling a scenario) ends with every case after it. Criterion 3: of the four assertions
  added, one ([#L174](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/native/runge_kutta.cpp#L174))
  follows a loop that makes it true, and two
  ([#L55](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/native/runge_kutta.cpp#L55),
  [#L92](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/native/runge_kutta.cpp#L92))
  restate sizes the one construction site fixes; no test reaches a failing one, and the measure
  leaves their branches out. Criterion 4: Basilisk records `build.assertionsDisabled: true`, set
  from `NDEBUG` (bsk-sdk `bskAbiDescriptor.h` lines 392-393); the module built this way differs,
  and the fact was not compared.
- **B.** Criterion 1 is met for the shipped module only by the rationale's allowance; a violation
  in the product goes on unchecked, which is no recovery. Criterion 3 fails as for A: the branches
  are exempted and no test reaches them. Criterion 4: the measured build differs from Basilisk's
  record, so the fact cannot be compared without refusing the measured build.
- **C.** Criterion 1: the rules' own form. Criterion 2: the process lives; the wrapper raises, and
  a Monte Carlo case records the exception. Criterion 3: each check is a measured branch, reached by
  a test passing the bad input: a null argument or no stage
  (present at [5cd2003](https://github.com/WisewareOrg/WiseDynamics/blob/5cd20039e5329bf78e4870e9d80dedadd266144a/native/runge_kutta.cpp#L161));
  a stage count past what a vector can hold, for which `reserve` throws `std::length_error`
  ([vector.capacity]) before any array is read; a spacecraft synced to another's integration, which
  refuses the integrator; a Spacecraft whose integrator is null, which Basilisk's binding allows by
  setting the member (probed). The stepping, which Basilisk calls with no return channel, needs no
  check once each array's length is fixed from one stage count where the integrator is built.
  Criterion 4: `NDEBUG` defined as Basilisk's own build defines it, so the fact agrees and can be
  compared. Criterion 5: no check runs in a step. Cost: the code carries fewer assertions than *The
  Power of Ten*'s average of two per function, since the rule itself forbids the provable ones and
  the stepping has no caller to return to.
- **D.** Every entry is `noexcept` and Basilisk's stepping code is not written to be unwound
  through; an exception escaping the step ends the process as A does. Criterion 2 fails.

## Decision

**C.** A compiled module hands every failure it can detect back to its caller through the C
interface's failure value, and the Python wrapper raises; it never ends the interpreter. Assertions
that abort are not compiled into it, so its build records assertions disabled, as Basilisk's does.
What a module's stepping assumes is made true where the module's object is built, and refused there
when it cannot be. It is chosen over A and D because the host keeps its process and the caller its
message, and over B because each failure branch is then one a test reaches.

Costs accepted: a defect that would break an invariant inside a step is caught by the parity and
allocation tests, not by a check in the step; and the assertion density falls short of *The Power
of Ten*'s average, stated in the standard's terms rather than met by assertions the rule forbids.

The behaviour this design gives the product, that a call it cannot carry out comes back to its
caller and never ends the interpreter, is a requirement's to state, not this record's: issue 144,
"Repository keeps no requirements tree", holds it.

## Reopen if

- A module needs a precondition in code with no channel back that cannot be made true where the
  object is built, which is B's case, with a test route for its failure.
- Basilisk's binding carries C++ exceptions into Python, which reopens D.
- The organization's C and C++ standard states that an aborting assertion satisfies the order-2
  recovery clause, which reopens A.
