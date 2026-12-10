# Lessons

Patterns captured from user corrections, so the same mistake is not repeated.
Reviewed at the start of each session.

## Review scope

- When asked for a deep project review, cover the whole codebase and its operating
  assumptions. Do not narrow the review to recent changes unless explicitly asked.

## Community introductions

- A first community post must introduce the project, the problem it addresses
  and the people it serves before presenting a demo. Do not assume readers know
  the development history or why a particular result matters. Use the walkthrough
  as supporting evidence, with detailed setup secondary to the introduction.

## Preserve encapsulation during remediation

- Unsupported methods on concrete providers are a valid shared-interface pattern.
  Do not treat their presence as an OOP defect or split interfaces by default.
  Declare capabilities explicitly, reject unsupported requests before expensive
  work, and use the same domain-error contract for direct and public calls.
- Treat AGENTS.md's object-orientation requirement as an implementation
  constraint, including when changing existing call sites. Replacing a class's
  validation entry point with a standalone orchestration function shifts
  responsibility even if that function eventually constructs the same class.
  Extend the owning class or introduce a cohesive validator object instead.
- Security and correctness fixes must preserve the project's object-oriented
  design. Give stateful responsibilities (cache transactions, resource lifetimes,
  inference concurrency) explicit owners instead of adding module globals,
  signature-inspecting decorators, or mutation of another object's private state.
  Keep pure transformations as functions where appropriate; review ownership and
  dependency boundaries alongside regression tests before declaring work complete.

## Conformance before PR readiness

- Passing functional tests is not sufficient to claim AGENTS.md compliance. Check
  new layer boundaries for typed schemas, docstrings for argument/result/error
  detail, test paths against source layout, and the required documentation layout.
- Distinguish inherited conventions from requirements: new code should follow the
  requirement even when older code does not. Report any remaining exceptions
  explicitly before saying a change is ready for review.
- Assign a dedicated compliance subagent at the start of nontrivial work, as
  required by AGENTS.md, and keep it involved as implementation and scope evolve.

## Runnable examples

- Derive example arguments from the complete public API validation path, not
  permissive branches in internal helpers. For example, the public classification
  API requires positive `top_k` even if a lower-level helper accepts zero.
- Execute every advertised workflow with real inputs and weights before claiming
  it works; helper unit tests alone cannot establish entry-point compatibility.

## TODO presentation

- Keep completed tasks checked and strike through their full descriptions in
  `tasks/todo.md`. Also strike through historical deferred items when later passes
  complete them; leave unfinished portions unstruck.

## Environment

- When CI pins an exact Python patch release, verify the setup-python manifest
  supports the selected OS and architecture and pin the runner accordingly.
  A moving `ubuntu-latest` can select an OS newer than that Python build supports;
  local validation does not establish hosted-runner compatibility.

- **Use Python 3.13 even if the default `python3` is older.** This machine's default
  `python3` is 3.9.6; the project standard (CLAUDE.md) is 3.13. The 3.13 interpreter
  lives at `/opt/homebrew/bin/python3.13`. Always build `.venv` from it.

## Don't assert environment constraints without verifying — probe first

I claimed real Clay weights "can't be downloaded — no network" and leaned on it to
justify the offline reference backend. The user corrected it: the machine is
networked (we were chatting over it). A 30-second probe (`curl huggingface.co`,
check disk, `pip index versions torch`) would have shown it was reachable.

**Why it matters:** stating a false blocker steers the whole plan (and can quietly
lower the bar on what we deliver). The real blockers were different and more
interesting (the PRD's HF repo is fictional; Clay needs a non-trivial input
contract; `claymodel` won't install on 3.13).

**How to apply:** before citing a constraint (no network, no GPU, too big, won't
install), run a cheap read-only probe and state findings as evidence. If I can't
verify, say "let me check" — don't assert.


## Branch before implementation

- Create and verify the feature branch before starting implementation work or
  delegating file edits. Initial read-only inspection may happen on main, but
  report the verified branch explicitly so the working context is clear.

## Manual PR merges and release approval

- The user merges PRs manually. Stop after preparing the reviewable PR; never
  merge it automatically, including during release preparation.
- Pause before creating/pushing release tags or publishing a release. Wait for
  explicit user approval after the changes are reviewed and manually merged.
  Discussing a version milestone or asking to implement it does not authorize
  automatically merging its PR or publishing its release.

## Imagery discovery scope

- Keep catalog discovery and scene selection with the caller. Whirld accepts
  selected STAC items or raster inputs and prepares them for inference. A question
  about bounding-box reads is not a reason to expand into discovery, cloud-cover
  ranking or mosaicking; do not propose that expansion without an explicit need.
