## Task Overview

A small medical clinic keeps its internal rules in a staff handbook, and a new edition is published whenever a policy is added, changed, replaced or withdrawn; the two most recent editions ship with the helper. A helper program breaks the handbook into shorter passages, turns each passage into a list of numbers that captures its wording (an embedding), and keeps them in a Qdrant vector collection that runs locally inside the helper, with no server to start. When a staff member asks a question, the helper finds the closest passages and assembles a short answer with a source label on every passage, so staff can check which policy each part came from. Since the latest edition was indexed, staff have reported answers they cannot rely on; their reports are listed under Objectives. Keep the helper's existing interface and answer format, because other clinic tools call it, and keep it fully local: do not add any language model, model API or network call.

## Objectives

- The practice manager found answers that still quote policies the latest handbook has changed or withdrawn, and some answers that list the same passage more than once.
- The records team says questions limited to their own department come back with fewer passages than they asked for, and sometimes without policies they know are in the handbook.
- Staff asking about things the handbook does not cover still get an answer, built from whatever passages happen to be closest.

## Helpful Tips

- Use the helper the way the clinic does, one handbook edition after another, and ask a few questions before you change anything.
- Reproduce what each team saw before deciding what to change, and check whether your first fix really makes it go away.
- Think about what a staff member needs to trust an answer, not just whether the code runs without errors.
- Whatever you change should still be checkable by hand afterwards.

## How to Verify

- Answers should only draw on policies in the latest edition, however many times and in whatever order editions have been indexed.
- A question limited to one department should return as many passages as were asked for, all from that department, when the handbook has enough of them.
- A question the handbook does not cover should get a clear no-relevant-policy result, while answerable questions, short or long, keep finding their policy.
- The shipped tests and the team's question set can be run at any time; they cover the basics, not everything above.
