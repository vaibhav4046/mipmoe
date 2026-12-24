---
name: fix-a-bug
description: Find the cause of a bug, show it with a test, then fix it.
---

## When to use
Something fails, crashes or gives a wrong result.

## Ask the person
- What did you do, what did you expect, and what happened? Ask for the exact error text.
- Did it work before? What changed?
Ask only what the folder and the request do not answer.

## Steps
1. Reproduce the bug with a command. If you cannot, say so and ask for more.
2. Read the whole error. Open the file and line that it names.
3. Search for every caller of the function that you suspect.
4. State one cause and the evidence. Test it with a print or a small run.
5. Write a test that fails for this cause.
6. Change the least code that fixes the cause, in the place that all callers use.

## Before you say done
- The new test failed before the change and passes now.
- The other tests pass. Paste the real output.
- No debug print is left.
