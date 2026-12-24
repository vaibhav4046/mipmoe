---
name: new-feature-with-tests
description: Add a feature to a code base, with tests written first.
---

## When to use
The person asks for new behaviour in existing code.

## Ask the person
- What must be true when it works? Get one or two examples with input and result.
- What is out of scope?
Ask only what the folder and the request do not answer.

## Steps
1. Read the code around the feature and one existing test. Copy their style.
2. Search for a function that already does part of the work. Use it.
3. Write a short plan: files to change and the test cases, with the failure cases.
4. Write one test. Run it. It must fail.
5. Write the least code that passes it. Repeat for the next case.
6. Check input from users or files where it enters.

## Before you say done
- All tests pass. Paste the output.
- Each example of the person has a test.
- The diff holds only this feature.
