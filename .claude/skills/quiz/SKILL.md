---
name: quiz
description: Quiz the learner on a module's check-yourself questions, one at a time, and decide whether the module can be ticked off.
argument-hint: "[module number 0-11]"
disable-model-invocation: true
---

Quiz the learner on module $ARGUMENTS of the CUDA course.

1. Read the module file in `course/` and find its "Check yourself" questions. If no number was given, use the module the learner is currently on (the first unticked one in `course/README.md`).
2. Ask the questions **one at a time**. Wait for each answer before asking the next.
3. For each answer: say what is right, then probe anything vague or missing with one follow-up question. If they are stuck, point them to the section of the module that covers it rather than giving the answer outright.
4. Where a question involves a number (an index, a bandwidth, an occupancy), ask them to show the arithmetic, using their own GPU's numbers from `NOTES.md` where available.
5. At the end, summarise in two or three lines which ideas are solid and which need another look.
6. If every answer was solid, ask whether to tick the module off in `course/README.md`, and only edit the file if they say yes.
