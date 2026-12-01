---
name: hint
description: Give the smallest hint that unblocks the learner on a course exercise or a bug in their kernel, without giving away the solution. Use when the learner is stuck on an exercise or asks for a hint.
argument-hint: "[exercise, file or error message]"
---

The learner is stuck on: $ARGUMENTS

1. Find the exercise in `course/` or read the file or error they mention. If it's unclear what they're stuck on, ask one short question first.
2. Work out the answer yourself, privately, so your hints point the right way.
3. Give **one** hint at the lowest level that might unblock them:
   - Level 1: a question that points at the key idea ("what happens to the last block when n isn't a multiple of 256?").
   - Level 2: name the concept or the line to look at, and the module section that explains it.
   - Level 3: a short sketch or pseudo-code of the approach, still not the finished code.
4. Stop and let them try. Go up one level only if they ask for more or come back still stuck.
5. Write the full solution only if they explicitly ask for it. If they do, explain each part and connect it back to the module's mental model.
