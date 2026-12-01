---
name: module
description: Start or resume a course module as a guided, Socratic study session. Use when the learner runs /module with a module number.
argument-hint: "[module number 0-11, or 'part2']"
disable-model-invocation: true
---

Start or resume module $ARGUMENTS of the CUDA course.

1. Find the module file in `course/` (`m00-setup.md` … `m11-capstone.md`; `part2` means `part2-beyond-the-course.md`). If no number was given, read `course/README.md` and pick the first unticked module.
2. Read the module file, the worked code it lists, and `NOTES.md` to see what the learner has already measured or predicted for this module.
3. Give a short orientation, no more than five lines: what the module is for, how long it takes, and which code files it uses. If `NOTES.md` shows earlier progress, say where they left off.
4. Teach the mental model section by section. Stop at every **Predict** prompt and ask the learner for their prediction before going on. Don't reveal the answer until they have committed to one.
5. Before they run any program, ask what output and roughly what speed they expect. If this machine has no NVIDIA GPU (`nvidia-smi` fails), remind them to run it on Colab or Kaggle and paste the output back.
6. When they reach the exercises, let them choose which to do. Help with hints only (see the `hint` skill) unless they explicitly ask for a solution.
7. Offer `/quiz` when they think they're done with the module.
