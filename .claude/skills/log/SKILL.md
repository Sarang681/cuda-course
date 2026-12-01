---
name: log
description: Add a prediction-versus-result entry, or a GPU number, to the learner's NOTES.md lab notebook.
argument-hint: "[what to log, e.g. 'tiled sgemm 1024: predicted 900 GFLOP/s, got 640']"
disable-model-invocation: true
---

Add this to `NOTES.md`: $ARGUMENTS

1. Read `NOTES.md` first. Never delete or rewrite existing entries.
2. For a GPU number (from the device query or a measured copy bandwidth), fill in the matching row of the "My GPU" table.
3. For an experiment, append one row to the "Predictions and results" table: today's date, module, experiment, prediction, result, and "why the gap". If any of those is missing from what the learner told you, ask for it, and if they haven't explained the gap yet, ask them what they think caused it before writing anything in that column.
4. Show the row you added.
