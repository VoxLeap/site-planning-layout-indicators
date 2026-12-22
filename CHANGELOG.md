# Release notes

## 1.1.0

- Exclude missing ratings from each paired comparison and require two
  observed labels for consensus. Explicit unclear ratings remain valid.
- Reject invalid mass counts and exclude cases with fewer than two visible
  masses from agreement analyses.
- Add a training-only majority baseline alongside the archived graph
  comparison. The original output columns remain available.
- Report when axis precedence overrides the highest eligible score without
  changing the layout rules.
- Add regression tests, Windows and Linux test automation, and instructions
  for checking the synthetic example.

## 1.0.0

Initial research code and synthetic figure–ground example.
