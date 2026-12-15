# Before a delivery

The list exists because of a real miss: when claim grounding and the simple RAG path were
removed, the sweep covered `src/`, `tests/` and `docs/`, and left `eval/ragas_eval.py`,
`eval/promptfooconfig.yaml` and a stage label in `frontend/components/flow.tsx` pointing at the
deleted endpoint. The parent audit found all three.

1. **Grep the whole tree for the string, not the package you think owns it.**
   `grep -rn "symbol" --include=*.py --include=*.ts --include=*.tsx --include=*.yaml --include=*.md .`
   and read every hit, including `eval/`, `scripts/`, `frontend/`, ADRs and runbooks. Exclude
   `.venv`, `node_modules`, `.next`.
2. Grep for the old *endpoint paths* too, not just identifiers: a URL in a config file breaks
   exactly like an import.
3. Check the label maps and lookup tables: a dead key in a `Record<string, ...>` or a dict is
   invisible to the type checker and to the tests.
4. `python -m compileall -q src scripts tests`, then the test suite, then `npm run build` in
   `frontend/` (the build type-checks; `tsc` alone does not cover the app router).
5. Confirm the API surface from the generated OpenAPI: a removed route should be absent, and a
   removed field should be absent from the schema, not merely unused.
6. Run the thing once for real, on a real document, and read the output. Tests with fakes prove
   wiring, not behaviour.
7. State what was not verified, in the delivery message, in the same paragraph as what was.
