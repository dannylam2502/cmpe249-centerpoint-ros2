# logging_schema templates

v1, agreed with Horse (pending freeze). These files are schema-shaped stubs. No measured values.

- `profiler_run.schema.json` — JSON Schema for the bundled run document (`schema_version: "1.0"`).
- `token_map.schema.json` — JSON Schema for one `<run_id>_tokens.jsonl` line.
- `example_run.json` — one run object with `frames: []`, `resource_samples: []`, and measurable fields set to `null`.
- `example_run.jsonl` — a single `record_type: "run"` line; no frame or resource lines.
- `example_frames.jsonl` / `example_resources.jsonl` / `example_tokens.jsonl` — empty (zero records).
- `frame_record.template.json` / `resource_record.template.json` / `token_map.template.json` — field shapes with all timings/resources/`sample_token` `null`, flagged `_template` and `_label: "PLACEHOLDER: no real data"`.
- CSV files — **header row only**, no data rows.

Memory fields use the `_mib` suffix only. Do not add invented timings or utilizations to these templates.
