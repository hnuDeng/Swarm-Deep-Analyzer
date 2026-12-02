# Resumable document workflows

Run an offline analysis of the bundled synthetic library notice. Open the generated `report.html` in a local browser. The report links to the same run's `report.json`.

```sh
python -m swarm.workflow run --db .swarm-workflows/library.sqlite3 --output .swarm-workflows/reports
python -m swarm.workflow demo --output .swarm-workflows
```

The installed console command is `swarm-workflow`. Existing usage through `main.py`, `swarm-deep-analyzer`, and `python -m offline_comparison` remains available. The legacy CLI's response cache now writes to `analysis-cache.sqlite3` inside `--cache-dir`. A valid cache entry from an older version can be read and copied into SQLite on demand.

Pass a local UTF-8 `.txt` or `.md` file up to 256 KiB to `run`. `batch` accepts an explicit list of documents and records each document or input error independently. The run ledger persists a copy of each input document, including its text, so choose a storage location appropriate for the material. Reports include selected excerpts, the document basename and digest, and a stage and attempt trace.

```sh
python -m swarm.workflow run notice.md --db .swarm-workflows/library.sqlite3 --mode single --budget 1
python -m swarm.workflow batch notice.md hours.txt --db .swarm-workflows/library.sqlite3 --output .swarm-workflows/reports
python -m swarm.workflow inspect 1 --db .swarm-workflows/library.sqlite3
python -m swarm.workflow export 1 --db .swarm-workflows/library.sqlite3 --output .swarm-workflows/reports
```

Use `--reuse` for an exact successful cache hit. The lookup includes the immutable document, source, workflow definition, stage versions, replay scenario and budget. Changes to any of those create a new run. Batch exports use separately numbered run directories and a batch index. Repeat exports use a readable `-v2` suffix and preserve previous reports.

## Stages and evidence

The three-stage workflow extracts the first six nonempty lines, checks the cited document name, inclusive line range and literal text against the saved snapshot, then builds a short extractive summary. The baseline `brief` stage runs the same operations within one stage invocation. Stage functions receive the snapshot and the typed outputs of their dependencies. They operate on text in memory and use no external tools or model calls. Citation line breaks are represented as LF in quotes even if the saved document used CRLF. Any rejected citation is listed with its reason. Literal matches establish where the text appears. The report makes no claim about whether statements in the document are true.

You can select the workflow with `--mode three` or `--mode single`, or provide a JSON file with `--config`. A specification has at most 32 nodes and exactly one final report. Registered stages are `extract`, `verify`, `report`, and `brief`. The validator checks dependencies, input types and cycles before reserving a call. For example, put this in `custom-workflow.json` and run with `--config custom-workflow.json`.

```json
{
  "nodes": [
    {"name": "read", "stage": "extract", "max_attempts": 2},
    {"name": "check", "stage": "verify", "after": ["read"]},
    {"name": "publish", "stage": "report", "after": ["check"]}
  ]
}
```

## Attempts and recovery

An SQLite transaction reserves budget and inserts an attempt before a stage starts. `--workers` controls parallel processing of independent ready stages, up to eight. Each attempt consumes one stage call, including retries and interrupted attempts. A configured retry limit applies to retryable failures. The synthetic rate limit is immediately eligible for retry. The authentication error is terminal. A final report appears only when every required node has a committed valid output. Outcomes include failed, blocked and cancelled runs, with the reason recorded at stage level.

Run `resume` with the existing run ID to continue an interrupted workflow. A per-run local OS lock rejects competing executors before they can reserve budget. The operating system releases the lock when the process exits. A resumed attempt uses the stored document and workflow, marks unfinished attempts interrupted, and keeps completed stages. The remaining budget applies to the resumed run. An interrupted attempt has unavailable duration and token usage. The ledger tracks local stage attempts separately from model calls, tool calls and messages, which are zero in this workflow. Token usage and provider cost are unavailable.

```sh
python -m swarm.workflow run --db .swarm-workflows/recovery.sqlite3 --budget 4 --replay interrupt
python -m swarm.workflow resume 1 --db .swarm-workflows/recovery.sqlite3 --output .swarm-workflows/reports
```

`run`, `resume`, and `batch` exit with status 1 when the analysis did not succeed. Input or configuration errors exit with status 2. `inspect` and `export` can read incomplete runs by ID.

## Offline comparison

The `demo` command writes `experiments.json` and HTML/JSON reports for cold single-stage and three-stage runs, exact cache reuse, rate-limit retry, rejected authentication, malformed JSON, an incomplete report, a forged citation, budget exhaustion, an interrupted run, recovery and a clean restart. The bundled source is a synthetic library notice. Failure behaviors are labeled as fixture replay. Compare `new_attempts` to see whether execution made progress without recomputing a completed stage. The wall time captures a local observation from run lookup and execution, excluding export. These experiments measure the behavior of the workflow and do not assess model accuracy.
