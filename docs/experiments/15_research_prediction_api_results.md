# Research prediction API: implementation and verification

## Status

Implemented and checked locally on 6 October 2026, then packaged and verified in Docker on 22 October 2026. Future-online serving against the frozen training state is working. The exact Stage 14 pipeline is reused; no model was retrained, promoted or evaluated again on the final test partition. The unchanged artifact was registered separately as research model version 1. Export-backed serving remains the Docker default, and explicit host-local registry loading is also verified.

The original checks used temporary synthetic stores and in-process FastAPI HTTP requests. The later Docker check used the existing private serving bundle through a host bind mount. The canonical Feast files were not materialised or modified by either verification path.

## Verified full-size serving bundle

| Item | Recorded value |
| --- | --- |
| Evaluated model run | `37b41018f28646598344fbcfe4ea4db6` |
| Contract | `research_serving_v1` |
| Source population | Frozen 3,500,000 training transactions |
| Expected latest sender entities | 892,006 |
| Expected latest sender-location entities | 3,208,923 |
| Latest effective snapshot cutoff | `2024-01-01T22:53:53.515484+00:00` |
| Primary research threshold | `0.5226022799524157` |
| Registry / production approval | Research version 1 registered later / production approval false |

The source tables contain multiple historical snapshots per entity, so these latest entity counts are smaller than the snapshot-row totals documented in Stage 09. Full source hashes, model schema, library versions and copied online row counts were verified. Future-online queries are accepted only after the recorded cutoff.

## Synthetic checks

Fifteen serving tests cover request validation and timezone conversion, exact model-input order, missing numeric values, cold starts, new locations, invalid counts, label/history injection, duplicate IDs, conflicting requests, store outages, rejection of historical online requests, registry metadata and registry-score adaptation.

At the initial serving implementation, the complete repository suite passed 93 tests, including the 12 new serving tests. It was run from `Code snippets`; a thesis-root invocation initially failed two existing repository-relative path checks, so the documented full-suite command enters the repository first.

After the serving-contract refactor, Docker packaging, container prediction and documentation update, the expanded full repository suite was run again on 22 October 2026. It completed 141 tests in 32.767 seconds with `OK`; there were no failures or errors. This regression run included data ingestion, feature-store, modelling, test-isolation, registration, API, monitoring, predictive-signal and IBM AML safeguards. It did not retrain the research model or rescore the completed final test partition.

Three warning categories were visible but did not affect the result: MLflow recommended adding `predict` type hints for automatic validation/signature inference; Starlette reported a future test-client dependency migration; and the IBM LightGBM round-trip test repeated the expected warning that pickle/cloudpickle artifacts must be loaded only from trusted sources. No dependency was changed solely to hide these warnings.

The synthetic snapshot index matched the directly calculated training history and excluded validation/test contributions. Equal-time training events saw no same-time history. A real temporary Feast store returned the expected `(2, 2)` counts for a known pair, `(2, 0)` for a new pair and `(0, 0)` for an unseen sender. Historical retrieval at the tied first event returned zero. Removing a synthetic known-state row caused failure rather than a zero default. No canonical store rows were removed.

These are technical verification results, not additional predictive-performance experiments. Broad historical training/validation replay parity and a historical replay endpoint remain outstanding.

## Invented request through the saved model

Two invented future transactions with an unseen example sender were sent through the in-process API. Both used amount `120.0`, an explicit null time-since-last-transaction field and example categorical values. No fraud label was supplied.

| Check | Result |
| --- | --- |
| Readiness endpoint | HTTP 200 |
| Prediction endpoint | HTTP 200 |
| Retrieved history | Sender 0, sender-location 0, new-location flag 0 |
| Score | `0.004314441974721781` |
| Decision | `not_flagged` at the unchanged research threshold |
| Cold start | True |
| Direct saved-pipeline score versus API score | Exact equality for the second request |
| Versioned request/feature/response logging | Persisted in the ignored local SQLite ledger |

The first request took approximately 1,973 ms while readiness rescanned full-state membership. After moving those full scans to startup and keeping immutable-file checks plus health probes per request, the second request recorded approximately 76.64 ms. These are two local technical observations under different implementation conditions, not a controlled latency benchmark or a production SLA. Startup still performs full integrity checks.

The score above is not a fraud probability estimate validated for this invented transaction. It only demonstrates that the model loads, features can be assembled, and the interface returns and records the unchanged decision rule. It does not improve or replace Stage 14's weak predictive results.

## Manual browser verification

On 6 October 2026, the local Uvicorn server was started and checked through Swagger at `http://127.0.0.1:8000/docs`. The screenshots supplied from the browser show HTTP 200 and `status: ready` for `/health/ready`, followed by a successful `/predict` request for invented transaction `manual-demo-001`.

![API readiness response showing HTTP 200, ready status and the evaluated model reference](../images/15_api_readiness.png)

Figure 1. The readiness check confirms that the evaluated research model and frozen feature state are available. Production approval remains false.

![Successful prediction response for invented transaction manual-demo-001](../images/15_api_prediction_response.png)

Figure 2. The API returns the score, unchanged threshold, decision and model/state references for an invented transaction. This is a serving check, not evidence of fraud-detection accuracy.

| Observed response field | Value |
| --- | --- |
| HTTP status | 200 |
| Score | `0.004314441974721781` |
| Decision | `not_flagged` |
| Threshold | `0.5226022799524157` |
| Cold start | True |
| Model registered / production approved | False / False |
| Reported processing latency | Approximately 220.10 ms |

The manual request supplied the example account, Berlin location, amount `120.0` and the prepared example predictors from the feature contract. Its score matches the earlier technical demonstration. This confirms browser-to-server request handling and a versioned model response; it does not establish genuine transaction legitimacy, fraud-detection quality or a latency benchmark. The listed HTTP 422 validation response below the successful Swagger response is schema documentation, not evidence that this request failed.

## Dockerized prediction verification

On 22 October 2026, image `financial-fraud-research-api:research-v1` was built from the repository Dockerfile. A container named `financial-fraud-research-api` was started with host address `127.0.0.1:8000` mapped to container port `8000`. The ignored `serving_artifacts/research_v1` directory was bind-mounted into the container so that the verified model and frozen feature state could be read and the prediction ledger could persist on the host.

The readiness and liveness endpoints returned HTTP 200. Swagger loaded from the container, and one invented transaction was submitted through `/predict`. The host ledger was subsequently inspected in read-only mode and contained exactly one row with the Docker demonstration identifier.

| Docker verification field | Recorded value |
| --- | --- |
| Image | `financial-fraud-research-api:research-v1` |
| Container | `financial-fraud-research-api` |
| Host/container mapping | `127.0.0.1:8000` to container `8000` |
| Transaction | `docker-demo-20261022-001` |
| Event time after normalization | `2026-10-22T16:00:00+00:00` |
| Retrieved history | Sender 0, sender-location 0, new-location flag 0 |
| Cold start | True |
| Score | `0.5310478538768171` |
| Frozen threshold | `0.5226022799524157` |
| Decision | `review` |
| Model run | `37b41018f28646598344fbcfe4ea4db6` |
| Production approved | False |
| Recorded request latency | Approximately 479.83 ms |
| Ledger result | One Docker demonstration row persisted; four total historical demonstration rows were present |

This is an end-to-end serving check, not a new model evaluation. The invented row has no known fraud outcome, so the `review` result cannot be classified as correct or incorrect. The single latency observation includes local container and feature-access conditions and is not a benchmark or service-level claim. The request did not update the frozen feature state, retrain the model, read the held-out test partition or modify MLflow evidence.

## Remaining boundaries

- Local, unauthenticated, single-worker prototype only; not deployed publicly.
- Frozen latest training history only; requests do not advance behavioural state.
- Original upstream score features are supplied by the caller; their live computation is not implemented.
- The serving ledger is persistent and private; automated retention and access controls remain unimplemented.
- A real delayed-label join and Streamlit remain pending. The aggregate research monitoring reference was frozen separately in Stage 18; Docker packaging and local container verification are complete for FastAPI only, and MLflow is still a workstation process.
- Final test evidence remains closed to further tuning or repeated evaluation.

## Explicit registry-loading verification

On 23 November 2026, the API's registry mode loaded and verified `financial_fraud_lightgbm_research`, version `1`, in read-only readiness mode. The command was:

```powershell
.\masters_thesis\Scripts\python.exe ".\Code snippets\stages\15_research_prediction_api.py" --mode verify --model-source registry --registry-model-version 1
```

The selected model resolved to evaluated run `37b41018f28646598344fbcfe4ea4db6`, matched the local serving bundle's model checksum and thirteen-feature contract, and passed history readiness. The initial verification did not make a prediction; no model was registered or promoted, and no test data was read. Registry mode creates a separate versioned prediction ledger and returns the explicit registry name/version through readiness and prediction metadata. The Docker container remains export-backed because its current local bind mount does not provide a portable shared MLflow registry or artifact store.

The fifteen focused serving tests passed after this change. They use temporary synthetic state and do not access the canonical transaction source, final-test partition or private full-size bundle.

### Manual registry-backed prediction

On 24 November 2026, the local Swagger interface submitted one invented future transaction, `registry-demo-002`, through the explicitly pinned registry version. Its timestamp was normalized from `2026-11-24T18:00:00+01:00` to `2026-11-24T17:00:00+00:00`, which is after the frozen state cutoff.

| Response field | Observed value |
| --- | --- |
| HTTP status | 200 |
| Score | `0.5310478538768171` |
| Decision | `review` |
| Threshold | `0.5226022799524157` |
| Evaluated model run | `37b41018f28646598344fbcfe4ea4db6` |
| Registry model / version | `financial_fraud_lightgbm_research` / `1` |
| Registered / production approved | True / False |
| Cold start | True |
| Recorded latency | Approximately 150.40 ms |

This confirms the full local path: FastAPI accepted the request, retrieved the frozen history state, called the explicitly pinned MLflow registry model and returned versioned prediction metadata. The invented transaction has no known outcome, so the returned `review` decision is a technical serving result, not new evidence of predictive accuracy. The request did not retrain, register, promote or evaluate the model.
