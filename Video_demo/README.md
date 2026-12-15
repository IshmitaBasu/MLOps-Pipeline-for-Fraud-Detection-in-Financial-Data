# Interactive MLOps walkthrough

This folder contains a self-contained presentation asset for the thesis demonstration. It is intentionally separate from the data, modelling, feature-store, API and monitoring implementation.

The page illustrates the system and its checks:

1. Historical raw data through schema checks, safe cleaning, gold-table creation, feature/label handoff and the Feast feature contract.
2. A newly arrived same-schema CSV through stable-file checks, checksum/schema validation, raw and clean SQLite storage, and an explicit stop before model training.
3. A controlled ML experiment through a frozen snapshot, split, train-fitted transformations, candidate experiments, MLflow validation evidence and registry registration.
4. A new transaction through FastAPI validation, the serving contract, scoring, fixed threshold and the local prediction ledger.
5. Monitoring, human investigation and the deliberately controlled path required before a future model version could be selected.
6. CI code and synthetic-container checks, plus a separately invoked candidate review gate.

The CI lane also describes manual GitHub Container Registry delivery. Hosted run #3 for commit `cb097cb` succeeded on its second attempt after project-owner approval; the image contains no private model bundle and does not deploy a model. Details, including the first failed attempt and image digest, are in the [CI guide](../docs/guides/ci_and_model_gates.md).

Before the animated routes, a compact system overview presents the primary research path as prepared data, controlled study, pinned registry version and API scoring. Each stage states what it receives, what it produces and the control that constrains it. A separate change-control strip makes the core boundary explicit: later data is stored and monitored, but cannot retrain, promote or replace the serving model automatically.

It is a visual explanation only. It makes no API call, does not access data, does not train a model and cannot change the registry or serving state.

## Run locally

From the thesis root in PowerShell:

```powershell
Push-Location ".\Code snippets\Video_demo"
try {
    ..\..\masters_thesis\Scripts\python.exe -m http.server 8090
} finally {
    Pop-Location
}
```

Open <http://127.0.0.1:8090> in a browser. Press `Ctrl+C` in the terminal when the demonstration is finished.

Start one route and it will play automatically at a deliberately slow pace. Use **Pause animation** at any time—during the explanation period or while a packet is moving—to stop the walkthrough like a video. The button changes to **Resume animation** until you are ready to continue.

The controls follow the intended presentation order: historical data into the ML pipeline, new-data ingestion, a new API request, the controlled future model-change route, and CI and model checks. The last route is a guided explanation: the two CI jobs run independently, and the candidate gate is invoked separately. Clicking a card also pauses an active route and shows its plain-language explanation.

The stage guide above the map updates throughout the walkthrough. Its title defines the current component, **How it is done here** explains the concrete thesis implementation, and **Why it matters / control** states the relevant MLOps boundary. This includes the monitoring, registry, API, new-data and future-model-change steps.

The walkthrough ends with three genuine local screenshots: a Swagger prediction response, MLflow model registry Version 1, and a running Docker container. They are stored under `evidence/` and document the local research prototype without inventing operational results. The feature-contract-to-training-snapshot handoff is slowed to ten seconds because it is the key data/ML pipeline join.

The five route controls stay visible while the page scrolls. Click a stage card to pause the walkthrough and open its Input, What happens, Output and Concrete example explanation. Click any evidence screenshot to open it in a full-size popup. Close a popup with the × button, the area outside it, or Escape.

## Recording suggestion

1. Open the page at `http://127.0.0.1:8090`.
2. Click **Play guided walkthrough** and narrate the two routes and their shared feature contract.
3. After the animation, briefly show the existing Swagger API, MLflow run/model registry and Docker container separately.
4. Do not describe it as a live production system or claim automatic retraining.
