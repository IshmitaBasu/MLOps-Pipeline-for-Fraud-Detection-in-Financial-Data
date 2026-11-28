"""Prepare, verify or serve the frozen research model; no retraining or test scoring."""

# %% Imports and command-line options
from __future__ import annotations

import argparse
from pathlib import Path

# %% Repository bootstrap for direct script and VS Code cell execution
import sys

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from fraud_detection.serving.api import create_app
from fraud_detection.serving.registry import RESEARCH_MODEL_NAME, RegistrySelection
from fraud_detection.serving.service import load_deployment, load_registry_deployment, prepare_deployment
from fraud_detection.paths import REPOSITORY_ROOT

PROJECT_DIR = REPOSITORY_ROOT
DEFAULT_MANIFEST = PROJECT_DIR / "serving_artifacts" / "research_v1" / "manifest.json"
DEFAULT_REGISTRY_URI = f"sqlite:///{(PROJECT_DIR / 'mlflow_tracking.db').as_posix()}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "verify", "serve"), default="verify")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--host",
        choices=("127.0.0.1", "0.0.0.0"),
        default="127.0.0.1",
        help="Use 0.0.0.0 only inside a container; publish the container port to localhost on the host machine.",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-source", choices=("bundle", "registry"), default="bundle")
    parser.add_argument("--registry-uri", default=DEFAULT_REGISTRY_URI)
    parser.add_argument("--registry-model-name", default=RESEARCH_MODEL_NAME)
    parser.add_argument("--registry-model-version")
    return parser.parse_args()


def registry_selection(args: argparse.Namespace) -> RegistrySelection | None:
    if args.model_source == "bundle":
        return None
    if not args.registry_model_version:
        raise ValueError("Registry mode requires --registry-model-version; aliases and implicit latest versions are not used.")
    return RegistrySelection(args.registry_uri, args.registry_model_name, args.registry_model_version)


# %% Preparation and read-only readiness verification
def main() -> None:
    args = parse_args()
    manifest = args.manifest.resolve()
    selection = registry_selection(args)
    if args.mode == "prepare":
        if manifest.name != "manifest.json":
            raise ValueError("Preparation requires an output path ending in manifest.json.")
        path = prepare_deployment(PROJECT_DIR, manifest.parent)
        print(f"Prepared isolated serving bundle: {path}")
        print("No model was trained, registered or promoted; no test rows were scored.")
    elif args.mode == "verify":
        if selection is None:
            service = load_deployment(manifest, manifest.parent / "predictions.sqlite")
        else:
            ledger = manifest.parent / f"predictions_{selection.model_name}_v{selection.version}.sqlite"
            service = load_registry_deployment(manifest, ledger, selection)
        try:
            service.check_ready()
            print(f"Ready: evaluated research model {service.manifest['model_run_id']}")
            if selection is not None:
                print(f"Registry model: {selection.model_name}, version {selection.version} (explicit research pin).")
            print(f"Online queries must be after {service.manifest['state_cutoff']}.")
            print("Readiness verified without making predictions or evaluating the test set.")
        finally:
            service.close()

    # %% Single-process, loopback-only development server
    else:
        import uvicorn

        uvicorn.run(
            create_app(manifest_path=manifest, registry_selection=selection), host=args.host, port=args.port, workers=1
        )


if __name__ == "__main__":
    main()
