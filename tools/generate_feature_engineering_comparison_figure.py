"""Create a thesis figure from completed validation-only feature comparisons.

This script reads recorded result files. It never loads a dataset, fits a model,
scores a model, or evaluates a test split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPOSITORY_ROOT / "docs" / "images" / "supporting_studies"

ORIGINAL_RUN_ID = "72fcb6b0a5394bcea26ddd2b75a79c61"
IBM_RUN_ID = "6a20d772dc9d472bbaa3512290272dfc"

SOURCES = {
    "original": REPOSITORY_ROOT
    / "mlartifacts"
    / ORIGINAL_RUN_ID
    / "artifacts"
    / "sender_location_feature_comparison.json",
    "ibm": REPOSITORY_ROOT
    / "mlartifacts"
    / IBM_RUN_ID
    / "artifacts"
    / "ibm_aml_account_behaviour_comparison.json",
    "handbook": REPOSITORY_ROOT
    / "studies"
    / "handbook_simulated_fraud"
    / "feature_engineering_validation_results.json",
}

BASELINE_COLOUR = "#3777A8"
CANDIDATE_COLOUR = "#26836B"
TEXT_COLOUR = "#182733"


def read_json(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Required recorded result is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_comparisons() -> list[dict]:
    original = read_json(SOURCES["original"])
    if original["evidence_scope"] != "full_data" or original["test_split_evaluated"]:
        raise ValueError("The original comparison must be the full validation-only result.")
    original_control = original["group_results"]["original_v1"]
    original_candidate = original["group_results"]["sender_location_history_v1"]

    ibm = read_json(SOURCES["ibm"])
    if ibm["evidence_scope"] != "full_validation" or ibm["test_split_evaluated"]:
        raise ValueError("The IBM comparison must be the full validation-only result.")
    if ibm["model_configuration_changed_between_groups"]:
        raise ValueError("The IBM model configuration changed between feature groups.")
    ibm_control = ibm["groups"]["transaction_fields_reference"]["validation_metrics"]
    ibm_candidate = ibm["groups"]["account_behaviour_candidate"]["validation_metrics"]

    handbook = read_json(SOURCES["handbook"])
    if handbook["test_split_evaluated"]:
        raise ValueError("The Handbook follow-up must exclude its test period.")
    handbook_groups = {row["candidate"]: row for row in handbook["candidates"]}
    handbook_control = handbook_groups["baseline"]
    handbook_candidate = handbook_groups["customer_spending_context"]

    comparisons = [
        {
            "title": "Original fraud dataset",
            "model": "Fixed Random Forest",
            "protocol": "Stratified validation (n = 750,000)",
            "labels": ["Original fields", "+ sender-location history"],
            "values": [original_control["validation_pr_auc"], original_candidate["validation_pr_auc"]],
            "summary_run_id": ORIGINAL_RUN_ID,
            "component_run_ids": [original_control["run_id"], original_candidate["run_id"]],
        },
        {
            "title": "IBM HI-Small AML",
            "model": "Fixed LightGBM",
            "protocol": "Stratified validation (n = 761,584)",
            "labels": ["Transaction fields", "+ account behaviour"],
            "values": [
                ibm_control["validation_average_precision"],
                ibm_candidate["validation_average_precision"],
            ],
            "summary_run_id": IBM_RUN_ID,
            "component_run_ids": [ibm["historical_baseline_run"], IBM_RUN_ID],
        },
        {
            "title": "Handbook simulated fraud",
            "model": "Fixed Histogram Gradient Boosting",
            "protocol": "Chronological validation (n = 263,123)",
            "labels": ["Baseline fields", "+ customer spending history"],
            "values": [
                handbook_control["validation"]["average_precision"],
                handbook_candidate["validation"]["average_precision"],
            ],
            "summary_run_id": None,
            "component_run_ids": [handbook_control["run_id"], handbook_candidate["run_id"]],
        },
    ]

    for comparison in comparisons:
        control, candidate = comparison["values"]
        if control <= 0 or candidate <= 0:
            raise ValueError("Average Precision values must be positive.")
        comparison["relative_gain"] = (candidate / control - 1.0) * 100.0
    return comparisons


def render(comparisons: list[dict]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "text.color": TEXT_COLOUR,
            "axes.labelcolor": TEXT_COLOUR,
            "axes.titlecolor": TEXT_COLOUR,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))
    for index, (ax, comparison) in enumerate(zip(axes, comparisons), start=1):
        values = comparison["values"]
        bars = ax.bar(
            [0, 1],
            values,
            width=0.62,
            color=[BASELINE_COLOUR, CANDIDATE_COLOUR],
            edgecolor="white",
            linewidth=0.8,
        )
        upper = max(values) * 1.31
        ax.set_ylim(0, upper)
        ax.set_xticks([0, 1], comparison["labels"])
        ax.tick_params(axis="x", labelrotation=0, labelsize=9)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.grid(axis="y", alpha=0.2, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_ylabel("Validation Average Precision (AP)")
        ax.set_title(
            f"{chr(64 + index)}. {comparison['title']}",
            loc="left",
            fontsize=13,
            fontweight="bold",
            pad=43,
        )
        ax.text(
            0,
            1.025,
            f"{comparison['model']}\n{comparison['protocol']}",
            transform=ax.transAxes,
            fontsize=9,
            color="#4F5D67",
            va="bottom",
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + upper * 0.025,
                f"{value:.6f}",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )
        ax.annotate(
            f"+{comparison['relative_gain']:.2f}% relative",
            xy=(1, values[1]),
            xytext=(0.5, upper * 0.91),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=CANDIDATE_COLOUR,
            arrowprops={"arrowstyle": "-|>", "color": CANDIDATE_COLOUR, "lw": 1.1},
        )

    fig.suptitle(
        "Effect of past-only behavioural features under fixed validation protocols",
        fontsize=16,
        fontweight="bold",
        y=0.995,
    )
    fig.text(
        0.5,
        0.012,
        "Each panel has its own AP scale. Compare baseline versus candidate within a panel only; targets, datasets, "
        "models and split protocols differ. All results are validation-only and no test split was evaluated for this figure.",
        ha="center",
        va="bottom",
        fontsize=9,
        color="#4F5D67",
    )
    fig.tight_layout(rect=(0.015, 0.08, 0.985, 0.84), w_pad=2.5)

    png_path = OUTPUT_DIR / "behavioural_feature_validation_comparison.png"
    pdf_path = OUTPUT_DIR / "behavioural_feature_validation_comparison.pdf"
    fig.savefig(png_path, dpi=240, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    manifest = {
        "purpose": "Thesis figure from recorded validation-only comparisons; no model fitting or scoring.",
        "outputs": [png_path.name, pdf_path.name],
        "interpretation_rule": "Compare baseline and candidate only within each panel.",
        "comparisons": comparisons,
        "sources": [
            {
                "path": str(path.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
                "sha256": sha256(path),
            }
            for path in SOURCES.values()
        ],
    }
    (OUTPUT_DIR / "figure_sources.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved PNG, PDF and provenance manifest to: {OUTPUT_DIR}")


def main() -> None:
    render(extract_comparisons())


if __name__ == "__main__":
    main()
