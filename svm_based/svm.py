from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SCRIPT_DIR = Path(__file__).resolve().parent
LABELS = ("negative", "positive", "surprise")
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
NON_FEATURE_COLUMNS = {"sample_path", "emotion", "folder"}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an independent LOSO SVM for every CSV in reports_all_dx_dy."
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=SCRIPT_DIR.parent ,
        help="Directory containing input CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SCRIPT_DIR ,
        help="Directory in which experiment results are saved.",
    )
    parser.add_argument("--kernel", choices=("linear", "rbf", "poly", "sigmoid"), default="rbf")
    parser.add_argument("--c", type=float, default=0.5, help="SVM penalty parameter C.")
    parser.add_argument(
        "--gamma",
        default="scale",
        help="SVM gamma: scale, auto, or a floating-point number.",
    )
    parser.add_argument("--seed", type=int, default=511)
    parser.add_argument(
        "--max-folders",
        type=int,
        default=None,
        help="Optional debugging limit on the number of test folders per CSV.",
    )
    return parser.parse_args()


def parse_gamma(value: str) -> str | float:
    if value in {"scale", "auto"}:
        return value
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError("--gamma must be 'scale', 'auto', or a number.") from exc


def infer_folder(sample_path: object) -> str:
    normalized = str(sample_path).strip().replace("\\", "/")
    first_part = normalized.split("/")[0]
    for pattern in (r"^(sub\d+)(?:_|$)", r"^(s\d+)(?:_|$)", r"^(\d{3})(?:_|$)"):
        match = re.match(pattern, first_part, flags=re.IGNORECASE)
        if match:
            return match.group(1).lower()
    return first_part.split("_")[0].lower()


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", value)]


def make_model(args: argparse.Namespace) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel=args.kernel,
                    C=args.c,
                    gamma=parse_gamma(args.gamma),
                    class_weight="balanced",
                    random_state=args.seed,
                ),
            ),
        ]
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "uf1": float(
            f1_score(
                y_true, y_pred, labels=range(len(LABELS)), average="macro", zero_division=0
            )
        ),
        "uar": float(
            recall_score(
                y_true, y_pred, labels=range(len(LABELS)), average="macro", zero_division=0
            )
        ),
    }


def load_csv(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    frame = pd.read_csv(csv_path, encoding="utf-8-sig")
    required = {"sample_path", "emotion"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns {missing}")

    frame = frame.copy()
    frame["emotion"] = frame["emotion"].astype(str).str.strip().str.lower()
    frame = frame[frame["emotion"].isin(LABEL_TO_ID)].reset_index(drop=True)
    frame["folder"] = frame["sample_path"].map(infer_folder)
    features = [column for column in frame.columns if column not in NON_FEATURE_COLUMNS]
    if not features:
        raise ValueError("No feature columns found")
    return frame, features


def run_one_csv(
    csv_path: Path,
    output_root: Path,
    args: argparse.Namespace,
) -> dict[str, object]:
    frame, features = load_csv(csv_path)
    folders = sorted(frame["folder"].unique().tolist(), key=natural_key)
    if args.max_folders is not None:
        folders = folders[: args.max_folders]

    dataset_dir = output_root / csv_path.stem
    dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": features}).to_csv(
        dataset_dir / "feature_columns.csv", index=False, encoding="utf-8-sig"
    )

    all_true: list[int] = []
    all_pred: list[int] = []
    prediction_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    skipped_rows: list[dict[str, str]] = []

    all_folders = frame["folder"].tolist()
    unique_samples = frame["sample_path"].nunique()
    print(f"  [SANITY CHECK] {len(all_folders)} samples -> {len(folders)} folders")
    print(f"  [SANITY CHECK] Unique sample paths: {unique_samples}")
    if unique_samples != len(frame):
        print("  ⚠️ WARNING: Duplicate sample_path detected!")

    for fold_number, folder in enumerate(folders, start=1):
        test_mask = frame["folder"] == folder
        train_frame = frame.loc[~test_mask].reset_index(drop=True)
        test_frame = frame.loc[test_mask].reset_index(drop=True)
        if train_frame.empty or test_frame.empty:
            skipped_rows.append({"folder": folder, "reason": "empty train or test set"})
            continue
        if train_frame["emotion"].nunique() < 2:
            skipped_rows.append({"folder": folder, "reason": "training set has fewer than 2 classes"})
            continue

        x_train = train_frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        y_train = train_frame["emotion"].map(LABEL_TO_ID).to_numpy(np.int64)
        x_test = test_frame[features].apply(pd.to_numeric, errors="coerce").to_numpy(np.float32)
        y_test = test_frame["emotion"].map(LABEL_TO_ID).to_numpy(np.int64)

        model = make_model(args)
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test).astype(np.int64)
        all_true.extend(y_test.tolist())
        all_pred.extend(y_pred.tolist())

        fold_metric = metrics(y_test, y_pred)
        fold_rows.append(
            {
                "csv": csv_path.name,
                "fold": fold_number,
                "test_folder": folder,
                "train_samples": len(train_frame),
                "test_samples": len(test_frame),
                **fold_metric,
            }
        )
        for row_index, (true_id, pred_id) in enumerate(zip(y_test, y_pred)):
            prediction_rows.append(
                {
                    "csv": csv_path.name,
                    "test_folder": folder,
                    "sample_path": test_frame.loc[row_index, "sample_path"],
                    "emotion": LABELS[int(true_id)],
                    "pred_emotion": LABELS[int(pred_id)],
                    "correct": int(true_id == pred_id),
                }
            )

        print(
            f"  folder={folder:<8} train={len(train_frame):>4} test={len(test_frame):>3} "
            f"acc={fold_metric['accuracy']:.4f} uf1={fold_metric['uf1']:.4f} "
            f"uar={fold_metric['uar']:.4f}"
        )

    if not all_true:
        raise ValueError("No valid LOSO folds")

    y_true_array = np.asarray(all_true, dtype=np.int64)
    y_pred_array = np.asarray(all_pred, dtype=np.int64)
    overall = metrics(y_true_array, y_pred_array)
    summary: dict[str, object] = {
        "csv": csv_path.name,
        "samples": len(frame),
        "tested_samples": len(y_true_array),
        "folders": len(frame["folder"].unique()),
        "completed_folds": len(fold_rows),
        "skipped_folds": len(skipped_rows),
        "features": len(features),
        **overall,
    }

    pd.DataFrame(prediction_rows).to_csv(
        dataset_dir / "loso_predictions.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(fold_rows).to_csv(
        dataset_dir / "loso_fold_metrics.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(skipped_rows, columns=["folder", "reason"]).to_csv(
        dataset_dir / "loso_skipped.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        confusion_matrix(y_true_array, y_pred_array, labels=range(len(LABELS))),
        index=LABELS,
        columns=LABELS,
    ).to_csv(dataset_dir / "confusion_matrix.csv", encoding="utf-8-sig")
    summary["confusion_matrix"] = confusion_matrix(
        y_true_array, y_pred_array, labels=range(len(LABELS))
    )
    summary["prediction_rows"] = prediction_rows
    return summary


def main() -> None:
    args = parse_args()
    reports_dir = args.reports_dir.resolve()
    output_dir = args.output_dir.resolve()
    if not reports_dir.is_dir():
        raise FileNotFoundError(f"Reports directory does not exist: {reports_dir}")

    csv_paths = sorted(reports_dir.glob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in: {reports_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict[str, object]] = []
    merged_prediction_rows: list[dict[str, object]] = []
    failures: list[dict[str, str]] = []
    print(f"Input directory: {reports_dir}")
    print("Mode: independent LOSO; each CSV is its own training pool.")
    for csv_path in csv_paths:
        print(f"\n[{csv_path.name}]")
        try:
            summary = run_one_csv(csv_path, output_dir, args)
            summaries.append(summary)
            merged_prediction_rows.extend(summary["prediction_rows"])
            print(
                f"  final result: samples={summary['tested_samples']} | "
                f"accuracy={summary['accuracy']:.4f} | "
                f"weighted_f1={summary['weighted_f1']:.4f} | "
                f"uf1={summary['uf1']:.4f} | uar={summary['uar']:.4f}"
            )
            print("  confusion matrix (rows=true, columns=predicted):")
            print(
                pd.DataFrame(
                    summary["confusion_matrix"],
                    index=LABELS,
                    columns=LABELS,
                ).to_string()
            )
        except (OSError, ValueError, KeyError) as exc:
            failures.append({"csv": csv_path.name, "reason": str(exc)})
            print(f"  [SKIPPED] {exc}")

    summary_columns = [
        "csv",
        "samples",
        "tested_samples",
        "folders",
        "completed_folds",
        "skipped_folds",
        "features",
        "accuracy",
        "weighted_f1",
        "uf1",
        "uar",
    ]
    summary_frame = pd.DataFrame(summaries).reindex(columns=summary_columns)
    summary_frame.to_csv(
        output_dir / "loso_summary.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(failures, columns=["csv", "reason"]).to_csv(
        output_dir / "failed_csvs.csv", index=False, encoding="utf-8-sig"
    )

    merged_summary: dict[str, object] | None = None
    if merged_prediction_rows:
        merged_predictions = pd.DataFrame(merged_prediction_rows)
        merged_true = merged_predictions["emotion"].map(LABEL_TO_ID).to_numpy(np.int64)
        merged_pred = merged_predictions["pred_emotion"].map(LABEL_TO_ID).to_numpy(np.int64)
        merged_matrix = confusion_matrix(
            merged_true, merged_pred, labels=range(len(LABELS))
        )
        merged_summary = {
            "dataset": "all_csvs_merged",
            "csv_files": len(summaries),
            "tested_samples": len(merged_predictions),
            **metrics(merged_true, merged_pred),
        }
        merged_predictions.to_csv(
            output_dir / "merged_dataset_predictions.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame([merged_summary]).to_csv(
            output_dir / "merged_dataset_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
        pd.DataFrame(merged_matrix, index=LABELS, columns=LABELS).to_csv(
            output_dir / "merged_dataset_confusion_matrix.csv",
            encoding="utf-8-sig",
        )
    print("\n" + "=" * 110)
    print("FINAL LOSO RECOGNITION RESULTS")
    print("=" * 110)
    if summary_frame.empty:
        print("No valid recognition results.")
    else:
        terminal_columns = [
            "csv",
            "tested_samples",
            "completed_folds",
            "accuracy",
            "weighted_f1",
            "uf1",
            "uar",
        ]
        print(
            summary_frame[terminal_columns].to_string(
                index=False,
                formatters={
                    metric: lambda value: f"{value:.4f}"
                    for metric in ("accuracy", "weighted_f1", "uf1", "uar")
                },
            )
        )
    if merged_summary is not None:
        print("\n" + "=" * 110)
        print("MERGED DATASET RESULT (predictions from all independent CSV LOSO models)")
        print("=" * 110)
        print(f"CSV files      : {merged_summary['csv_files']}")
        print(f"Tested samples : {merged_summary['tested_samples']}")
        print(f"Accuracy       : {merged_summary['accuracy']:.4f}")
        print(f"Weighted-F1    : {merged_summary['weighted_f1']:.4f}")
        print(f"UF1            : {merged_summary['uf1']:.4f}")
        print(f"UAR            : {merged_summary['uar']:.4f}")
        print("Confusion matrix (rows=true, columns=predicted):")
        print(pd.DataFrame(merged_matrix, index=LABELS, columns=LABELS).to_string())
    print(f"\nFinished: {len(summaries)} succeeded, {len(failures)} failed")
    print(f"Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
