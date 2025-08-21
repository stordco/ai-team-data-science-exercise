#!/usr/bin/env python3
"""Train the delivery time prediction model"""

import json
import logging
import click
from data_source import DataSource
from common import DeliveryTimePredictor, get_feature_summary, MODEL_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@click.command()
@click.option("--version", default="v1", help="Model version")
@click.option("--save", is_flag=True, help="Save trained model")
def main(version: str, save: bool):
    """Train delivery time prediction model"""

    logger.info("=" * 50)
    logger.info("Starting model training pipeline")
    logger.info("=" * 50)

    # Initialize data source (will use either BigQuery or CSV based on which file is present)
    data_source = DataSource()

    logger.info("\n1. Loading training data...")
    X, y = data_source.load_training_data()
    logger.info(f"   Loaded {len(X)} samples with {X.shape[1]} features")

    feature_summary = get_feature_summary(X)
    logger.info("\nTop features by missing data:")
    print(feature_summary.head(10)[["feature", "missing_pct", "unique_values"]])

    logger.info("\n2. Training XGBoost model...")
    model = DeliveryTimePredictor(version=version)
    results = model.train(X, y)

    logger.info("\n" + "=" * 50)
    logger.info("TRAINING RESULTS")
    logger.info("=" * 50)
    logger.info(f"\nTrain Metrics:")
    for metric, value in results["train_metrics"].items():
        logger.info(f"  {metric}: {value:.3f}")

    logger.info(f"\nTest Metrics:")
    for metric, value in results["test_metrics"].items():
        logger.info(f"  {metric}: {value:.3f}")

    logger.info("\nTop 10 Most Important Features:")
    importance_df = model.get_feature_importance()
    for _, row in importance_df.head(10).iterrows():
        logger.info(
            f"  {row['rank']:2d}. {row['feature'][:30]:30s} {row['importance']:8.1f}"
        )

    logger.info("\nError Analysis by State (sample):")

    X_sample = X.sample(min(1000, len(X)))
    y_sample = y.loc[X_sample.index]

    to_state_cols = [col for col in X.columns if col.startswith("to_state_")]
    if to_state_cols:
        state_data = X_sample[to_state_cols].idxmax(axis=1).str.replace("to_state_", "")
        X_sample["to_state"] = state_data

        error_analysis = model.analyze_errors(X_sample, y_sample, segment_col="to_state")
        print(error_analysis.head(10))

    if save:
        logger.info(f"\n3. Saving model to {MODEL_DIR}...")
        model.save_model()

        results_path = MODEL_DIR / f"training_results_{version}.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"   Results saved to {results_path}")

    logger.info("\n" + "=" * 50)
    logger.info("Training pipeline complete!")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()