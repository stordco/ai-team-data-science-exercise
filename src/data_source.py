"""BigQuery data source for training data"""

import os
import logging
from typing import Tuple
import pandas as pd
from google.cloud import bigquery
from google.api_core import client_info
from common import GOOGLE_CLOUD_PROJECT, BQ_DATASET, DATA_DIR, engineer_features, prepare_training_data

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BigQueryDataSource:
    """BigQuery-based data source for training"""

    def __init__(self):
        self.project_id = GOOGLE_CLOUD_PROJECT
        self.dataset_id = BQ_DATASET
        
        # Setup BigQuery emulator if configured
        emulator_host = os.getenv("BIGQUERY_EMULATOR_HOST", "localhost:9050")
        if emulator_host:
            if not emulator_host.startswith(('http://', 'https://')):
                emulator_host = f"http://{emulator_host}"
            os.environ["BIGQUERY_EMULATOR_HOST"] = emulator_host
            logger.info(f"Using BigQuery emulator at {emulator_host}")
        
        self.client = bigquery.Client(
            project=self.project_id,
            client_info=client_info.ClientInfo(user_agent="ml-interview/1.0"),
        )

    def load_training_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load and prepare training data from BigQuery"""
        
        # Extract raw data
        raw_df = self._extract_training_data()
        
        # Engineer features using common logic
        featured_df = engineer_features(raw_df)
        
        # Prepare for training using common logic
        X, y = prepare_training_data(featured_df)
        
        return X, y

    def _extract_training_data(self) -> pd.DataFrame:
        """Extract training data from BigQuery with basic features"""

        query_file = DATA_DIR / "parcel_features.sql"
        query = open(query_file).read()
        query = query.format(project_id=self.project_id, dataset_id=self.dataset_id)

        logger.info("Extracting training data from BigQuery...")
        query_job = self.client.query(query)
        df = query_job.result().to_dataframe()
        logger.info(f"Extracted {len(df)} records")

        return df

class CSVDataSource:
    """CSV-based data source for training (public repo version)"""

    def __init__(self):
        self.data_file = DATA_DIR / "training_data.csv"
        if not self.data_file.exists():
            raise FileNotFoundError(
                f"Training data not found at {self.data_file}. "
                "Please ensure the data file exists."
            )

    def load_training_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """Load and prepare training data from CSV"""
        
        logger.info(f"Loading training data from {self.data_file}")
        df = pd.read_csv(self.data_file)
        logger.info(f"Loaded {len(df)} records")
        
        # Apply common feature engineering (handles both raw and pre-processed data)
        featured_df = engineer_features(df)
        
        # Prepare for training using common logic
        X, y = prepare_training_data(featured_df)
        
        return X, y

# conditionally import the correct data source
if os.getenv("DATA_SOURCE") == "bigquery":
    DataSource = BigQueryDataSource
else:
    DataSource = CSVDataSource