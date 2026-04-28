import pandas as pd
import os
import webbrowser
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.utils import load_config
from src.logger import get_logger



def detect_data_drift():
    config = load_config()
    logger = get_logger(config['logging']['log_file'])
    
    logger.info("Starting Data Drift Detection...")

    reference_data_path = config['data']['processed_path'] 
    current_data_path = config['logging']['prediction_csv_path']
    report_path = config['logging']['report_path']

   
    if not os.path.exists(current_data_path):
        logger.warning(f"No production data found at {current_data_path}. Skipping drift detection.")
        return

    try:
        logger.info("Loading Reference and Current datasets...")
        reference_df = pd.read_csv(reference_data_path)
        current_df = pd.read_csv(current_data_path)

        columns_to_drop = ['timestamp', 'predicted_charge']
        for col in columns_to_drop:
            if col in current_df.columns:
                current_df = current_df.drop(columns=[col])
        
        
        target_col = config['data']['target_column']
        if target_col in reference_df.columns:
            reference_df = reference_df.drop(columns=[target_col])


        logger.info("Running Evidently AI Data Drift Report...")

        drift_report = Report(metrics=[DataDriftPreset(), DataSummaryPreset()])
        
        eval = drift_report.run(reference_data=reference_df, current_data=current_df)

       
        eval.save_html(report_path)
        logger.info(f"✅ Data Drift Report generated successfully at: {report_path}")
        
        webbrowser.open(f"file://{os.path.abspath(report_path)}")

    except Exception as e:
        logger.exception("Failed to generate Data Drift Report")

if __name__ == "__main__":
    detect_data_drift()
