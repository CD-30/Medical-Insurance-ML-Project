import pandas as pd
import os
import yaml
from src.utils import load_config
from src.logger import get_logger


def data_ingestion():
    config = load_config()
    logger = get_logger(config['logging']['log_file'])

    raw_path = config['data']['raw_path']
    processed_path = config['data']['processed_path']

    logger.info('Starting Data Ingestion')

    if os.path.exists(processed_path):
        logger.warning('Processed file already exists. Ingestion will be Skipped')
        return

    os.makedirs(os.path.dirname(processed_path), exist_ok= True)


    df = pd.read_csv(raw_path)
    if df.empty:
        raise ValueError('insurance dataset is empty')
    
    df.to_csv(processed_path, index= False)

    logger.info('Data Ingestion Completed Successfully')


if __name__ == '__main__':
    data_ingestion()
