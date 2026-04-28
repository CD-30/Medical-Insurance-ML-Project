import pandas as pd
import os
import yaml
from src.utils import load_config
from src.logger import get_logger


def data_load():
    config = load_config()
    logger = get_logger(config['logging']['log_file'])

    processed_path = config['data']['processed_path']

    logger.info('Starting Data Loading...')

    df = pd.read_csv(processed_path)
    
    if df.empty:
        logger.error('insurance dataset is empty')
        raise ValueError('insurance dataset is empty')

    logger.info('Data Loading Completed Successfully')
    return df


if __name__ == '__main__':
    data_load()
