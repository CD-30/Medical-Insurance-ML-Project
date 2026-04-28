import pandas as pd
import os
import yaml
from src.utils import load_config
from src.logger import get_logger
from src.data_load import data_load
import io


def data_validation():
    config = load_config()
    logger = get_logger(config['logging']['log_file'])

    processed_path = config['data']['processed_path']

    try:
        df = data_load()
    except Exception as e:
        logger.error(f'Failed to read processed data: {e}')
        raise
    
    logger.info('Starting Data Validation...')

    # Basic dataset overview
    logger.info(f'Dataset shape: {df.shape}')
    logger.info(f'10 Sample rows: \n{df.sample(10)}')

    buffer = io.StringIO()
    df.info(buf=buffer)
    logger.info('DataFrame info: \n' + buffer.getvalue())

    # Check if empty
    if df.empty:
        logger.error('insurance dataset is empty')
        raise ValueError('insurance dataset is empty')

    # Check missing values
    missing_no = df.isnull().sum()
    if missing_no.any():
        logger.warning(f'Missing values detected \n Number of missing values per column: \n{missing_no}')
    else:
        logger.info('No missing values found')

    missing_percent = df.isnull().mean()*100
    if missing_percent.any():
        logger.warning(f'Missing values detected \n Percentage of missing values per column: \n{missing_percent}')
    else:
        logger.info('No missing values found')


    # Check data types
    logger.info(f'Data types: \n{df.dtypes}')

    # Check duplicate values
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        logger.warning(f'Duplicate rows found: \n{duplicate_count} rows')
    else:
        logger.info('No duplicate rows found')


    logger.info('Data validation completed successfully')
    return df


if __name__ == '__main__':
    data_validation()

