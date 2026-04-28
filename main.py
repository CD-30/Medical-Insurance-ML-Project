import sys
from src.logger import get_logger
from src.utils import load_config
from src.data_ingestion import data_ingestion
from src.data_validation import data_validation
from src.train import train_model


def run_pipeline():
    config = load_config()
    logger = get_logger(config['logging']['log_file'])

    logger.info('STARTING END-TO-END ML PIPELINE...')


    try:
        logger.info('STEP 01: RUNNING DATA INGESTION...')
        data_ingestion()

        logger.info('STEP 02: RUNNING DATA VALIDATION...')
        data_validation()

        logger.info('STEP 03: RUNNING MODEL TRAINING...')
        train_model()

        logger.info('PIPELINE COMPLETED SUCCESSFULLY!')

    except Exception as e:
        logger.critical(f'PIPELINE FAILED: {str(e)}', exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    run_pipeline()
