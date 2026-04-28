import logging
import os
from datetime import datetime

def get_logger(log_file):
    os.makedirs(os.path.dirname(log_file), exist_ok= True)
    logging.basicConfig(
        filename= log_file,
        level= logging.DEBUG,
        format= "%(asctime)s - %(levelname)s - %(message)s"
    )

    # 6. MUTE THE "WATCHFILES" SPAM CREATED BY `fastapi dev`
    logging.getLogger("watchfiles").setLevel(logging.WARNING)
    logging.getLogger("watchfiles.main").setLevel(logging.WARNING)

    return logging.getLogger()


"""
The log levels (in order)
DEBUG
INFO
WARNING
ERROR
CRITICAL

Think of them as increasing seriousness.
"""
