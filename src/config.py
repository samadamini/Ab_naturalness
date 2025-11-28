import random
from typing import Dict

import numpy as np
import torch
from transformers import set_seed

def set_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class Config:
    target_dict: dict[str, str] = {"PSR": "PSR_Score", "HIC": "HIC.retention.time", "ACSINS": "Delta"}
    DATA_PATH_psr: str = "data_developablity.csv"
    DATA_PATH_hic: str = "HIC_data_V1.csv"
    DATA_PATH_acsins: str = "CSINS_data_V1.csv"
    DATA_PATH: dict[str, str] = {"PSR": DATA_PATH_psr, "HIC": DATA_PATH_hic, "ACSINS": DATA_PATH_acsins}
    THRESHOLD_psr = 0.33
    THRESHOLD_hic = 10.5
    THRESHOLD_acsins = 5.0
    BATCH_SIZE = 16
    TASK_TYPE = "classification"
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
