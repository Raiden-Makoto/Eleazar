import os
import pickle
import warnings
import mlx.core as mx # type: ignore
from mlx_graphs.data import HeteroGraphData # type: ignore

import numpy as np # type: ignore
from tqdm import tqdm # type: ignore

warnings.filterwarnings("ignore")
from ..utilities import *

class DataLoader:
    def __init__(self, data_dir: str='.'):
        if not os.path.exists(data_dir):
            os.mkdir(data_dir)
        self.data_dir = data_dir
        data_download_wrapper(
            'https://dataverse.harvard.edu/api/access/datafile/7144484',
            os.path.join(self.data_folder, 'kg.csv')
        )
        data_download_wrapper(
            'https://dataverse.harvard.edu/api/access/datafile/7144482',
            os.path.join(self.data_folder, 'node.csv')
        )
        data_download_wrapper(
            'https://dataverse.harvard.edu/api/access/datafile/7144483',
            os.path.join(self.data_folder, 'edges.csv')
        )

    def prepare_splits(self):
        split = 'complex_disease',
                     disease_eval_idx = None,
                     seed = 42,
                     no_kg = False,
                     test_size = 0.05,
                     mask_ratio = 0.1, 
                     one_hop = False