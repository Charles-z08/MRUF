"""
Testing script for MRUF
"""
from run import MRUF_run

MRUF_run(model_name='mruf', dataset_name='mosi', is_tune=False, seeds=[1111], model_save_dir="./pt",
         res_save_dir="./result", log_dir="./log", mode='test', is_distill=False)
