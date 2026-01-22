import pandas as pd
import numpy as np
import os
import torch
import random
from copy import deepcopy


def load_true_graph(dataset, file='data.npz'):
    if dataset == 'amazon':
        true_graph = np.random.randint(2, size=(16, 16))
    elif dataset == 'retweet':
        true_graph = np.random.randint(2, size=(3, 3))
    elif dataset == 'taxi':
        true_graph = np.random.randint(2, size=(10, 10))
    elif dataset == 'taobao':
        true_graph = np.random.randint(2, size=(17, 17))
    elif dataset == 'so_v2':
        true_graph = np.random.randint(2, size=(22, 22))
    elif dataset == 'iptv':
        true_graph = np.random.randint(2, size=(16, 16))
    elif dataset == 'mimic_II':
        true_graph = np.random.randint(2, size=(75, 75))

    elif dataset == 'mhp_gen_n20':
        path = './datasets/mhp_gen/data/node20/1000/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))
    elif dataset == 'mhp_gen_n40':
        path = './datasets/mhp_gen/data/node40/1000/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))
    elif dataset == 'mhp_gen_n50':
        path = './datasets/mhp_gen/data/node50/1000/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))
    elif dataset == 'mhp_gen_n60':
        path = './datasets/mhp_gen/data/node60/1000/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))
    elif dataset == 'mhp_gen_n80':
        path = './datasets/mhp_gen/data/node80/1000/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))
    elif dataset == 'mhp_gen_n100':
        path = './datasets/mhp_gen/data/node100/1000/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))

    elif dataset == 'diabetes_xh_my':
        path = '/home/newsgrid/zhuhua/EIAN/datasets/diabetes_xh_my/data/'
        true_graph = np.load(os.path.join(path, "true_graph.npy"))
        
    return (true_graph>0)

        