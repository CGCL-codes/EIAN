import numpy as np
import itertools
import random
import numpy as np
import torch
import omegaconf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score


def reproduc(seed, benchmark=False, deterministic=True):
    """Make experiments reproducible
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = benchmark
    torch.backends.cudnn.deterministic = deterministic


def eval_graph(prob_mat, true_cm, threshold=0.5, drop_diag=False):
    causal_graph = prob_mat > threshold

    if drop_diag:
        np.fill_diagonal(prob_mat, 0)  # DAG: set the diagnal to be 0
        np.fill_diagonal(causal_graph, 0)  # DAG: set the diagnal to be 0
    
    edge_num = causal_graph.sum()
    
    if edge_num > 0:
        tp = np.sum(causal_graph * true_cm)
        tn = np.sum((1-causal_graph) * (1-true_cm))
        fp = np.sum(causal_graph * (1-true_cm))
        fn = np.sum((1-causal_graph) * true_cm)
        tpr = tp / (tp + fn)
        fpr = fp / (fp + tn)
        precision = tp / (tp + fp)
        recall = tp / (tp + fn)
        f1 = 2 * (precision * recall) / (precision + recall)
        gscore = max(0, (tp - fp)) / (tp + fn)
        auc = roc_auc_score(true_cm.reshape(-1) > threshold, causal_graph.reshape(-1))
        auc_prob = roc_auc_score(true_cm.reshape(-1) > threshold, prob_mat.reshape(-1))
    else:
        tp, fp, tpr, fpr, precision, f1, gscore, auc, auc_prob = 0, 0, 0, 0, 0, 0, 0, 0, 0

    print('F1={:.4f}, TPR={:.4f}, FPR={:.4f}, TP={}, FP={}, Precision={:.4f}, AUROC={:.4f}, AUROC_P={:.4f}'.format(f1, tpr, fpr, tp, fp, precision, auc, auc_prob))
    

def omegaconf2list(opt, prefix='', sep='.'):
    notation_list = []
    for k, v in opt.items():
        k = str(k)
        if isinstance(v, omegaconf.listconfig.ListConfig):
            notation_list.append("{}{}={}".format(prefix, k, v))
        elif isinstance(v, (float, str, int,)):
            notation_list.append("{}{}={}".format(prefix, k, v))
        elif v is None:
            notation_list.append("{}{}=~".format(prefix, k,))
        elif isinstance(v, omegaconf.dictconfig.DictConfig):
            nested_flat_list = omegaconf2list(v, prefix + k + sep, sep=sep)
            if nested_flat_list:
                notation_list.extend(nested_flat_list)
        else:
            raise NotImplementedError
    return notation_list


def omegaconf2dotlist(opt, prefix='',):
    return omegaconf2list(opt, prefix, sep='.')


def omegaconf2dict(opt, sep):
    notation_list = omegaconf2list(opt, sep=sep)
    dict = {notation.split('=', maxsplit=1)[0]: notation.split(
        '=', maxsplit=1)[1] for notation in notation_list}
    return dict


