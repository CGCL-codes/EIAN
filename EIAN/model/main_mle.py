import os
import tqdm
import numpy as np
import argparse
import torch
import pickle

from os.path import join as opj
from os.path import dirname as opd
from omegaconf import OmegaConf
from torch import nn
from datetime import datetime

from utils.util_logger import MyLogger
from utils.util_dataset import load_true_graph
from utils.util_misc import reproduc, eval_graph
# from transformer.Models import *  # EIAN_V1
from transformer_rope.Models import *  # EIAN_V2
from utils.util_loss import *
from utils.util_os import count_subdirectories

from preprocess.Dataset import get_dataloader

# Checkpoint Dir
checkpoint_dir = './checkpoints_rope_mle_sepe/'


def prepare_dataloader(opt):
    """ Load data and prepare dataloader. """

    def load_data(name, dict_name):
        with open(name, 'rb') as f:
            data = pickle.load(f, encoding='latin-1')
            num_types = data['dim_process']
            data = data[dict_name]
            return data, int(num_types)

    print('[Info] Loading train data...')
    train_data, num_types = load_data(opt.dataset.path + 'train.pkl', 'train')
    print('[Info] Loading dev data...')
    dev_data, _ = load_data(opt.dataset.path  + 'dev.pkl', 'dev')
    print('[Info] Loading test data...')
    test_data, _ = load_data(opt.dataset.path  + 'test.pkl', 'test')

    trainloader = get_dataloader(train_data, opt.model.batch_size, shuffle=True)
    devloader = get_dataloader(dev_data, opt.model.batch_size, shuffle=False)
    testloader = get_dataloader(test_data, opt.model.batch_size, shuffle=False)

    prior_cm = load_true_graph(opt.dataset.name)
    return trainloader, devloader, testloader, num_types, prior_cm


def save_checkpoint(save_dir, dataset, model):
    """ save a model and its descriptions """
    now = datetime.now()

    model_name = 'Model_' + now.strftime("%Y%m%d") + ".pth"
    model_path = os.path.join(save_dir, dataset, model_name)
    if not os.path.exists(os.path.join(save_dir, dataset)):
        os.makedirs(os.path.join(save_dir, dataset))
    torch.save(model.state_dict(), model_path)
    print('update and save the best model !!')


def load_checkpoint(save_dir, dataset):
    now = datetime.now()

    model_name = 'Model_' + now.strftime("%Y%m%d") + ".pth"
    model_path = os.path.join(save_dir, dataset, model_name)
    model = torch.load(model_path)
    print('Loading the best model !!')
    return model


def plot_heatmap(matrix, figsize=(10, 9), tick_font_size=10, colorbar_font_size=10, figname='heatmap'):
    """
    Drawing the heatmap for a cross-attention map.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import FormatStrFormatter

    plt.figure(figsize=figsize)
    sns.heatmap(matrix, annot=False, cmap='OrRd', xticklabels=list(range(1, matrix.shape[0]+1)), yticklabels=list(range(1, matrix.shape[0]+1)))

    plt.xticks(fontsize=tick_font_size)
    plt.yticks(fontsize=tick_font_size)
    cbar = plt.gca().collections[0].colorbar
    cbar.ax.tick_params(labelsize=colorbar_font_size)

    # colorbar
    cbar = plt.gca().collections[0].colorbar
    cbar.ax.tick_params(labelsize=colorbar_font_size)

    plt.tight_layout()
    plt.show()
    plt.savefig('./figs/'+'Map_'+figname+'.png')


class EIAN(object):
    def __init__(self, dataset, num_types, prior_cm, args, log, device="cuda"):
        self.log: MyLogger = log
        self.args = args
        self.device = device
        self.epochs = self.args.total_epoch
        self.num_types = num_types
        self.dataset = dataset
        
        self.pred_model = Transformer(
            d_model=self.args.data_pred.d_model,
            d_inner=self.args.data_pred.d_inner_hid,
            n_layers=self.args.data_pred.n_layers,
            n_head=self.args.data_pred.n_head,
            d_k=self.args.data_pred.d_k,
            d_v=self.args.data_pred.d_v,
            dropout=self.args.data_pred.dropout,
            n_query=self.args.data_pred.n_query,
            mlp_hid_dim=self.args.data_pred.mlp.hid_dim,
            mlp_n_layer=self.args.data_pred.mlp.n_layer,
            num_types=num_types,
            num_topos=None
        ).to(self.device)

        self.pred_optimizer = torch.optim.Adam(self.pred_model.parameters(),
                                                    lr=self.args.data_pred.lr_data_start,
                                                    weight_decay=self.args.data_pred.weight_decay)
        
        if self.args.data_pred.smooth > 0:
            self.type_pred_loss_func = LabelSmoothingLoss(self.args.data_pred.smooth, num_types, ignore_index=-1)
        else:
            self.type_pred_loss_func = nn.CrossEntropyLoss(ignore_index=-1, reduction='none')
        
        gamma = (self.args.data_pred.lr_data_end / self.args.data_pred.lr_data_start) ** (1 / self.epochs)
        self.data_pred_scheduler = torch.optim.lr_scheduler.StepLR(self.pred_optimizer, step_size=1, gamma=gamma)

        # Attn Map
        self.attn_map = torch.zeros(num_types+1, num_types, device=device)
        

    def latent_data_pred(self, event_type, event_time, training=True):        
        if training:
            self.pred_model.train()
        else:
            self.pred_model.eval()
        self.pred_optimizer.zero_grad()
            
        # dec_out, attn_map = self.pred_model(self.num_types, event_type, event_time, None), None  #  EIAN_V1
        dec_out, attn_map = self.pred_model(self.num_types, event_type, event_time, None)  #  EIAN_V2
        # import pdb;pdb.set_trace()
        # negative log-likelihood
        neg_log_likelihood, mll, acc_via_intensity, pred_num = compute_likelihood(self.pred_model, dec_out, event_time, event_type)
        # neg_log_likelihood, mll, acc_via_intensity = 0, 0, 0
        
        # time prediction
        # time_loss, mse, rmse, pred_num = compute_time_loss(self.pred_model, dec_out, event_time)
        time_loss, mse, rmse = 0, 0, 0
        
        # type prediction
        # type_loss, acc, pred_num = compute_type_loss(self.pred_model, self.type_pred_loss_func, dec_out, event_type)
        type_loss, acc = 0, 0
        
        # Loss function
        # loss = neg_log_likelihood + type_loss + time_loss
        loss = neg_log_likelihood
        
        # Optimization
        if training:
            loss.backward()
            self.pred_optimizer.step()
        
        acc = acc_via_intensity
        return neg_log_likelihood, type_loss, time_loss, loss, mll, acc, rmse, pred_num, attn_map


    def train(self, train_data, val_data, test_data):
        latent_pred_step = 0
        pbar = tqdm.tqdm(total=self.epochs)
        ## val
        best_val_acc = 0
        best_val_acc_epoch = 0
        best_val_rmse = 999
        best_val_rmse_epoch = 0
        best_val_mll = -999
        best_val_mll_epoch = 0
        ## test
        best_test_acc = 0
        best_test_acc_epoch = 0
        best_test_rmse = 999
        best_test_rmse_epoch = 0
        best_test_mll = -999
        best_test_mll_epoch = 0
        ## val_test
        test_acc_at_best_val = 0
        test_rmse_at_best_val = 999999
        test_mll_at_best_val = 0
        
        for epoch_i in range(self.epochs):
            # *** Train
            print('Start Model Training: ')
            count = 0  # batch idx
            self.attn_map = self.attn_map * 0 
            for batch in train_data:
                """ prepare data """
                event_time, time_gap, event_type = map(lambda x: x.to(self.device), batch)
                """ conduct prediction """
                latent_pred_step += self.args.batch_size
                pred_loss_neg_log_likelihood, pred_loss_type, pred_loss_time, data_pred_loss, pred_mll, pred_acc, pred_rmse, _, _ = \
                    self.latent_data_pred(event_type, event_time, training=True)
                self.log.log_metrics({"latent_data_pred/neg_log_likelihood": pred_loss_neg_log_likelihood,
                    "latent_data_pred/type_loss": pred_loss_type,
                    "latent_data_pred/time_loss": pred_loss_time,
                    "latent_data_pred/data_pred_loss": data_pred_loss,
                    "latent_data_pred/pred_acc": pred_acc}, latent_pred_step)
                pbar.set_postfix_str(f"S1 id={count} loss={data_pred_loss.item():.2f}, spr=IDLE, mll={pred_mll:.4f}, acc={pred_acc:.4f}, rmse={pred_rmse:.4f}")
                count += 1
                torch.cuda.empty_cache()  # release gpu cache (for large datasets)

            """ lr schedule """
            current_data_pred_lr = self.pred_optimizer.param_groups[0]['lr']
            self.log.log_metrics({"latent_data_pred/lr": current_data_pred_lr}, latent_pred_step)
            self.data_pred_scheduler.step()
            
            # *** Validation
            print('Start Val: ')
            with torch.no_grad():
                count = 0
                val_acc_list = []
                val_rmse_list = []
                val_mll_list = []
                val_pred_num_list = []
                update_best_val_score = False
                for batch in val_data:
                    """ prepare data """
                    event_time, time_gap, event_type = map(lambda x: x.to(self.device), batch)
                    """ conduct prediction """
                    latent_pred_step += self.args.batch_size
                    pred_loss_neg_log_likelihood, pred_loss_type, pred_loss_time, data_pred_loss, pred_mll, pred_acc, pred_rmse, pred_num, _ = \
                        self.latent_data_pred(event_type, event_time, training=False)
                    pbar.set_postfix_str(f"Val id={count} loss={data_pred_loss.item():.2f}, spr=IDLE, mll={pred_mll:.4f}, acc={pred_acc:.4f}, rmse={pred_rmse:.4f}")
                    val_acc_list.append(pred_acc)
                    val_rmse_list.append(pred_rmse)
                    val_mll_list.append(pred_mll)
                    val_pred_num_list.append(pred_num)
                    count += 1
                ## ACC
                cur_val_acc_sum = 0
                for k in range(len(val_acc_list)):
                    cur_val_acc_sum += val_acc_list[k] * val_pred_num_list[k]
                cur_val_acc_mean = cur_val_acc_sum / sum(val_pred_num_list)
                if cur_val_acc_mean > best_val_acc:
                    best_val_acc = cur_val_acc_mean
                    best_val_acc_epoch = epoch_i
                    # update_best_val_score = True
                ## RMSE
                cur_val_se_sum = 0
                for k in range(len(val_rmse_list)):
                    cur_val_se_sum += val_rmse_list[k]**2 * val_pred_num_list[k]
                cur_val_rmse = torch.sqrt(cur_val_se_sum / sum(val_pred_num_list))
                if cur_val_rmse < best_val_rmse:
                    best_val_rmse = cur_val_rmse
                    best_val_rmse_epoch = epoch_i
                    # update_best_val_score = True
                ## MLL
                cur_val_ll_sum = 0
                for k in range(len(val_mll_list)):
                    cur_val_ll_sum += val_mll_list[k] * val_pred_num_list[k]
                cur_val_mll = cur_val_ll_sum / sum(val_pred_num_list)
                if cur_val_mll > best_val_mll:
                    best_val_mll = cur_val_mll
                    best_val_mll_epoch = epoch_i
                    update_best_val_score = True
                print('cur_val_metrics: acc={:.6f}, rmse={:.6f}, mll={:.6f}'.format(cur_val_acc_mean, cur_val_rmse, cur_val_mll))
                print('best_val_acc={:.6f}, from epoch-{}'.format(best_val_acc, best_val_acc_epoch))
                print('best_val_rmse={:.6f}, epoch-{}'.format(best_val_rmse, best_val_rmse_epoch))
                print('best_val_mll={:.6f}, epoch-{}'.format(best_val_mll, best_val_mll_epoch))

            # *** Test
            print('Start Test: ')
            with torch.no_grad():
                count = 0
                test_acc_list = []
                test_rmse_list = []
                test_mll_list = []
                test_pred_num_list = []
                for batch in test_data:
                    """ prepare data """
                    event_time, time_gap, event_type = map(lambda x: x.to(self.device), batch)
                    """ conduct prediction """
                    latent_pred_step += self.args.batch_size
                    pred_loss_neg_log_likelihood, pred_loss_type, pred_loss_time, data_pred_loss, pred_mll, pred_acc, pred_rmse, pred_num, _ = \
                        self.latent_data_pred(event_type, event_time, training=False)
                    pbar.set_postfix_str(f"Test id={count} loss={data_pred_loss.item():.2f}, spr=IDLE, mll={pred_mll:.4f}, acc={pred_acc:.4f}, rmse={pred_rmse:.4f}")
                    test_acc_list.append(pred_acc)
                    test_rmse_list.append(pred_rmse)
                    test_mll_list.append(pred_mll)
                    test_pred_num_list.append(pred_num)
                    count += 1
                ## ACC
                cur_test_acc_sum = 0
                for k in range(len(test_acc_list)):
                    cur_test_acc_sum += test_acc_list[k] * test_pred_num_list[k]
                cur_test_acc_mean = cur_test_acc_sum / sum(test_pred_num_list)
                if cur_test_acc_mean > best_test_acc:
                    best_test_acc = cur_test_acc_mean
                    best_test_acc_epoch = epoch_i
                ## RMSE
                cur_test_se_sum = 0
                for k in range(len(test_rmse_list)):
                    cur_test_se_sum += test_rmse_list[k]**2 * test_pred_num_list[k]
                cur_test_rmse = torch.sqrt(cur_test_se_sum / sum(test_pred_num_list))
                if cur_test_rmse < best_test_rmse:
                    best_test_rmse = cur_test_rmse
                    best_test_rmse_epoch = epoch_i
                ## MLL
                cur_test_ll_sum = 0
                for k in range(len(test_mll_list)):
                    cur_test_ll_sum += test_mll_list[k] * test_pred_num_list[k]
                cur_test_mll = cur_test_ll_sum / sum(test_pred_num_list)
                if cur_test_mll > best_test_mll:
                    best_test_mll = cur_test_mll
                    best_test_mll_epoch = epoch_i
                print('cur_test_metrics: acc={:.6f}, rmse={:.6f}, mll={:.6f}'.format(cur_test_acc_mean, cur_test_rmse, cur_test_mll))
                print('best_test_acc={:.6f}, from epoch-{}'.format(best_test_acc, best_test_acc_epoch))
                print('best_test_rmse={:.6f}, epoch-{}'.format(best_test_rmse, best_test_rmse_epoch))
                print('best_test_mll={:.6f}, epoch-{}'.format(best_test_mll, best_test_mll_epoch))

                ## update the corresponding test score once achieving better val score
                if update_best_val_score:
                    test_acc_at_best_val = cur_test_acc_mean
                    test_rmse_at_best_val = cur_test_rmse
                    test_mll_at_best_val = cur_test_mll
                    # save the best model on val data up to now
                    save_checkpoint(checkpoint_dir, self.dataset, self.pred_model)
                print('test_metrics_at_best_val: acc={:.6f}, rmse={:.6f}, mll={:.6f}'.format(test_acc_at_best_val, test_rmse_at_best_val, test_mll_at_best_val))

            """ release gpu memory """
            del event_time
            del event_type
            del time_gap

            ### Update Tqdm 
            pbar.update(1)
            print('*'*90)


    def eval(self, train_data, val_data, test_data):
        latent_pred_step = 0
        pbar = tqdm.tqdm(total=1)
        
        # *** Train
        print('Start Model Training: ')
        count = 0  # batch idx

        # *** Test
        print('Start Test: ')
        with torch.no_grad():
            count = 0
            test_acc_list = []
            test_rmse_list = []
            test_mll_list = []
            test_pred_num_list = []
            sum_attn_map = torch.zeros(self.num_types, self.num_types, device=self.device)  # [row,col] denotes col -> row
            target_type_count = torch.zeros(self.num_types).to(self.device)
            source_type_count = torch.zeros(self.num_types).to(self.device)
            target_source_mat = torch.zeros(self.num_types, self.num_types).to(self.device)  # [row,col] denotes the count of 'col,...,row'
            for cur_data in [val_data, test_data]:
                for batch in cur_data:
                    """ prepare data """
                    event_time, time_gap, event_type = map(lambda x: x.to(self.device), batch)
                    """ conduct prediction """
                    latent_pred_step += self.args.batch_size
                    pred_loss_neg_log_likelihood, pred_loss_type, pred_loss_time, data_pred_loss, pred_mll, pred_acc, pred_rmse, pred_num, attn_map = \
                        self.latent_data_pred(event_type, event_time, training=False)
                    pbar.set_postfix_str(f"Test id={count} loss={data_pred_loss.item():.2f}, spr=IDLE, mll={pred_mll:.4f}, acc={pred_acc:.4f}, rmse={pred_rmse:.4f}")
                    test_acc_list.append(pred_acc)
                    test_rmse_list.append(pred_rmse)
                    test_mll_list.append(pred_mll)
                    test_pred_num_list.append(pred_num)
                    count += 1
                    """ cumulate attention score """
                    batch_size = event_type.shape[0]
                    max_seq_len = event_type.shape[1]
                    event_type_marks = torch.nn.functional.one_hot(event_type, num_classes=(self.num_types+1)).to('cuda')  # B,L,V+1
                    event_type_marks = event_type_marks.to(torch.float32)  # B,L,V+1
                    for target_event_idx in range(1, max_seq_len):
                        for batch_idx in range(batch_size):
                            target_event_type = event_type[batch_idx][target_event_idx] - 1
                            if target_event_type == -1: # PAD
                                continue
                            ##
                            history_len = target_event_idx
                            history_event_type_marks = event_type_marks[batch_idx,:history_len] # [history_len, V+1]
                            history_event_type_marks = history_event_type_marks.transpose(0,1) # [V+1, history_len]
                            ##
                            target_event_depend_scores = attn_map[history_len-1][batch_idx][:,target_event_type].unsqueeze(-1)  # [history_len, 1], history_len==target_event_idx
                            history_to_target_type_scores = history_event_type_marks @ target_event_depend_scores  # [V+1,1]
                            history_to_target_type_scores = history_to_target_type_scores[1:]  # ignore PAD
                            ##
                            source_type_count[event_type[batch_idx][target_event_idx-1]-1] += 1
                            target_type_count[target_event_type] += 1
                            target_source_mat[target_event_type] += torch.sum(history_event_type_marks, dim=(-1))[1:]
                            # target_source_mat[target_event_type] += (torch.sum(history_event_type_marks, dim=(-1))[1:]) > 0
                            sum_attn_map[target_event_type] += history_to_target_type_scores.squeeze(-1)

            ## ACC
            cur_test_acc_sum = 0
            for k in range(len(test_acc_list)):
                cur_test_acc_sum += test_acc_list[k] * test_pred_num_list[k]
            cur_test_acc_mean = cur_test_acc_sum / sum(test_pred_num_list)
            ## RMSE
            cur_test_se_sum = 0
            for k in range(len(test_rmse_list)):
                cur_test_se_sum += test_rmse_list[k]**2 * test_pred_num_list[k]
            cur_test_rmse = torch.sqrt(cur_test_se_sum / sum(test_pred_num_list))
            ## MLL
            cur_test_ll_sum = 0
            for k in range(len(test_mll_list)):
                cur_test_ll_sum += test_mll_list[k] * test_pred_num_list[k]
            cur_test_mll = cur_test_ll_sum / sum(test_pred_num_list)
            print('cur_test_metrics: acc={:.6f}, rmse={:.6f}, mll={:.6f}'.format(cur_test_acc_mean, cur_test_rmse, cur_test_mll))
            ## Attention Map
            ## - Qualitative Analysis
            plot_heatmap(np.log(sum_attn_map.cpu().numpy() + 1), figsize=(11,9), tick_font_size=6.6, colorbar_font_size=6.6, figname=self.dataset+'_lognorm')
            avg_attn_map = sum_attn_map / (source_type_count.unsqueeze(0) + 1e-9)
            plot_heatmap(avg_attn_map.cpu().numpy(), figsize=(11,9), tick_font_size=6.6, colorbar_font_size=6.6, figname=self.dataset+'_source_norm')
            avg_attn_map = sum_attn_map / (target_type_count.unsqueeze(1) + 1e-9)
            plot_heatmap(avg_attn_map.cpu().numpy(), figsize=(11,9), tick_font_size=6.6, colorbar_font_size=6.6, figname=self.dataset+'_target_norm')
            avg_attn_map = sum_attn_map / (target_source_mat + 1e-9)
            plot_heatmap(avg_attn_map.cpu().numpy(), figsize=(11,9), tick_font_size=6.6, colorbar_font_size=6.6, figname=self.dataset+'_target_source_norm')
            # print(torch.round(avg_attn_map * 100) / 100)
            ## - Quantitative Analysis
            # true_graph = np.load(os.path.join('./datasets/mhp_gen/data/node'+str(self.num_types)+'/1000/', 'true_graph.npy'))
            # plot_heatmap(true_graph, figsize=(11,9), tick_font_size=6.6, colorbar_font_size=6.6, figname=self.dataset+'_true_graph')
            # avg_attn_map = sum_attn_map / (source_type_count.unsqueeze(0) + 1e-9)
            # eval_graph(avg_attn_map.cpu().numpy(), true_graph, threshold=avg_attn_map.mean().item())
            print('plot finised')


def main(opt, device="cuda"):
    print('Seed=', opt.reproduc.seed)
    reproduc(**opt.reproduc)
    log_id = count_subdirectories(opt.dir_name) + 1
    opt.task_name += '_' + str(log_id)
    timestamp = datetime.now().strftime("_%Y_%m%d_%H%M%S_%f")
    opt.task_name += timestamp
    opt.task_name += opt.dataset.name
    proj_path = opj(opt.dir_name, opt.task_name)
    log = MyLogger(log_dir=proj_path, **opt.log)
    log.log_opt(opt)

    """ prepare dataloader """
    trainloader, devloader, testloader, num_types, prior_cm = prepare_dataloader(opt)
    
    # training
    model = EIAN(dataset=opt.dataset.name, num_types=num_types, prior_cm=prior_cm, args=opt.model, log=log, device=device)
    print(model.pred_model)
    model.train(trainloader, devloader, testloader)

    # evaluation
    # pred_model_state_dict = load_checkpoint(checkpoint_dir, dataset=opt.dataset.name)
    # model.pred_model.load_state_dict(pred_model_state_dict)
    # model.eval(trainloader, devloader, testloader)
    

if __name__ == "__main__":
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    
    parser = argparse.ArgumentParser(description='Batch Compress')
    parser.add_argument('-opt', type=str, default=opj(opd(__file__),
                        './configs/config_mimic_II.yaml'), help='yaml file path')
    parser.add_argument('-g', help='availabel gpu list', default='0', type=str)
    parser.add_argument('-debug', action='store_true')
    parser.add_argument('-log', action='store_true')
    parser.add_argument('-task', default='EIAN', type=str)
    args = parser.parse_args()
 
    if args.g == "mps":
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
        device = "mps"
    elif args.g == "cpu":
        device = "cpu"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.g
        device = "cuda"
        print('Use GPU:{}'.format(os.environ["CUDA_VISIBLE_DEVICES"]))

    # device = 'cpu'

    main(OmegaConf.load(args.opt), device=device)