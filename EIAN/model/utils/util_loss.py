import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from copy import deepcopy
from transformer.Models import get_non_pad_mask


def softplus(x, beta):
    # hard thresholding at 20
    temp = beta * x
    temp[temp > 20] = 20
    return 1.0 / beta * torch.log(1 + torch.exp(temp))


def compute_event(event, non_pad_mask):
    """ 
    Log-likelihood of events. 
    """
    event += math.pow(10, -9)
    event.masked_fill_(~non_pad_mask.bool(), 1.0)  # log(1.0)=0 <=> mask
    result = torch.log(event)
    return result


class LabelSmoothingLoss(nn.Module):
    def __init__(self, label_smoothing, tgt_vocab_size, ignore_index=-100):
        assert 0.0 < label_smoothing <= 1.0
        super(LabelSmoothingLoss, self).__init__()

        self.eps = label_smoothing
        self.num_classes = tgt_vocab_size
        self.ignore_index = ignore_index

    def forward(self, output, target):
        non_pad_mask = target.ne(self.ignore_index).float()

        target[target.eq(self.ignore_index)] = 0
        one_hot = F.one_hot(target.to(torch.int64), num_classes=self.num_classes).float()
        one_hot = one_hot * (1 - self.eps) + (1 - one_hot) * self.eps / self.num_classes

        log_prb = F.log_softmax(output, dim=-1)
        loss = -(one_hot * log_prb).sum(dim=-1)
        loss = loss * non_pad_mask
        return loss


def compute_likelihood(model, dec_out, event_time, event_type):
    """ Likelihood of TPP (Given e_1,...e_L, compute likelihood from e_2)
    dec_out.shape = B,L,V,D
    B: batch size
    L: event sequence length
    V: num of event types (note: 0=PAD)
    D: dim of event embed
    """
    B, L, V, D = dec_out.size()
    device = dec_out.device
    div_constant = math.pow(10, -9)
    non_pad_mask = get_non_pad_mask(event_type).squeeze(2)  # B,L
    pred_num = non_pad_mask[:, 1:].sum()

    # record the actual event type at each timestamp
    type_mask = torch.zeros([*event_type.size(), model.num_types], device=device)  # B,L,V
    for i in range(model.num_types):
        type_mask[:, :, i] = (event_type == i + 1).bool().to(device)

    # compute the time interval between each event pair
    diff_time = (event_time[:, 1:] - event_time[:, :-1]) * non_pad_mask[:, 1:]  # B,L-1
    # temp_time = diff_time
    temp_time = deepcopy(diff_time)
    temp_time /= (event_time[:, :-1] + div_constant)  # NOTE: 是否除以当前时间 
    temp_time = temp_time[:,:,None].expand(-1,-1,model.num_types)  # B,L-1 => B,L-1,V

    # [1] Event Likelihood (log)
    ##  compute intensity values
    # discrete_intensities = model.likelihood_predictor(dec_out)[:, :-1, :].squeeze(-1)  # B,L-1,V  - Sepe
    discrete_intensities = model.likelihood_predictor(dec_out.view(B,L,-1))[:, :-1, :]  # B,L-1,V  - Mixed
    continous_intensities = softplus(discrete_intensities + model.alpha * temp_time, model.beta)
    ##  only consider the intensity of the event that actually occurred
    continous_intensities_type_mask = torch.sum(continous_intensities * type_mask[:, 1:, :], dim=2)  # B,L-1,V => B,L-1
    ##  ignore padding events 
    event_likelihood = compute_event(continous_intensities_type_mask, non_pad_mask[:, 1:])  # B,L-1
    ##  summarize the event intensities of each batch
    event_likelihood = torch.sum(event_likelihood, dim=1)  # B,L-1 => B

    # [2] Non-Event Likelihood (integral)
    non_event_likelihood = compute_likelihood_integral_MC(model, dec_out, event_time, non_pad_mask)
    non_event_likelihood = torch.sum(non_event_likelihood, dim=1)

    # [3] Negative Log Likelihood
    neg_log_likelihood = -torch.sum(event_likelihood - non_event_likelihood)

    # Additional: mean log likelihood
    mll = ((-1) * neg_log_likelihood) / pred_num

    # Additional: next event prediction via intensity values
    # acc = compute_acc_via_intensity(continous_intensities, event_type)
    acc = None

    return neg_log_likelihood, mll, acc, pred_num


def compute_likelihood_integral_MC(model, dec_out, event_time, non_pad_mask, num_samples=100):
    """ 
    Log-likelihood of non-events, using Monte Carlo integration.
    :num_samples: default value = 100
    """
    B, L, V, D = dec_out.size()
    device = dec_out.device
    div_constant = math.pow(10, -9)

    diff_time = (event_time[:, 1:] - event_time[:, :-1]) * non_pad_mask[:, 1:]  # B,L-1
    temp_time = diff_time.unsqueeze(2) * torch.rand([*diff_time.size(), num_samples], device=device)  # B,L-1,S
    temp_time /= (event_time[:, :-1] + div_constant).unsqueeze(2)  # B,L-1,S

    # compute intensity values
    # - lambda = softplus[(history + base) + 'current']
    # discrete_intensities = model.likelihood_predictor(dec_out)[:, :-1, :]  # B,L-1,V,1
    discrete_intensities = model.likelihood_predictor(dec_out.view(B,L,-1))[:, :-1, :].unsqueeze(-1)  # B,L-1,V,1  - Mixed
    temp_time = temp_time.unsqueeze(2).expand(-1,-1,V,-1)  # B,L-1,V,S
    alpha_time_dots = model.alpha * temp_time.permute(0,1,3,2)  # B,L-1,S,V
    alpha_time_dots = alpha_time_dots.permute(0,1,3,2)  # B,L-1,V,S
    softplus_param = discrete_intensities + alpha_time_dots  # B,L-1,V,S
    softplus_param = softplus_param.permute(0,1,3,2)  # B,L-1,S,V
    continous_intensities = softplus(softplus_param, model.beta)  # B,L-1,S,V
    continous_intensities = continous_intensities.permute(0,1,3,2)  # B,L-1,V,S

    # compute the average intensities of each event types at each timestamp (100 samples)
    continous_intensities_MC = torch.sum(continous_intensities, dim=3) / num_samples  # B,L-1,V

    # summarize the intensities of all event types at each timestamp
    continous_intensities_MC_sum = torch.sum(continous_intensities_MC, dim=2)  # B,L-1
    
    # integral = f_mean * time_interval
    non_event_likelihood = continous_intensities_MC_sum * diff_time  # B,L-1

    return non_event_likelihood


def compute_time_loss(model, dec_out, event_time):
    """
    predict the timestamp of the next event based on historical events's hidden states
    """
    B, L, V, D = dec_out.size()
    non_pad_mask = event_time[:, 1:].ne(0).float()
    pred_num = non_pad_mask.sum()

    truth = event_time[:, 1:] - event_time[:, :-1]  # B,L-1

    # [1] Seperated
    # prediction_tmp = model.time_predictor(dec_out)[:, :-1, :].squeeze(-1)  # B,L-1,V
    # prediction = torch.min(prediction_tmp, dim=-1)[0]
    # [2] Mixed
    prediction_tmp = model.time_predictor(dec_out.view(B,L,-1))[:, :-1, :].squeeze(-1)  # B,L-1,V
    prediction = torch.min(prediction_tmp, dim=-1)[0]
    
    diff = prediction - truth
    diff *= non_pad_mask

    # MSE = SE / Pred_Num
    # RMSE = sqrt(MSE)
    se = torch.sum(diff * diff)
    mse = se / pred_num
    rmse = torch.sqrt(mse)
    return se, mse, rmse, pred_num


def compute_type_loss(model, loss_func, dec_out, event_type):
    """
    predict the type of the next event based on historical events's hidden states
    note: 0-PAD
    note: use h_t0, ..., h_tj to predict type_tj+1
    """
    B, L, V, D = dec_out.size()
    non_pad_mask = get_non_pad_mask(event_type).squeeze(2)
    pred_num = non_pad_mask[:, 1:].sum()

    truth = event_type[:, 1:] - 1  # B,L-1

    # [1] Seperated
    # prediction = model.type_predictor(dec_out)[:, :-1, :].squeeze(-1)  # B,L-1,V
    # [2] Mixed
    prediction_tmp = model.type_predictor(dec_out.view(B,L,-1))[:, :-1, :].squeeze(-1)  # B,L-1,V
    prediction = prediction_tmp

    # compute cross entropy loss
    if isinstance(loss_func, LabelSmoothingLoss):
        loss = loss_func(prediction, truth)  # B,L-1
    else:
        raise NotImplementedError
    
    loss = torch.sum(loss)
    prediction_type = torch.max(prediction, dim=-1)[1]
    correct_num = torch.sum((prediction_type == truth) * non_pad_mask[:, 1:])
    acc = correct_num / pred_num  # note: pad should not be predicted
    return loss, acc, pred_num
