import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_softmax_exp_qk(x, mask, dim=-1):
    maxes = torch.max(x, dim, keepdim=True)[0]
    x_exp = torch.exp(x-maxes)
    x_exp_mask = x_exp * (1-mask)  # mask
    x_exp_mask_sum = torch.sum(x_exp_mask, dim, keepdim=True)
    probs = x_exp_mask / (x_exp_mask_sum + 1e-9)
    return probs


class ScaledDotProductAttention(nn.Module):
    """ 
    Scaled Dot-Product Attention 
    """

    def __init__(self, temperature, attn_dropout=0.2):
        super().__init__()

        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
    
    
    def forward(self, q, k, v, mask_pad, mask_sub=None, mask_causal=None, decay_coef=None, event_num=None):
        """ Mask Q*K (Torch softmax + Fill-mask) """
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        
        if mask_causal is not None:
            mask = 1 - (1 - mask_pad) * (1 - mask_sub) * (1 - mask_causal)  # 1=mask
        else:
            mask = 1 - (1 - mask_pad) * (1 - mask_sub)  # 1=mask

        if mask is not None:
            attn = attn.masked_fill(mask.bool(), -1e9)

        attn = self.dropout(F.softmax(attn, dim=-1))
        
        output = torch.matmul(attn, v)

        return output, attn