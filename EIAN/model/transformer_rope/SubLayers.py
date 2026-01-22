import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer_rope.Constants as Constants
from transformer_rope.Modules import ScaledDotProductAttention
from typing import Tuple


import torch
import math

def rotary_position_embedding(q, k):
    """
    Rotary Position Embedding (RoPE) for queries and keys.
    
    Args:
        q: tensor for queries of shape (batch_size, num_heads, seq_len, dim)
        k: tensor for keys of shape (batch_size, num_heads, seq_len, dim)
        
    Returns:
        Rotated queries and keys
    """
    batch_size, num_heads, seq_len, dim = q.size()
    
    # Begin of sinusoidal_position_embedding content
    # position idx for each event
    position = torch.arange(seq_len, dtype=torch.float).unsqueeze(-1).to(q.device)  # L,1
    # theta value for each dim of Q
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim)).to(q.device) # V/2 # pow(10000,-2i/d)
    
    pos_emb = position * div_term  # L,V/2 ~ [0*]
    pos_emb = torch.stack([torch.sin(pos_emb), torch.cos(pos_emb)], dim=-1).flatten(-2, -1)  # L,V ~ [sin_0,cos_0,sin_1,cos_1,...]
    pos_emb = pos_emb.unsqueeze(0).unsqueeze(1)
    pos_emb = pos_emb.expand(batch_size, num_heads, -1, -1)
    # End of sinusoidal_position_embedding content

    # Extract and duplicate cosine and sine embeddings
    cos_emb = pos_emb[..., 1::2].repeat_interleave(2, dim=-1)  # B,H,L,V ~ [cos_0,cos_0,cos_1,cos_1,...]
    sin_emb = pos_emb[..., ::2].repeat_interleave(2, dim=-1)  # B,H,L,V ~ [sin_0,sin_0,sin_1,sin_1,...]

    # Create alternate versions of q and k
    q_alternate = torch.stack([-q[..., 1::2], q[..., ::2]], dim=-1).reshape(q.size())  # B,H,L,V ~ [-q1,q0,-q3,q2,...]
    k_alternate = torch.stack([-k[..., 1::2], k[..., ::2]], dim=-1).reshape(k.size())  # B,H,L,V ~ [-k1,k0,-k3,k2,...]

    # Rotate queries and keys
    q_rotated = q * cos_emb + q_alternate * sin_emb  # B,H,L,V
    k_rotated = k * cos_emb + k_alternate * sin_emb  # B,H,L,V

    return q_rotated, k_rotated


def rotary_timestamp_embedding(q, k, timestamps):
    """
    Rotary Position Embedding (RoPE) for queries and keys.
    
    Args:
        q: tensor for queries of shape (batch_size, num_heads, seq_len, dim)
        k: tensor for keys of shape (batch_size, num_heads, seq_len, dim)
        
    Returns:
        Rotated queries and keys
    """
    batch_size, num_heads, seq_len, dim = q.size()
    
    # Begin of sinusoidal_position_embedding content
    # timestamp values for each event
    # position = torch.arange(seq_len, dtype=torch.float).unsqueeze(-1).to(q.device)  # L,1
    position = timestamps.unsqueeze(-1)  # B,L,1
    # theta value for each dim of Q
    div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float) * -(math.log(10000.0) / dim)).to(q.device) # V/2 # pow(10000,-2i/d)
    
    pos_emb = position * div_term  # B,L,V/2
    pos_emb = torch.stack([torch.sin(pos_emb), torch.cos(pos_emb)], dim=-1).flatten(-2, -1)  # B,L,V ~ [sin_0,cos_0,sin_1,cos_1,...]
    # pos_emb = pos_emb.unsqueeze(0).unsqueeze(1)
    pos_emb = pos_emb.unsqueeze(1)
    pos_emb = pos_emb.expand(batch_size, num_heads, -1, -1)  # B,H,L,V
    # End of sinusoidal_position_embedding content

    # Extract and duplicate cosine and sine embeddings
    cos_emb = pos_emb[..., 1::2].repeat_interleave(2, dim=-1)  # B,H,L,V ~ [cos_0,cos_0,cos_1,cos_1,...]
    sin_emb = pos_emb[..., ::2].repeat_interleave(2, dim=-1)  # B,H,L,V ~ [sin_0,sin_0,sin_1,sin_1,...]

    # Create alternate versions of q and k
    q_alternate = torch.stack([-q[..., 1::2], q[..., ::2]], dim=-1).reshape(q.size())  # B,H,L,V ~ [-q1,q0,-q3,q2,...]
    k_alternate = torch.stack([-k[..., 1::2], k[..., ::2]], dim=-1).reshape(k.size())  # B,H,L,V ~ [-k1,k0,-k3,k2,...]

    # Rotate queries and keys
    q_rotated = q * cos_emb + q_alternate * sin_emb  # B,H,L,V
    k_rotated = k * cos_emb + k_alternate * sin_emb  # B,H,L,V

    return q_rotated, k_rotated



class MultiHeadAttention(nn.Module):
    """ 
    Multi-Head Attention module 
    """

    def __init__(self, n_head, d_model, d_k, d_v, dropout=0.1, normalize_before=True):
        super().__init__()

        self.normalize_before = normalize_before
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v

        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=False)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=False)
        nn.init.xavier_uniform_(self.w_qs.weight)
        nn.init.xavier_uniform_(self.w_ks.weight)
        nn.init.xavier_uniform_(self.w_vs.weight)

        self.fc = nn.Linear(d_v * n_head, d_model)
        nn.init.xavier_uniform_(self.fc.weight)

        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5, attn_dropout=dropout)

        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)


    def forward(self, q, k, v, mask_pad=None, mask_sub=None, mask_causal=None, decay_coef=None, event_num=None, event_time=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)

        residual = q
        if self.normalize_before:
            q = self.layer_norm(q)

        # Pass through the pre-attention projection: b x lq x (n*dv)
        # Separate different heads: b x lq x n x dv
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)

        # Transpose for attention dot product: b x n x lq x dv
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        # RoPE
        # print('RoPE')
        # q, k = rotary_position_embedding(q, k)
        # q, k = rotary_timestamp_embedding(q, k, event_time)

        if mask_pad is not None:
            mask_pad = mask_pad.unsqueeze(1)  # For head axis broadcasting.

        if mask_sub is not None:
            mask_sub = mask_sub.unsqueeze(1)  # For head axis broadcasting.
        
        if mask_causal is not None:
            mask_causal = mask_causal.unsqueeze(1)  # For head axis broadcasting.
        
        if decay_coef is not None:
            decay_coef = decay_coef.unsqueeze(1)
        
        output, attn = self.attention(q, k, v, mask_pad=mask_pad, mask_sub=mask_sub, mask_causal=mask_causal, decay_coef=decay_coef, event_num=event_num)

        # Transpose to move the head dimension back: b x lq x n x dv
        # Combine the last two dimensions to concatenate all the heads together: b x lq x (n*dv)
        output = output.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output += residual

        if not self.normalize_before:
            output = self.layer_norm(output)
        return output, attn


class PositionwiseFeedForward(nn.Module):
    """ 
    Two-layer position-wise feed-forward neural network. 
    """

    def __init__(self, d_in, d_hid, dropout=0.1, normalize_before=True):
        super().__init__()

        self.normalize_before = normalize_before

        self.w_1 = nn.Linear(d_in, d_hid)
        self.w_2 = nn.Linear(d_hid, d_in)

        self.layer_norm = nn.LayerNorm(d_in, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = x
        if self.normalize_before:
            x = self.layer_norm(x)

        x = F.gelu(self.w_1(x))
        x = self.dropout(x)
        x = self.w_2(x)
        x = self.dropout(x)
        x = x + residual

        if not self.normalize_before:
            x = self.layer_norm(x)
        return x
