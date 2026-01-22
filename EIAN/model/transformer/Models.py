import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import transformer.Constants as Constants
from transformer.Layers import EncoderLayer
from copy import deepcopy

def get_non_pad_mask(seq):
    """ 
    Get the non-padding positions. 
    """

    assert seq.dim() == 2
    return seq.ne(Constants.PAD).type(torch.float).unsqueeze(-1)


def get_attn_key_pad_mask(seq_k, seq_q):
    """ 
    For masking out the padding part of key sequence. 
    :Return: bool triu matrix, True=mask
    """

    # expand to fit the shape of key query attention matrix
    len_q = seq_q.size(1)
    padding_mask = seq_k.eq(Constants.PAD)
    padding_mask = padding_mask.unsqueeze(1).expand(-1, len_q, -1)  # b x lq x lk
    return padding_mask


def get_subsequent_mask(seq):
    """ 
    For masking out the subsequent info, i.e., masked self-attention. 
    :Return: 01 triu matrix with diag=0, 1=mask
    """

    sz_b, len_s = seq.size()
    # case1: diag=0
    # print('diag=0')
    # subsequent_mask = torch.triu(
    #     torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=1)  # triu matrix with diag=0
    # case2: diag=1
    # print('diag=1')
    subsequent_mask = torch.triu(
        torch.ones((len_s, len_s), device=seq.device, dtype=torch.uint8), diagonal=0)  # triu matrix with diag=1
    subsequent_mask = subsequent_mask.unsqueeze(0).expand(sz_b, -1, -1)  # b x ls x ls (copy b times)
    return subsequent_mask


def get_enc_intra_type_mask(num_type, event_type):
    """
    Intra-Type Mask for Encoder:
    - each historical event can only attend to preceding events of the same type with it
    """
    device = event_type.device
    
    # [ causal graph as mask ]
    event_type_one_hots = torch.nn.functional.one_hot(event_type, num_classes=(num_type+1)).to(device)  # B,L,N+1 (+1=PAD)
    event_type_one_hots = event_type_one_hots.to(torch.float32)
    intra_type_mask = torch.matmul(event_type_one_hots, event_type_one_hots.permute(0,2,1))  # B,L,L

    return (1 - intra_type_mask)  # 1=mask


class Encoder(nn.Module):
    """ 
    A encoder model with self attention mechanism. 
    """
    def __init__(
            self,
            num_types, num_topos, d_model, d_inner,
            n_layers, n_head, d_k, d_v, dropout):
        super().__init__()

        self.d_model = d_model

        # position vector, used for temporal encoding
        self.position_vec = torch.tensor(
            [math.pow(10000.0, 2.0 * (i // 2) / d_model) for i in range(d_model)], device=torch.device('cuda'))

        # event type embedding
        self.event_emb = nn.Embedding(num_types + 1, d_model, padding_idx=Constants.PAD)

        # topology node embedding
        # self.topo_emb = nn.Embedding(num_topos + 1, d_model, padding_idx=Constants.PAD)

        self.layer_stack = nn.ModuleList([
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v, dropout=dropout, normalize_before=False)
            for _ in range(n_layers)])


    def temporal_enc(self, time, non_pad_mask):
        """
        Input: batch*seq_len.
        Output: batch*seq_len*d_model.
        """
        result = time.unsqueeze(-1) / self.position_vec
        result[:, :, 0::2] = torch.sin(result[:, :, 0::2])
        result[:, :, 1::2] = torch.cos(result[:, :, 1::2])
        return result * non_pad_mask


    def forward(self, num_types, event_type, event_time, non_pad_mask):
        """ 
        Encode event sequences via Topology-informed Causal Attention. 
        Mask: 1 = mask
        """
        # mask future
        slf_attn_mask_subseq = get_subsequent_mask(event_type)
        # mask padding
        slf_attn_mask_keypad = get_attn_key_pad_mask(seq_k=event_type, seq_q=event_type)
        slf_attn_mask_keypad = slf_attn_mask_keypad.type_as(slf_attn_mask_subseq)  # to 0,1 matrix
        # mask intra-type
        slf_attn_mask_intra_type = get_enc_intra_type_mask(num_types, event_type)
        # causal_decay_coef = None

        tem_enc = self.temporal_enc(event_time, non_pad_mask)
        type_enc = self.event_emb(event_type)
        
        if len(self.layer_stack) > 0:
            enc_output = type_enc
            for enc_layer in self.layer_stack:
                enc_output += tem_enc
                enc_output, _ = enc_layer(
                    enc_output,
                    non_pad_mask=non_pad_mask,
                    mask_pad=slf_attn_mask_keypad,
                    mask_sub=slf_attn_mask_subseq,
                    mask_causal=slf_attn_mask_intra_type,  # slf_attn_mask_intra_type
                    decay_coef=None,
                    event_num=None)
        else:
            enc_output = type_enc + tem_enc
        
        return enc_output, tem_enc


class Decoder(nn.Module):
    def __init__(self, num_types, d_model, n_query):
        super().__init__()
        if n_query == 0:
            self.attn_target = nn.Parameter(torch.Tensor(num_types, d_model))
            self.fc = nn.Linear(d_model, d_model)
            nn.init.xavier_uniform_(self.attn_target)
        else:
            self.attn_target = nn.Parameter(torch.Tensor(num_types, d_model))
            self.fc = nn.Linear(n_query * d_model, d_model)
            nn.init.xavier_uniform_(self.attn_target)
            ## weight for q,k,v
            d_k, d_v = d_model, d_model
            self.w_qs = nn.Linear(d_model, n_query * d_k, bias=False)
            self.w_ks = nn.Linear(d_model, n_query * d_k, bias=False)
            self.w_vs = nn.Linear(d_model, n_query * d_v, bias=False)
            nn.init.xavier_uniform_(self.w_qs.weight)
            nn.init.xavier_uniform_(self.w_ks.weight)
            nn.init.xavier_uniform_(self.w_vs.weight)
        self.n_query = n_query

    
    def forward(self, history_embed, event_type, causal_graph):
        return self.muiti_head_attention(history_embed, event_type, causal_graph)
 

    def muiti_head_attention(self, history_emb, event_type, batch_causal_graph):
        """
        [Multi Head Attention (MHA)]  TODO TODO TODO
        B: batch size
        L: seq length
        D: hidden vector dim
        V: num of event types
        """
        B, L, D_v = history_emb.size()
        V, D_q = self.attn_target.size()  # ignore PAD
        H = self.n_query

        # Q,K,V Mapping for MHA
        # - pass through the pre-attention projection
        # - separate different heads
        q = self.w_qs(self.attn_target).view(V, H, D_q)
        k = self.w_ks(history_emb).view(B, L, H, D_q)
        v = self.w_vs(history_emb).view(B, L, H, D_v)

        # for head axis broadcasting
        q = q.unsqueeze(0).expand(B, -1, -1, -1)  # B,V,H,D_q
        q = q.transpose(1,2)  # B,H,V,D_q
        k = k.transpose(1,2)  # B,H,L,D_q
        v = v.transpose(1,2)  # B,H,L,D_v

        # exp score of softmax
        unnormalized_scores = ((k @ q.transpose(2,3)).tanh().exp())  # B,H,L,D_q * B,H,V,D_q => B,H,L,V
        # unnormalized_scores = ((k @ q.transpose(2,3)).exp())  # B,H,L,D_q * B,H,V,D_q => B,H,L,V

        # causal graph as mask
        if batch_causal_graph is not None:
            attention_mask_causal = torch.ones(B, L, V).to(history_emb.device)  # B,L,V
            for b in range(B):
                event_idx = event_type[b] - 1  # 0-PAD
                event_idx_list = event_idx.tolist()
                attention_mask_causal[b] = batch_causal_graph[b][event_idx_list]  # L,V
            attention_mask_causal = attention_mask_causal.unsqueeze(1)
            unnormalized_scores = unnormalized_scores * attention_mask_causal

        # sum of exp score for each event type query (left-auto-regressive)
        normalization = unnormalized_scores.cumsum((1+1)) + 1e-10  # B,H,'L',V => B,H,'L',V

        """
        history_emb: B,L,D => B,L,1,D => B,L,V,D
        unnormalized_scores: B,L,V => B,L,V,1
        normalization: B,L,V => B,L,V,1
        ---------------------------
        B,L,V,D * B,L,V,1 => B,L,V,D
        B,L,V,D / B,L,V,1 => B,L,V,D
        """
        # value * exp score
        unnormalized_vec = v.unsqueeze((2+1)).expand(-1,-1,-1,V,-1) * unnormalized_scores.unsqueeze(-1)  # B,H,L,V,D * B,H,L,V,1 => B,H,L,V,D
        # softmax
        normalized_vec = (unnormalized_vec.cumsum((1+1))).div(normalization.unsqueeze(-1))  # B,H,L,V,D / B,H,L,V,1 => B,H,L,V,D
        # permute
        # - note: we must use contiguous() between transpose() / permute() and view()
        normalized_vec = normalized_vec.permute(0,2,3,1,4)
        normalized_vec = normalized_vec.contiguous().view(B,L,V,-1)
        # FC
        normalized_vec = self.fc(normalized_vec)

        return normalized_vec


class Predictor(nn.Module):
    """ Prediction of next event type. (Linear) """

    def __init__(self, dim, num_types):
        super().__init__()

        self.linear = nn.Linear(dim, num_types, bias=False)
        nn.init.xavier_normal_(self.linear.weight)

    def forward(self, data, non_pad_mask=None):
        out = self.linear(data)
        if non_pad_mask is not None:
            out = out * non_pad_mask
        return out


class SharedWeightIndependentBias(nn.Module):
    def __init__(self, V, D):
        super().__init__()

        self.shared_linear = nn.Linear(D, 1, bias=False)
        # nn.init.xavier_uniform_(self.shared_linear.weight)
        nn.init.xavier_normal_(self.shared_linear.weight)

        self.biases = nn.Parameter(torch.tensor([0.0]*V))

    def forward(self, x):        
        outputs = self.shared_linear(x) # B*L*V*1

        outputs = outputs.squeeze(-1) # B*L*V
        outputs += self.biases  # B*L*V
        outputs = outputs.unsqueeze(-1)  # B*L*V*1

        return outputs
    

class SharedWeightIndependentBias_Mixed(nn.Module):
    def __init__(self, V, D):
        super().__init__()

        self.shared_linear = nn.Linear(V*D, V, bias=False)
        # nn.init.xavier_uniform_(self.shared_linear.weight)
        nn.init.xavier_normal_(self.shared_linear.weight)

        self.biases = nn.Parameter(torch.tensor([0.0]*V))

    def forward(self, x):        
        outputs = self.shared_linear(x) # B*L*V

        outputs += self.biases  # B*L*V
        outputs = outputs.unsqueeze(-1)  # B*L*V*1

        return outputs


class Transformer(nn.Module):
    """ A sequence to sequence model with attention mechanism. """

    def __init__(
            self, d_model, d_inner, n_layers, n_head, d_k, d_v, dropout, n_query, mlp_hid_dim, mlp_n_layer,
            num_types=None, num_topos=None):
        super().__init__()

        self.encoder = Encoder(
            num_types=num_types,
            num_topos=num_topos,
            d_model=d_model,
            d_inner=d_inner,
            n_layers=n_layers,
            n_head=n_head,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
        )

        self.decoder = Decoder(
            num_types=num_types,
            d_model=d_model,
            n_query=n_query)

        self.num_types = num_types

        # (1) predict the likelihood of the next event (specifically, used in the softplus func)
        
        ## convert hidden vectors into a scalar
        # self.likelihood_predictor = Predictor(d_model, 1)  # Linear-Sepe
        self.likelihood_predictor = Predictor(num_types*d_model, num_types) # Linear-Mixed

        ## parameter for the weight of time difference
        # self.alpha = nn.Parameter(torch.tensor(-0.1))
        self.alpha = nn.Parameter(torch.tensor([0.1]*num_types))  # type-wise
        ## parameter for the softplus function
        # self.beta = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor([1.0]*num_types))  # type-wise

        # (2) predict the attributes of the next event
        ## timestamp
        # self.time_predictor = SharedWeightIndependentBias(V=num_types, D=d_model)  # Linear-Sepe
        self.time_predictor = SharedWeightIndependentBias_Mixed(V=num_types, D=d_model)  # Linear-Mixed

        ## event type
        # self.type_predictor = SharedWeightIndependentBias(V=num_types, D=d_model)  # Linear-Sepe
        self.type_predictor = SharedWeightIndependentBias_Mixed(V=num_types, D=d_model)  # Linear-Mixed


    def forward(self, num_types, event_type, event_time, batch_causal_graph):
        """
        Generate the hidden vectors and predictions.
        """

        non_pad_mask = get_non_pad_mask(event_type)

        enc_output, tem_enc = self.encoder(num_types, event_type, event_time, non_pad_mask)
        # enc_output += tem_enc  # add temporal encoding
        dec_output = self.decoder(enc_output, event_type, batch_causal_graph)

        return dec_output