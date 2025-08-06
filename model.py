import torch
import torch.nn as nn
import torch.nn.functional as F

import math
from config import config


class InputEmbed(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()
        self.vocab = vocab_size
        self.d_model = d_model
        self.embed = torch.nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        return self.embed(x) * math.sqrt(self.d_model) # (batch_size, seq_len, d_model)


class PosEncod(nn.Module):
    def __init__(self, d_model, seq_len, drop_rate):
        super().__init__()

        self.d_model = d_model
        self.seq_len = seq_len
        self.drop_rate = drop_rate
        self.dropout = nn.Dropout(p=self.drop_rate)

        pos_enc = torch.zeros(seq_len, d_model)
        pos = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pos_enc[:, 0::2] = torch.sin(pos * div_term)
        pos_enc[:, 1::2] = torch.cos(pos * div_term)
        pe = pos_enc.unsqueeze(0)

        self.register_buffer('pos_enc', pe) # doesn't requires any gradient

    def forward(self, x):
        x = x + (self.pos_enc[:, :x.size(1), :]).requires_grad_(False)
        return self.dropout(x)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k):
        super().__init__()
        self.d_k = d_k
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        attention_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        return output, attention_weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.attention = ScaledDotProductAttention(self.d_k)

        self.W_Q = nn.Linear(d_model, d_model)
        self.W_K = nn.Linear(d_model, d_model)
        self.W_V = nn.Linear(d_model, d_model)

        self.W_O = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)

        Q = self.W_Q(Q)
        K = self.W_K(K)
        V = self.W_V(V)

        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)

        output, attn = self.attention(Q, K, V, mask)

        out = output.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        out = self.W_O(out)
        return out, attn


class MLP(nn.Module):
    def __init__(self,
                 in_features,
                 hidden_features,
                 out_features,
                 dropout=0.1):

        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerEncoder(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 mlp_dim,
                 ):

        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadAttention(embed_dim, num_heads)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, embed_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(self,
                 embed_dim,
                 num_heads,
                 vocab_size,
                 mlp_dim,
                 seq_len,
                 depth,
                 num_classes,
                 drop_rate):

        super().__init__()

        self.embed = InputEmbed(embed_dim, vocab_size)
        self.pos_enc = PosEncod(embed_dim, seq_len, drop_rate)

        self.encoder = nn.Sequential(*[
            TransformerEncoder(embed_dim, num_heads, mlp_dim)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.embed(x)
        x = self.pos_enc(x)
        x = self.encoder(x)
        x = self.norm(x)
        pooled_output = x[:, 0, :]
        logits = self.head(pooled_output)
        return logits


model = Transformer(config['embed_dim'], config['num_heads'], config['vocab_size'], config['mlp_dim'],
                    config['seq_len'], config['depth'], config['num_classes'], config['drop_rate'])