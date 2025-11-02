import os
import regex as re
from collections import Counter
from typing import List, Dict, Tuple, BinaryIO, Any
import torch
from einops import rearrange, einsum
from math import sqrt

class Embedding(torch.nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.device = device
        self.dtype = dtype
        self.weight = torch.nn.Parameter(torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype))
        self.reset_parameters()

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]

    def reset_parameters(self):
        sigma = 1
        torch.nn.init.trunc_normal_(self.weight,std=sigma,a=-3,b=3)

   