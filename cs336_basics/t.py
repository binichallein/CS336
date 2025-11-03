import torch

A=torch.tensor([[1,2,3],[2,2,2]])
B = torch.max(A,dim=0,keepdim=True).values

# C=torch.outer(A,B)
print(B)
print(B.shape)
# print(C.shape)