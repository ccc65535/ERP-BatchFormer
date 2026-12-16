
from collections import OrderedDict
from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from algorithm.util import *



class ERP_BatchFormer(nn.Module):
    def __init__(self, n_channels, n_samples, n_classes,
                hid_dim,
                base_model,
                dropout_rate=0.1, 
                ):
        
        super().__init__()


      
        self.base_model=deepcopy(base_model)


        encoder_layer=TransformerEncoderLayer(d_model=n_channels,nhead=1,dim_feedforward=hid_dim,dropout=dropout_rate)
        self.regressor=TransformerEncoder(encoder_layer,num_layers=4)


        self.w=nn.Parameter(torch.rand(2),requires_grad=True)


    def forward(self,x):
        n_batch, n_channel, n_sample = x.shape

        x_t=x.transpose(1,2)

        template=self.regressor(x_t).transpose(1,2)
        

        out=self.base_model(template*torch.relu(self.w[0])+x*torch.relu(self.w[1]))


        return out,template*torch.relu(self.w[0])
    
