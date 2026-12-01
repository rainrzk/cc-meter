"""Shared attention layers and independent axis heads."""
import torch
from torch import nn
from torch.nn import functional as F

class Attention(nn.Module):
    def __init__(self,width,heads=4,dropout=0.):
        super().__init__();self.heads=heads;self.dropout=dropout
        self.q=nn.Linear(width,width);self.kv=nn.Linear(width,2*width);self.out=nn.Linear(width,width)
    def forward(self,query,context,mask=None):
        b,n,d=query.shape;h=self.heads
        q=self.q(query).reshape(b,n,h,d//h).transpose(1,2)
        k,v=self.kv(context).chunk(2,-1)
        k=k.reshape(b,-1,h,d//h).transpose(1,2);v=v.reshape(b,-1,h,d//h).transpose(1,2)
        m=mask[:,None,None,:] if mask is not None else None
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=m,dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(1,2).reshape(b,n,d))

class Block(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__();self.norm1=nn.LayerNorm(width);self.attn=Attention(width,heads,dropout);self.norm2=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Dropout(dropout),nn.Linear(width*2,width))
    def forward(self,x):
        z=self.norm1(x);x=x+self.attn(z,z);return x+self.ff(self.norm2(x))

class AxisHead(nn.Module):
    def __init__(self,width,heads):
        super().__init__();self.adapter=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,width))
        self.query=nn.Parameter(torch.randn(1,1,width)*.02);self.attn=Attention(width,heads);self.norm=nn.LayerNorm(width)
        self.output=nn.Sequential(nn.Linear(width,width//2),nn.GELU(),nn.Linear(width//2,1))
        nn.init.normal_(self.output[-1].weight,std=.02);nn.init.constant_(self.output[-1].bias,6.)
    def forward(self,latent):
        x=latent+self.adapter(latent);q=self.query.expand(len(x),-1,-1)
        return F.softplus(self.output(self.norm(q+self.attn(q,x)))[:,0,0])

