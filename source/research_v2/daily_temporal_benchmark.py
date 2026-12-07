"""Daily NO2 reconstruction with reliability-supervised temporal evidence.

The target-isolation rule is strict: model inputs contain the artificially
visible part of the current day and observations from PREVIOUS days only.
Natural gaps are never labels. Published PCNN/STpconv implementations are not
claimed as reproduced here; this is the controlled innovation screen that
decides whether such a full comparison is warranted.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from fusion_kit.fuse import RegionEvidenceFuse
from research_v2.benchmark import prepare_inputs, sha256
from train_fusion import SmallUNet

VERSION = "daily-temporal-reliability-v1.3"


def evenly_spaced(ids, limit):
    ids = np.asarray(ids, dtype=int)
    if len(ids) <= limit:
        return ids
    return ids[np.unique(np.linspace(0, len(ids) - 1, limit).round().astype(int))]


def temporal_statistics(field, day, base, days=7):
    history = field[max(0, day-days):day]
    if history.shape[0] < days:
        pad = np.full((days-history.shape[0], *field.shape[1:]), np.nan)
        history = np.concatenate((pad, history), axis=0)
    good = np.isfinite(history) & (history > 0)
    logh = np.where(good, np.log10(np.maximum(history, 1e-12)), 0.0)
    lags = np.arange(days, 0, -1, dtype=np.float64)[:, None, None]
    raw_w = np.exp(-lags / 3.0) * good
    denom = raw_w.sum(0)
    mean = np.divide((raw_w * logh).sum(0), denom, out=np.asarray(base, dtype=np.float64).copy(), where=denom > 0)
    variance = np.divide((raw_w * (logh - mean) ** 2).sum(0), denom,
                         out=np.full(base.shape, np.inf), where=denom > 0)
    recent_lag = np.where(good, lags, np.inf).min(0)
    availability = denom / np.exp(-np.arange(days, 0, -1) / 3.0).sum()
    recency = np.where(np.isfinite(recent_lag), np.exp(-recent_lag/3.0), 0.0)
    stability = np.where(denom > 0, np.exp(-np.sqrt(variance)/0.12), 0.0)
    return mean.astype("float32"), availability.astype("float32"), recency.astype("float32"), stability.astype("float32")


def temporal_history(field, day, base, days=7):
    """Return lag-specific values and availability without using the target day.

    Missing history values are filled by the current-day spatial interpolation,
    and a separate mask makes that fallback explicit. The oldest lag is first
    and yesterday is last. Keeping the lags separate lets the model learn
    source reliability instead of committing to a fixed seven-day average.
    """
    history = field[max(0, day-days):day]
    if history.shape[0] < days:
        pad = np.full((days-history.shape[0], *field.shape[1:]), np.nan)
        history = np.concatenate((pad, history), axis=0)
    good = np.isfinite(history) & (history > 0)
    values = np.where(good, np.log10(np.maximum(history, 1e-12)), base[None])
    return np.concatenate((values, good.astype("float32")), axis=0).astype("float32")


def make_case(field, dates, lat, lon, day, donor_day, split):
    target = field[day]
    valid = np.isfinite(target) & (target > 0)
    donor_visible = np.isfinite(field[donor_day]) & (field[donor_day] > 0)
    keep = valid & donor_visible
    miss = valid & ~keep
    if keep.sum() < 50 or miss.sum() < 50:
        return None
    inputs = prepare_inputs(np.where(keep, target, np.nan), lat, lon)
    base = inputs["base"]
    temporal, availability, recency, stability = temporal_statistics(field, day, base)
    xh = temporal_history(field, day, base)
    distance_score = np.exp(-inputs["distance_km"]/30.0).astype("float32")
    mask_tensor = torch.from_numpy(keep.astype("float32"))[None, None]
    support = F.avg_pool2d(mask_tensor, 9, stride=1, padding=4)[0, 0].numpy()
    xa = np.stack((base, keep.astype("float32"), distance_score, support)).astype("float32")
    xb = np.stack((temporal, availability, recency, stability)).astype("float32")
    y = np.zeros_like(target, dtype="float32")
    y[valid] = np.log10(target[valid])
    return dict(xa=torch.from_numpy(xa), xb=torch.from_numpy(xb), xh=torch.from_numpy(xh),
                y=torch.from_numpy(y[None]),
                miss=torch.from_numpy(miss[None]), keep=keep, valid=valid, linear=target,
                base=base, temporal=temporal, availability=availability,
                date=str(dates[day]), donor_date=str(dates[donor_day]), split=split,
                target_coverage=float(valid.mean()), donor_coverage=float(donor_visible.mean()),
                hidden_fraction=float(miss.sum()/valid.sum()))


class PlainBackbone(nn.Module):
    def __init__(self, out_ch=4, width=60):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(8,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
            nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
            nn.Conv2d(width,out_ch,1))
    def forward(self, xa, xb):
        return self.net(torch.cat((xa,xb),1))


class InputUNet(nn.Module):
    """Small U-Net accepting one already-concatenated feature tensor."""
    def __init__(self, in_ch, out_ch=4, base=18, depth=3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(1,o),nn.GELU(),
                                 nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(1,o),nn.GELU())
        self.enc=nn.ModuleList();channels=[];c=in_ch
        for d in range(depth):
            o=base*(2**d);self.enc.append(block(c,o));channels.append(o);c=o
        self.pool=nn.MaxPool2d(2);self.dec=nn.ModuleList()
        for d in reversed(range(depth)):
            o=base*(2**d);self.dec.append(block(c+channels[d],o));c=o
        self.out=nn.Conv2d(c,out_ch,1)

    def forward(self,x):
        skips=[]
        for encoder in self.enc:
            x=encoder(x);skips.append(x);x=self.pool(x)
        for index,decoder in enumerate(self.dec):
            skip=skips[-1-index];x=F.interpolate(x,size=skip.shape[-2:],mode="nearest")
            x=decoder(torch.cat((x,skip),1))
        return self.out(x)


class PartialConv2d(nn.Module):
    """Mask-renormalized convolution for the raw observation stream."""
    def __init__(self,in_ch,out_ch,kernel_size=3):
        super().__init__();padding=kernel_size//2
        self.conv=nn.Conv2d(in_ch,out_ch,kernel_size,padding=padding)
        self.padding=padding;self.kernel_size=kernel_size
        self.register_buffer("mask_kernel",torch.ones(1,1,kernel_size,kernel_size))

    def forward(self,x,mask):
        raw=self.conv(x*mask)
        count=F.conv2d(mask,self.mask_kernel,padding=self.padding)
        ratio=(self.kernel_size*self.kernel_size)/count.clamp_min(1.)
        if self.conv.bias is not None:
            bias=self.conv.bias[None,:,None,None];raw=(raw-bias)*ratio+bias
        else:raw=raw*ratio
        new_mask=(count>0).to(x.dtype)
        return raw*new_mask,new_mask


class MaskAwareUNet(nn.Module):
    """Partial-convolution observation stream fused into a context U-Net."""
    def __init__(self,context_ch,out_ch=4,base=18,depth=3):
        super().__init__()
        def block(i,o):
            return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.GroupNorm(1,o),nn.GELU(),
                                 nn.Conv2d(o,o,3,padding=1),nn.GroupNorm(1,o),nn.GELU())
        self.partial=nn.ModuleList();self.enc=nn.ModuleList();channels=[];ctx_ch=context_ch;p_ch=1
        for d in range(depth):
            p_out=max(6,(base//2)*(2**d));out=base*(2**d)
            self.partial.append(PartialConv2d(p_ch,p_out));self.enc.append(block(ctx_ch+p_out,out))
            channels.append(out);ctx_ch=out;p_ch=p_out
        self.pool=nn.MaxPool2d(2);self.dec=nn.ModuleList();c=channels[-1]
        for d in reversed(range(depth)):
            out=base*(2**d);self.dec.append(block(c+channels[d],out));c=out
        self.out=nn.Conv2d(c,out_ch,1)

    def forward(self,context,raw,mask):
        x=context;p=raw;m=mask;skips=[]
        for partial,encoder in zip(self.partial,self.enc):
            p,m=partial(p,m);x=encoder(torch.cat((x,p),1));skips.append(x)
            x=self.pool(x);p=self.pool(p);m=F.max_pool2d(m,2)
        for index,decoder in enumerate(self.dec):
            skip=skips[-1-index];x=F.interpolate(x,size=skip.shape[-2:],mode="nearest")
            x=decoder(torch.cat((x,skip),1))
        return self.out(x)


class LagEvidenceUNet(nn.Module):
    """Learn local evidence weights over seven past days, then reconstruct.

    This adapts explicit source evidence, reliability-conditioned selection,
    an RBF anchor and a bounded residual from the two X-ray projects. It does
    not copy their class-query or CoordAtt modules. The selector starts as the
    former exp(-lag/3) temporal estimator, enabling a controlled comparison.
    """
    def __init__(self, days=7, width=12):
        super().__init__();self.days=int(days);self.width=int(width)
        self.lag_encoder=nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
                                       nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU())
        self.lag_score=nn.Conv2d(width,1,1)
        nn.init.zeros_(self.lag_score.weight);nn.init.zeros_(self.lag_score.bias)
        lags=torch.arange(days,0,-1,dtype=torch.float32)
        self.lag_bias=nn.Parameter(-lags/3.0)
        self.backbone=InputUNet(4+4+width+1,4,base=18,depth=3)
        self.alpha=nn.Conv2d(4,1,1);self.delta=nn.Conv2d(4,1,1)
        nn.init.zeros_(self.alpha.weight);nn.init.constant_(self.alpha.bias,-3.0)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)

    def forward(self,xa,xb,xh):
        if xh is None:raise ValueError("lag_unet requires lag-specific history xh")
        values=xh[:,:self.days];masks=xh[:,self.days:2*self.days]
        b,_,h,w=values.shape
        pairs=torch.stack((values,masks),2).reshape(b*self.days,2,h,w)
        encoded=self.lag_encoder(pairs).reshape(b,self.days,self.width,h,w)
        logits=self.lag_score(encoded.reshape(b*self.days,self.width,h,w)).reshape(b,self.days,h,w)
        logits=logits+self.lag_bias[None,:,None,None]+torch.log(masks.clamp_min(1e-6))
        weights=torch.softmax(logits,1)
        any_history=masks.sum(1,keepdim=True)>0
        history=(weights*values).sum(1,keepdim=True)
        history=torch.where(any_history,history,xa[:,:1])
        evidence=(weights[:,:,None]*encoded).sum(1)
        z=self.backbone(torch.cat((xa,xb,evidence,history),1))
        alpha=torch.sigmoid(self.alpha(z))
        base=xa[:,:1]
        pred=base+alpha*(history-base)+.08*torch.tanh(self.delta(z))
        pred=torch.where(xa[:,1:2]>.5,base,pred)
        return pred,alpha


class PartialLagEvidenceUNet(LagEvidenceUNet):
    """Lag evidence model with a mask-renormalized raw-observation stream."""
    def __init__(self,days=7,width=12):
        nn.Module.__init__(self);self.days=int(days);self.width=int(width)
        self.lag_encoder=nn.Sequential(nn.Conv2d(2,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
                                       nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU())
        self.lag_score=nn.Conv2d(width,1,1);nn.init.zeros_(self.lag_score.weight);nn.init.zeros_(self.lag_score.bias)
        lags=torch.arange(days,0,-1,dtype=torch.float32);self.lag_bias=nn.Parameter(-lags/3.0)
        self.backbone=MaskAwareUNet(4+4+width+1,4,base=18,depth=3)
        self.alpha=nn.Conv2d(4,1,1);self.delta=nn.Conv2d(4,1,1)
        nn.init.zeros_(self.alpha.weight);nn.init.constant_(self.alpha.bias,-3.0)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)

    def forward(self,xa,xb,xh):
        values=xh[:,:self.days];masks=xh[:,self.days:2*self.days];b,_,h,w=values.shape
        pairs=torch.stack((values,masks),2).reshape(b*self.days,2,h,w)
        encoded=self.lag_encoder(pairs).reshape(b,self.days,self.width,h,w)
        logits=self.lag_score(encoded.reshape(b*self.days,self.width,h,w)).reshape(b,self.days,h,w)
        logits=logits+self.lag_bias[None,:,None,None]+torch.log(masks.clamp_min(1e-6));weights=torch.softmax(logits,1)
        any_history=masks.sum(1,keepdim=True)>0;history=(weights*values).sum(1,keepdim=True)
        history=torch.where(any_history,history,xa[:,:1]);evidence=(weights[:,:,None]*encoded).sum(1)
        context=torch.cat((xa,xb,evidence,history),1)
        z=self.backbone(context,xa[:,:1],xa[:,1:2])
        alpha=torch.sigmoid(self.alpha(z));base=xa[:,:1]
        pred=base+alpha*(history-base)+.08*torch.tanh(self.delta(z));pred=torch.where(xa[:,1:2]>.5,base,pred)
        return pred,alpha


class LocalEvidenceAblation(nn.Module):
    """Evidence3 local paths without Top-K/query/gating operations."""
    def __init__(self, channels=4, projection=64):
        super().__init__()
        self.pa=nn.Sequential(nn.Conv2d(channels,projection,3,padding=1,bias=False),nn.GroupNorm(1,projection),nn.GELU())
        self.pb=nn.Sequential(nn.Conv2d(channels,projection,3,padding=1,bias=False),nn.GroupNorm(1,projection),nn.GELU())
        self.out=nn.Sequential(nn.Conv2d(3*projection,projection,3,padding=1,bias=False),nn.GELU(),nn.Conv2d(projection,channels,1))
    def forward(self,xa,xb):
        a,b=self.pa(xa),self.pb(xb)
        return xa+xb+self.out(torch.cat((a,b,(a-b).abs()),1))


class TopKRegionalContext(nn.Module):
    """Multi-scale regional evidence adapted from UniformFusion's region idea.

    The selector operates on NO2 source/reliability fields rather than class
    queries. It summarizes the most informative disagreement regions at the
    native and half resolution and broadcasts the two descriptors back to the
    dense reconstruction head.
    """
    def __init__(self, in_ch=8, width=32, ratio=.25):
        super().__init__();self.ratio=float(ratio)
        self.full=nn.Sequential(nn.Conv2d(in_ch,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU())
        self.half_branch=nn.Sequential(nn.Conv2d(in_ch,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU())
        self.score_full=nn.Conv2d(width,1,1);self.score_half=nn.Conv2d(width,1,1)

    def _select(self,feat,score):
        b,c,h,w=feat.shape;s=score(feat).flatten(2)
        k=max(1,int(round(s.shape[-1]*self.ratio)))
        values,indices=s.topk(k,dim=-1);attn=values.float().softmax(-1).to(feat.dtype)
        tokens=feat.flatten(2).transpose(1,2)
        chosen=tokens.gather(1,indices.transpose(1,2).expand(-1,-1,c))
        return (chosen*attn.transpose(1,2)).sum(1)

    def forward(self,x):
        f=self.full(x);h=self.half_branch(F.avg_pool2d(x,2));b,_,hh,ww=f.shape
        cf=self._select(f,self.score_full);ch=self._select(h,self.score_half)
        return torch.cat((cf,ch),1)[:,:,None,None].expand(-1,-1,hh,ww)


class UniformCounterfactualFusion(nn.Module):
    """Task-specific fusion of the two X-ray projects' transferable ideas.

    Spatial-only, temporal-only and paired regional experts are aggregated
    uniformly. RBF is the anchor; the learned correction is bounded, and
    observed current-day pixels are copied exactly. There is deliberately no
    learned expert router.
    """
    def __init__(self):
        super().__init__();width=32
        def local(in_ch):
            return nn.Sequential(nn.Conv2d(in_ch,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
                                 nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
                                 nn.Conv2d(width,1,1))
        self.spatial=local(4);self.temporal=local(4)
        self.regional=TopKRegionalContext(8,width)
        self.paired=nn.Sequential(nn.Conv2d(8+2*width,width,3,padding=1),nn.GroupNorm(1,width),nn.GELU(),
                                  nn.Conv2d(width,width,3,padding=1),nn.GELU(),nn.Conv2d(width,1,1))
        # All learned expert corrections start at zero. The temporal candidate
        # remains explicit, so the network cannot hide which source it uses.
        for head in (self.spatial,self.temporal,self.paired):
            nn.init.zeros_(head[-1].weight);nn.init.zeros_(head[-1].bias)
        self.gamma_raw=nn.Parameter(torch.tensor(-1.10))

    def forward(self,xa,xb):
        base=xa[:,:1];temporal=xb[:,:1]
        availability=(xb[:,1:2]*xb[:,2:3]*xb[:,3:4]).clamp(0,1)
        spatial=base+.10*torch.tanh(self.spatial(xa))
        temporal_expert=base+availability*.20*torch.tanh((temporal-base)/.20+self.temporal(xb))
        pair_input=torch.cat((xa,xb),1);context=self.regional(pair_input)
        paired=base+.16*torch.tanh(.5*(temporal-base)/.16+self.paired(torch.cat((pair_input,context),1)))
        experts=torch.cat((spatial,temporal_expert,paired),1)
        candidate=experts.mean(1,keepdim=True)
        gamma=.20*torch.sigmoid(self.gamma_raw)
        pred=base+gamma*torch.tanh((candidate-base)/gamma.clamp_min(1e-4))
        pred=torch.where(xa[:,1:2]>.5,base,pred)
        spread=experts.std(1,keepdim=True,unbiased=False)
        confidence=torch.exp(-spread/.08)*availability
        return pred,confidence


class AnchoredHybridFusion(nn.Module):
    """Strong temporal U-Net anchor plus a guarded UniformFusion-style branch."""
    def __init__(self):
        super().__init__()
        # Instantiate in the same order as TemporalReconstructor(temporal_unet)
        # so equal seeds give the anchor the same initial parameters.
        self.anchor=SmallUNet(4,4,base=18,depth=3)
        self.alpha=nn.Conv2d(4,1,1);self.delta=nn.Conv2d(4,1,1)
        nn.init.zeros_(self.alpha.weight);nn.init.constant_(self.alpha.bias,-3.0)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)
        self.uniform=UniformCounterfactualFusion()
        self.guard=nn.Sequential(nn.Conv2d(9,24,3,padding=1),nn.GELU(),
                                 nn.Conv2d(24,24,3,padding=1),nn.GELU(),nn.Conv2d(24,1,1))
        nn.init.zeros_(self.guard[-1].weight);nn.init.zeros_(self.guard[-1].bias)

    def forward(self,xa,xb):
        z=self.anchor(xa,xb)
        anchor=xa[:,:1]+torch.sigmoid(self.alpha(z))*(xb[:,:1]-xa[:,:1])+.08*torch.tanh(self.delta(z))
        uniform,confidence=self.uniform(xa,xb)
        quality=torch.cat((xa[:,2:4],xb[:,1:4]),1)
        features=torch.cat((anchor,uniform,(anchor-uniform).abs(),confidence,quality),1)
        pred=anchor+.06*torch.tanh(self.guard(features))
        pred=torch.where(xa[:,1:2]>.5,xa[:,:1],pred)
        return pred,confidence


class RegimeDifficultyEMA(nn.Module):
    """MCB-DW adaptation from classes to observable missing-data regimes."""
    def __init__(self,tau=.12,momentum=.9,w_min=.03):
        super().__init__();self.tau=float(tau);self.momentum=float(momentum);self.w_min=float(w_min)
        self.register_buffer('ema_w',torch.full((4,),.25))

    @staticmethod
    def regimes(a,b):
        spatial=(.5*a[:,2:3]+.5*a[:,3:4])>=.45
        temporal=(b[:,1:2]*b[:,2:3]*b[:,3:4])>=.20
        return spatial.long()+2*temporal.long()

    def forward(self,pred,target,mask,a,b):
        regime=self.regimes(a,b);err=(pred-target).abs();means=[];present=[]
        for k in range(4):
            mk=mask&(regime==k);present.append(bool(mk.any()))
            means.append(err[mk].mean() if mk.any() else err.new_zeros(()))
        difficulty=torch.stack(means)
        active=torch.tensor(present,device=err.device,dtype=torch.bool)
        if active.any():
            raw=torch.zeros_like(difficulty);raw[active]=torch.softmax(difficulty[active].detach()/self.tau,0)
            raw=torch.clamp(raw,min=self.w_min*active.float())
            raw=raw/raw.sum().clamp_min(1e-8)
            self.ema_w.mul_(self.momentum).add_(raw,alpha=1-self.momentum)
        weights=self.ema_w.detach();terms=[]
        for k in range(4):
            mk=mask&(regime==k)
            if mk.any():terms.append(weights[k]*err[mk].mean())
        return torch.stack(terms).sum()/weights[active].sum().clamp_min(1e-8)


def evidence3(channels=4):
    net=RegionEvidenceFuse(channels,8)
    p=net.projection_dim
    net.projection[0]=nn.Conv2d(channels,p,3,padding=1,bias=False)
    net.residual[0]=nn.Conv2d(3*p,p,3,padding=1,bias=False)
    nn.init.normal_(net.projection[0].weight,std=.02)
    nn.init.normal_(net.residual[0].weight,std=.02)
    return net


class TemporalReconstructor(nn.Module):
    def __init__(self, kind):
        super().__init__();self.kind=kind
        self.regime_loss=None
        if kind == "lag_unet":
            self.lag_model=LagEvidenceUNet()
            return
        if kind == "partial_lag_unet":
            self.lag_model=PartialLagEvidenceUNet()
            return
        if kind in ("hybrid_uniform","hybrid_mcb","hybrid_anchor","hybrid_anchor_mcb"):
            self.hybrid=AnchoredHybridFusion() if kind.startswith("hybrid_anchor") else UniformCounterfactualFusion()
            if kind in ("hybrid_mcb","hybrid_anchor_mcb"):self.regime_loss=RegimeDifficultyEMA()
            return
        if kind in ("spatial_unet","temporal_unet","temporal_mcb","temporal_mcb_mix"):
            self.backbone=SmallUNet(4,4,base=18,depth=3)
            if kind in ("temporal_mcb","temporal_mcb_mix"):self.regime_loss=RegimeDifficultyEMA()
        elif kind == "plain_rel":
            self.backbone=PlainBackbone()
        elif kind == "local_rel":
            self.backbone=LocalEvidenceAblation()
        elif kind in ("evidence_rel","evidence_norel"):
            self.backbone=evidence3()
        else: raise ValueError(kind)
        self.alpha=nn.Conv2d(4,1,1)
        self.delta=nn.Conv2d(4,1,1)
        nn.init.zeros_(self.alpha.weight);nn.init.constant_(self.alpha.bias,-3.0)
        nn.init.zeros_(self.delta.weight);nn.init.zeros_(self.delta.bias)

    def forward(self,xa,xb,xh=None):
        if self.kind in ("lag_unet","partial_lag_unet"):
            return self.lag_model(xa,xb,xh)
        if self.kind in ("hybrid_uniform","hybrid_mcb","hybrid_anchor","hybrid_anchor_mcb"):
            pred,confidence=self.hybrid(xa,xb)
            if self.regime_loss is not None:
                # MCB-U's detached loss signal is translated from class weights
                # to observable missing-data regimes and conditions the bounded
                # reconstruction correction on the following updates.
                regime=self.regime_loss.regimes(xa,xb)
                weights=self.regime_loss.ema_w.detach()
                modulation=(weights[regime]/weights.mean().clamp_min(1e-8)).clamp(.6,1.4)
                base=xa[:,:1]
                pred=base+modulation*(pred-base)
                pred=torch.where(xa[:,1:2]>.5,base,pred)
            return pred,confidence
        if self.kind == "spatial_unet":
            xb=torch.stack((xa[:,0],torch.zeros_like(xa[:,0]),torch.zeros_like(xa[:,0]),torch.ones_like(xa[:,0])),1)
        z=self.backbone(xa,xb)
        if isinstance(z,tuple):z=z[0]
        alpha=torch.sigmoid(self.alpha(z))
        base=xa[:,:1]; temporal=xb[:,:1]
        pred=base+alpha*(temporal-base)+.08*torch.tanh(self.delta(z))
        if self.kind == "temporal_mcb":
            regime=self.regime_loss.regimes(xa,xb);weights=self.regime_loss.ema_w.detach()
            modulation=(weights[regime]/weights.mean().clamp_min(1e-8)).clamp(.6,1.4)
            pred=base+modulation*(pred-base)
        pred=torch.where(xa[:,1:2]>.5,base,pred)
        return pred,alpha


def tiled_predict(model,case,patch,batch_size=16):
    h,w=case['base'].shape
    def starts(n):return sorted(set(list(range(0,n-patch+1,patch//2))+[n-patch]))
    positions=[(i,j) for i in starts(h) for j in starts(w)]
    total=np.zeros((h,w));atotal=np.zeros((h,w));weight=np.zeros((h,w))
    t=np.maximum(.1,1-np.abs(np.linspace(-1,1,patch)));tw=t[:,None]*t[None,:]
    with torch.no_grad():
        for k in range(0,len(positions),batch_size):
            pos=positions[k:k+batch_size]
            a=torch.stack([case['xa'][:,i:i+patch,j:j+patch] for i,j in pos])
            b=torch.stack([case['xb'][:,i:i+patch,j:j+patch] for i,j in pos])
            hlag=torch.stack([case['xh'][:,i:i+patch,j:j+patch] for i,j in pos])
            p,alpha=model(a,b,hlag);p=p.numpy()[:,0];alpha=alpha.numpy()[:,0]
            for (i,j),pv,av in zip(pos,p,alpha):
                total[i:i+patch,j:j+patch]+=pv*tw;atotal[i:i+patch,j:j+patch]+=av*tw;weight[i:i+patch,j:j+patch]+=tw
    pred=total/weight;alpha=atotal/weight
    pred=np.where(case['keep'],case['base'],pred)
    return pred,alpha


def binary_auc(label,score):
    label=np.asarray(label,bool);score=np.asarray(score)
    n1=label.sum();n0=(~label).sum()
    if n1==0 or n0==0:return float('nan')
    order=np.argsort(score,kind='mergesort');ranks=np.empty(len(score),float)
    ranks[order]=np.arange(1,len(score)+1)
    # Ties are rare; average their ranks for correctness.
    for value in np.unique(score):
        ids=np.flatnonzero(score==value)
        if len(ids)>1:ranks[ids]=ranks[ids].mean()
    return float((ranks[label].sum()-n1*(n1+1)/2)/(n1*n0))


def score(pred_log,alpha,case):
    miss=case['miss'][0].numpy();truth_log=case['y'][0].numpy();truth=case['linear']
    pred=10**pred_log;err=pred-truth
    hist=case['availability']>0
    eligible=miss&hist&(np.abs(case['temporal']-case['base'])>.005)
    better=np.abs(case['temporal']-truth_log)<np.abs(case['base']-truth_log)
    return dict(mae_log10=float(np.abs(pred_log[miss]-truth_log[miss]).mean()),
                mae_linear=float(np.abs(err[miss]).mean()),rmse_linear=float(np.sqrt((err[miss]**2).mean())),
                bias_linear=float(err[miss].mean()),history_available=float(hist[miss].mean()),
                gate_auc=binary_auc(better[eligible],alpha[eligible]) if alpha is not None else float('nan'),
                gate_mean=float(alpha[miss].mean()) if alpha is not None else float('nan'),n_hidden=int(miss.sum()))


def validation(model,cases,patch):
    model.eval();values=[]
    for c in cases:
        p,_=tiled_predict(model,c,patch)
        m=c['miss'][0].numpy();values.append(np.abs(p[m]-c['y'][0].numpy()[m]).mean())
    return float(np.mean(values))


def adapted_regression_loss(pred,target,mask,anchor,mode="mae",weight=.25,hotspot_threshold=None):
    """Regression adaptations of loss ideas from the two classification projects.

    ``anchor_guard`` translates UniformFusion's guard/regret term: corrections
    that are worse than the observable RBF anchor receive extra loss.
    ``hotspot_balanced`` translates MCB/Focal hard-example emphasis to a fixed
    training-only upper-tail stratum. Plain MAE always remains the main term.
    """
    error=(pred-target).abs();plain=error[mask].mean();aux=plain.new_zeros(())
    if mode in ("anchor_guard","guard_hotspot"):
        anchor_error=(anchor-target).abs().detach()
        guard=F.relu(error-anchor_error)
        aux=aux+guard[mask].mean()
    if mode in ("hotspot_balanced","guard_hotspot"):
        if hotspot_threshold is None:raise ValueError("hotspot loss requires a training-only threshold")
        hot=mask&(target>=float(hotspot_threshold))
        if hot.any():aux=aux+error[hot].mean()
    if mode == "mae":return plain,aux
    if mode not in ("anchor_guard","hotspot_balanced","guard_hotspot"):raise ValueError(mode)
    terms=2 if mode == "guard_hotspot" else 1
    return (plain+float(weight)*aux)/(1+float(weight)*terms),aux


def save_csv(path,rows):
    with open(path,'w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='RESEARCH/data/daily_v2/daily_inputs.npz')
    ap.add_argument('--out',required=True)
    ap.add_argument('--models',default='spatial_unet,temporal_unet,plain_rel,local_rel,evidence_norel,evidence_rel')
    ap.add_argument('--seeds',default='0,1,2')
    ap.add_argument('--steps',type=int,default=1600);ap.add_argument('--eval-every',type=int,default=200)
    ap.add_argument('--lr',type=float,default=1e-3)
    ap.add_argument('--init-checkpoint',default='',help='optional path template with {model} and {seed}')
    ap.add_argument('--patch',type=int,default=40);ap.add_argument('--batch',type=int,default=4)
    ap.add_argument('--target-per-month',type=int,default=6);ap.add_argument('--donors-per-month',type=int,default=3)
    ap.add_argument('--threads',type=int,default=2);ap.add_argument('--rel-weight',type=float,default=.05)
    ap.add_argument('--loss-mode',default='mae',choices=['mae','anchor_guard','hotspot_balanced','guard_hotspot'])
    ap.add_argument('--loss-weight',type=float,default=.25)
    ap.add_argument('--hotspot-quantile',type=float,default=.8)
    args=ap.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads);torch.use_deterministic_algorithms(True)
    with np.load(args.data) as d:field,lat,lon,dates=[d[k] for k in ['field_linear','lat','lon','dates']]
    valid=np.isfinite(field)&(field>0);coverage=valid.mean((1,2))
    split_ranges={'train':('2024-01','2024-12'),'validation':('2025-01','2025-06'),'test':('2025-07','2025-12')}
    cases={k:[] for k in split_ranges};case_rows=[]
    for split,(begin,end) in split_ranges.items():
        months=pd.period_range(begin,end,freq='M')
        for period in months:
            prefix=str(period)
            targets=np.flatnonzero(np.char.startswith(dates,prefix)&(coverage>=.5))
            targets=evenly_spaced(targets,args.target_per_month if split=='train' else max(2,args.target_per_month//2))
            donor_prefix=f"2024-{period.month:02}"
            donors=np.flatnonzero(np.char.startswith(dates,donor_prefix)&(coverage>=.25)&(coverage<=.75))
            donors=evenly_spaced(donors,args.donors_per_month)
            for day in targets:
                for donor in donors:
                    c=make_case(field,dates,lat,lon,int(day),int(donor),split)
                    if c is not None:
                        cases[split].append(c)
                        case_rows.append({k:c[k] for k in ['date','donor_date','split','target_coverage','donor_coverage','hidden_fraction']})
        print(f'prepared {split}: {len(cases[split])} cases',flush=True)
    if min(map(len,cases.values()))==0:raise RuntimeError('Empty split')
    train_targets=np.concatenate([c['y'][c['miss']].numpy() for c in cases['train']])
    hotspot_threshold=float(np.quantile(train_targets,args.hotspot_quantile))
    save_csv(out/'cases_manifest.csv',case_rows)
    # Target leakage audit: hidden current targets do not participate in features.
    probe=cases['train'][0];day=int(np.flatnonzero(dates==probe['date'])[0]);donor=int(np.flatnonzero(dates==probe['donor_date'])[0])
    changed=field.copy();changed[day][probe['miss'][0].numpy()]*=100
    audit=make_case(changed,dates,lat,lon,day,donor,'train')
    assert (torch.equal(probe['xa'],audit['xa']) and torch.equal(probe['xb'],audit['xb'])
            and torch.equal(probe['xh'],audit['xh']))
    manifest=dict(version=VERSION,args=vars(args),data_sha256=sha256(args.data),python=platform.python_version(),
                  numpy=np.__version__,torch=torch.__version__,split_ranges=split_ranges,
                  input='visible current day + seven separate previous calendar days only; no future values',
                  labels='artificially hidden originally observed positive pixels only',
                  loss=dict(mode=args.loss_mode,weight=args.loss_weight,
                            hotspot_quantile=args.hotspot_quantile,hotspot_threshold_log10=hotspot_threshold,
                            threshold_source='training hidden labels only'),
                  limitation='natural gaps have no labels; point-center IQR grids; internal baselines are not published PCNN reproductions',
                  selection='minimum validation log10 MAE, including step-zero model state',
                  leakage_audit='PASS: hidden current targets x100 leaves xa, xb and xh bit-identical')
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    source=out/'source';source.mkdir()
    for name in ['research_v2/daily_temporal_benchmark.py','research_v2/benchmark.py','fusion_kit/fuse.py']:
        dst=source/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(name,dst)
    models=args.models.split(',');seeds=[int(x) for x in args.seeds.split(',')]
    history=[];selections=[]
    for kind in models:
        for seed in seeds:
            torch.manual_seed(seed);model=TemporalReconstructor(kind)
            if args.init_checkpoint:
                initial_path=Path(args.init_checkpoint.format(model=kind,seed=seed))
                model.load_state_dict(torch.load(initial_path,weights_only=True))
            opt=torch.optim.Adam(model.parameters(),lr=args.lr)
            rng=np.random.default_rng(9000+seed);best=validation(model,cases['validation'],args.patch);best_step=0;best_state=copy.deepcopy(model.state_dict());t0=time.monotonic()
            history.append(dict(model=kind,seed=seed,step=0,validation_mae_log10=best,training_reconstruction=float('nan'),training_auxiliary=float('nan'),training_reliability=float('nan')))
            for step in range(1,args.steps+1):
                model.train();aa=[];bb=[];hh=[];yy=[];mm=[]
                for _ in range(args.batch):
                    c=cases['train'][int(rng.integers(len(cases['train'])))]
                    i=int(rng.integers(field.shape[1]-args.patch+1));j=int(rng.integers(field.shape[2]-args.patch+1));sl=(slice(None),slice(i,i+args.patch),slice(j,j+args.patch))
                    aa.append(c['xa'][sl]);bb.append(c['xb'][sl]);hh.append(c['xh'][sl]);yy.append(c['y'][sl]);mm.append(c['miss'][sl])
                a,b,h,y,m=map(torch.stack,(aa,bb,hh,yy,mm));pred,alpha=model(a,b,h)
                if model.regime_loss is not None:
                    weighted=model.regime_loss(pred,y,m,a,b)
                    plain=(pred[m]-y[m]).abs().mean()
                    rec=.5*(weighted+plain) if kind == "temporal_mcb_mix" else weighted
                    aux=pred.new_zeros(())
                else:
                    rec,aux=adapted_regression_loss(pred,y,m,a[:,:1],args.loss_mode,
                                                    args.loss_weight,hotspot_threshold)
                eligible=m&(b[:,1:2]>.01)&((b[:,:1]-a[:,:1]).abs()>.005)
                rel=pred.new_zeros(())
                if eligible.any():
                    label=((b[:,:1]-y).abs()<(a[:,:1]-y).abs()).float()
                    rel=F.binary_cross_entropy(alpha[eligible],label[eligible])
                use_rel=(kind in ('plain_rel','local_rel','evidence_rel'))
                loss=rec+(args.rel_weight*rel if use_rel else 0)
                if not torch.isfinite(loss):raise FloatingPointError((kind,seed,step))
                opt.zero_grad();loss.backward();opt.step()
                if step%args.eval_every==0 or step==args.steps:
                    val=validation(model,cases['validation'],args.patch)
                    history.append(dict(model=kind,seed=seed,step=step,validation_mae_log10=val,training_reconstruction=float(rec),training_auxiliary=float(aux),training_reliability=float(rel)))
                    if val<best:best,best_step,best_state=val,step,copy.deepcopy(model.state_dict())
                    print(f'{kind} seed={seed} step={step}/{args.steps} val={val:.6f} best={best:.6f}@{best_step} elapsed={time.monotonic()-t0:.1f}s',flush=True)
                    save_csv(out/'training_history.csv',history)
            torch.save(best_state,out/f'{kind}_seed{seed}.pt')
            selections.append(dict(model=kind,seed=seed,best_step=best_step,validation_mae_log10=best,parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-t0))
            save_csv(out/'selections.csv',selections)
    rows=[]
    for c in cases['test']:
        baselines={'rbf':c['base'],'past7':c['temporal'], 'fixed_half':.5*(c['base']+c['temporal'])}
        for name,p in baselines.items():
            rows.append(dict(model=name,seed=-1,date=c['date'],donor_date=c['donor_date'],**score(p,None,c)))
    for s in selections:
        model=TemporalReconstructor(s['model']);model.load_state_dict(torch.load(out/f"{s['model']}_seed{s['seed']}.pt",weights_only=True));model.eval()
        for c in cases['test']:
            pred,alpha=tiled_predict(model,c,args.patch)
            rows.append(dict(model=s['model'],seed=s['seed'],date=c['date'],donor_date=c['donor_date'],**score(pred,alpha,c)))
        print(f"test completed: {s['model']} seed={s['seed']}",flush=True)
    save_csv(out/'test_cases.csv',rows)
    (out/'COMPLETE.json').write_text(json.dumps({'status':'complete','rows':len(rows)}),encoding='utf-8')
    print(f'COMPLETE: {out}',flush=True)


if __name__=='__main__':main()
