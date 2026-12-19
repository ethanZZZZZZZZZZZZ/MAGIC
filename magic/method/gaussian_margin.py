"""Bidirectional old/new margins using the deployed two-center prototype scorer."""
import numpy as np
import torch
from torch.nn import functional as F

from magic.feature_calibration import _sampling_factors
from magic.multicenter import fit_two_centers, soft_scores
from magic.prototype_calibration import apply_scores


def natural_views(groups, codes, key):
    states = ('complete','hsi_only','lidar_only')
    parts, ids = [], []
    for state,(rows,out) in groups.items():
        keep = np.flatnonzero(codes[rows]==states.index(state))
        if len(keep):
            parts.append(out[key][keep.tolist()])
            ids.append(rows[keep])
    rows=np.concatenate(ids)
    assert np.array_equal(np.sort(rows),np.arange(len(codes)))
    return torch.cat(parts)[np.argsort(rows).tolist()]


def directional_losses(scores, y, source, prior_correct, old, margin):
    own=scores.gather(1,y[:,None]).flatten()
    real=source==2
    pseudo=(source==0)&prior_correct
    new_gap=margin+scores[:,:old].amax(1)-own
    old_gap=margin+scores[:,old:].amax(1)-own
    zero=scores.sum()*0.
    def average(gap,mask):
        return gap[mask].clamp_min(0).mean() if mask.any() else zero
    loss=.5*(average(new_gap,real)+average(old_gap,pseudo))
    counts=torch.stack([real.sum(),((new_gap>0)&real).sum(),pseudo.sum(),((old_gap>0)&pseudo).sum()])
    return loss,counts.detach()


class GaussianMargin:
    def __init__(self,bank,readout,affine,opts,spec,stage,device):
        self.opts=opts
        self.old=len(bank['means'])
        self.temp=spec['prototype_readout']['temperature']
        self.scale=spec['classifier']['scale']
        self.seed=spec['seed']
        self.gen=torch.Generator(device=device).manual_seed(opts['seed']+stage)
        self.affine=affine
        self.means=bank['means'].to(device)
        self.chol=_sampling_factors(bank,self.old).to(device)
        self.old_centers=readout['centers'].to(device)
        counts=readout['counts'].float().to(device)
        self.log_priors=(counts/counts.sum(1,keepdim=True)).log()
        self.counts=torch.zeros(4,dtype=torch.long,device=device)
        self.grad=None

    def refresh(self,x,y):
        # Use all current training features to define cluster assignments and priors.
        clusters=[];counts=[];device=self.means.device
        for c in y.unique(sorted=True).tolist():
            centers,info=fit_two_centers(x[y==c].numpy(),self.seed+c)
            clusters.append(centers);counts.append(info['counts'])
        self.centers=torch.stack(clusters).to(device)
        n=torch.tensor(counts,device=device,dtype=torch.float32)
        self.priors=(n/n.sum(1,keepdim=True)).log()

    def loss(self,groups,codes,y):
        z=natural_views(groups,codes,'features').float()
        unit=F.normalize(z,dim=1)
        local=y-self.old
        assignment=(self.centers[local]*unit.detach()[:,None,:]).sum(-1).argmax(1)
        cluster_id=local*2+assignment
        flat=self.centers.flatten(0,1)
        sums=torch.zeros_like(flat).index_add(0,cluster_id,unit)
        present=torch.bincount(cluster_id,minlength=len(flat))>0
        centers=torch.where(present[:,None],F.normalize(sums,dim=1),flat).reshape_as(self.centers)
        # Empty minibatch clusters retain the current epoch reference direction.
        n=self.opts['pseudo_per_class']
        with torch.no_grad():
            noise=torch.randn(self.old,n,z.shape[1],device=z.device,generator=self.gen)
            fake=(noise@self.chol.transpose(1,2)+self.means[:,None,:]).flatten(0,1)
            pseudo_y=torch.arange(self.old,device=z.device).repeat_interleave(n)
        x=torch.cat([z,fake])
        old_raw=soft_scores(x,self.old_centers,self.log_priors,self.temp,self.scale)
        old=apply_scores(old_raw,self.affine)
        new=soft_scores(x,centers,self.priors,self.temp,self.scale)
        labels=torch.cat([y,pseudo_y])
        source=torch.cat([torch.full_like(y,2),torch.zeros_like(pseudo_y)])
        loss,counts=directional_losses(torch.cat([old,new],dim=1),labels,source,
            old.detach().argmax(1)==labels,self.old,self.opts['margin_logits'])
        self.counts+=counts
        if self.grad is None and (counts[1]+counts[3]).item()>0:
            grad=torch.autograd.grad(loss,z,retain_graph=True)[0].norm().item()
            if grad>0:
                self.grad=grad
                print('GAUSSIAN_MARGIN_GRAD',self.old,grad,flush=True)
        return loss

    def audit(self, *, allow_inactive=False):
        if not allow_inactive:
            assert self.grad and self.counts[0]>0 and self.counts[2]>0
        return dict(gradient=self.grad,counts=self.counts.tolist(),margin_replay_rows=0)
