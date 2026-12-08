import torch
import torch.nn.functional as F

def masked_loss(z,y,v,c,fov=None):
    mask=v.bool()
    while mask.ndim<z.ndim:mask=mask[...,None]
    mask=mask.expand_as(z)
    if fov is not None:mask=mask&fov.bool()
    x=torch.where(mask,z.float(),0);g=torch.where(mask,y.float(),0)
    weight=None
    if c['loss']=='weighted_bce_dice':weight=torch.tensor(c['pos_weight'],device=z.device).view(6,*([1]*(z.ndim-2)))
    bce=(F.binary_cross_entropy_with_logits(x,g,reduction='none',pos_weight=weight)*mask).sum()/mask.sum().clamp_min(1)
    if c['loss']=='bce':return bce
    axes=tuple(range(2,z.ndim));p=x.sigmoid()*mask;dice=(2*(p*g).sum(axes)+1)/((p+g).sum(axes)+1);active=mask.flatten(2).any(2)
    return c['bce_weight']*bce+c['dice_weight']*((1-dice)*active).sum()/active.sum().clamp_min(1)

