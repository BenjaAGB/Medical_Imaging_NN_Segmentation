"""Local research figures with fixed colors, explicit valid labels and no identifiers."""
from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from Training.indexed_data import ROIS


def curves(history,out):
    out=Path(out);epochs=[r['epoch'] for r in history]
    fig,axs=plt.subplots(1,2,figsize=(12,4));axs[0].plot(epochs,[r['train_loss'] for r in history],label='train');axs[0].plot(epochs,[r['val_loss'] for r in history],label='val')
    axs[0].set_ylabel('Loss');axs[0].legend()
    for k,c in enumerate(ROIS):axs[1].plot(epochs,[r[f'dice_{k}'] if r[f'dice_{k}'] is not None else np.nan for r in history],label=c)
    axs[1].set_ylim(0,1);axs[1].set_ylabel('Dice de slices GT positivas');axs[1].legend(fontsize=7)
    for ax in axs:ax.set_xlabel('Época')
    fig.tight_layout();fig.savefig(out/'curves.png',dpi=200);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for k,c in enumerate(ROIS):ax.plot(epochs,[r[f'iou_{k}'] if r[f'iou_{k}'] is not None else np.nan for r in history],label=c)
    ax.set_xlabel('Época');ax.set_ylabel('IoU GT positiva');ax.set_ylim(0,1);ax.legend(fontsize=7);fig.tight_layout();fig.savefig(out/'iou_curves.png',dpi=200);plt.close(fig)


def prediction_figure(sample,prob,path,title):
    x=sample['image'].numpy();gt=sample['target'].numpy().astype(bool);valid=sample['valid'].numpy();p=np.asarray(prob);pred=p>=.5
    z=x[len(x)//2];hu=sample['display_hu'].numpy() if 'display_hu' in sample else z*200+40
    active=[k for k in range(6) if valid[k] and (gt[k].any() or pred[k].any())]
    fig,axs=plt.subplots(2,3,figsize=(15,10))
    axs=axs.ravel()
    for ax in axs:ax.axis('off')
    for ax in [axs[0],axs[1],axs[2],axs[4]]:ax.imshow(hu,cmap='gray',vmin=-160,vmax=240)
    for k in active:
        color=plt.get_cmap('tab10')(k)
        if gt[k].any():
            axs[1].contour(gt[k],levels=[.5],colors=[color],linewidths=1)
            axs[4].contour(gt[k],levels=[.5],colors=[color],linewidths=1)
        if pred[k].any():
            axs[2].contour(pred[k],levels=[.5],colors=[color],linewidths=1)
            axs[4].contour(pred[k],levels=[.5],colors=[color],linewidths=1,linestyles='dashed')
    positive=[k for k in range(6) if valid[k] and gt[k].any()];k=positive[0] if positive else int(np.flatnonzero(valid)[0]) if valid.any() else 0
    axs[3].imshow(p[k],cmap='magma',vmin=0,vmax=1)
    error,_=confusion_rgba(gt[k],pred[k],bool(valid[k]))
    axs[5].imshow(hu,cmap='gray',vmin=-160,vmax=240);axs[5].imshow(error,interpolation='nearest')
    if not valid[k]:axs[5].text(.5,.5,'NO EVALUABLE',transform=axs[5].transAxes,ha='center',color='orange')
    for ax,label in zip(axs,['CT HU [-160,240]','GT válida por ROI','Predicción umbral 0.5',f'Probabilidad {ROIS[k]}','GT continua / predicción discontinua',f'{ROIS[k]}: TP magenta / FP rojo / FN azul']):ax.set_title(label)
    handles=[plt.Line2D([],[],color=plt.get_cmap('tab10')(k),label=c+(' (ignorada)' if not valid[k] else '')) for k,c in enumerate(ROIS)]
    fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=8)
    fig.suptitle(title+' · sin validación clínica',fontsize=12);fig.tight_layout(rect=[0,.055,1,.96]);fig.savefig(path,dpi=180);plt.close(fig)


def confusion_rgba(gt,pred,valid=True,alpha=.75):
    """Single-ROI disjoint confusion classes; unknown is never true background."""
    g=np.asarray(gt,bool);p=np.asarray(pred,bool)
    if g.shape!=p.shape or g.ndim!=2:raise ValueError('Expected matching binary HxW masks')
    rgba=np.zeros((*g.shape,4),np.float32)
    if not valid:
        rgba[:]=[.5,.5,.5,.35]
        return rgba,{'TP':None,'FP':None,'FN':None,'TN':None,'dice':None,'iou':None,'evaluable':False}
    tp=g&p;fp=~g&p;fn=g&~p;tn=~g&~p
    rgba[tp]=[1,0,1,alpha];rgba[fp]=[1,0,0,alpha];rgba[fn]=[0,0,1,alpha]
    a,b,c,d=[int(m.sum()) for m in [tp,fp,fn,tn]]
    return rgba,{'TP':a,'FP':b,'FN':c,'TN':d,'dice':2*a/(2*a+b+c) if g.any() else None,'iou':a/(a+b+c) if g.any() else None,'evaluable':True}


def _confusion_legend(fig):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color='magenta',label='TP: GT ∩ predicción'),Patch(color='red',label='FP'),Patch(color='blue',label='FN'),Patch(facecolor='none',edgecolor='gray',label='TN: transparente'),Patch(facecolor='gray',hatch='///',label='NO EVALUABLE')],loc='lower center',ncol=5,fontsize=9)


def roi_confusion_figure(sample,prob,path,title,roi=0,threshold=.5):
    """Six panels for ONE ROI: CT/contours, GT, binary, confusion, p, counts."""
    k=ROIS.index(roi) if isinstance(roi,str) else int(roi)
    hu=sample['display_hu'].numpy();gt=sample['target'][k].numpy()>.5;p=np.asarray(prob)[k];pred=p>=threshold;valid=bool(sample['valid'][k])
    rgba,counts=confusion_rgba(gt,pred,valid)
    fig,axs=plt.subplots(2,3,figsize=(15,9));axes=axs.ravel()
    for ax in axes:ax.axis('off')
    for ax in [axes[0],axes[3]]:ax.imshow(hu,cmap='gray',vmin=-160,vmax=240)
    if valid:
        if gt.any():axes[0].contour(gt,levels=[.5],colors=['lime'],linewidths=1.2)
        if pred.any():axes[0].contour(pred,levels=[.5],colors=['cyan'],linewidths=1.2,linestyles='dashed')
        axes[1].imshow(gt,cmap='gray',vmin=0,vmax=1);axes[2].imshow(pred,cmap='gray',vmin=0,vmax=1)
    else:
        for ax in [axes[0],axes[1],axes[2],axes[3]]:
            ax.patch.set_hatch('///');ax.text(.5,.5,'NO EVALUABLE',transform=ax.transAxes,ha='center',color='orange',weight='bold')
    axes[3].imshow(rgba,interpolation='nearest');im=axes[4].imshow(p,cmap='magma',vmin=0,vmax=1);fig.colorbar(im,ax=axes[4],fraction=.035)
    text='NO EVALUABLE\nloss_valid=False' if not valid else '\n'.join([f'{n}: {counts[n]:,} píxeles' for n in ['TP','FP','FN','TN']]+[f"Dice: {counts['dice']:.6f}" if counts['dice'] is not None else 'Dice: N/A (GT negativa verificada)',f"IoU: {counts['iou']:.6f}" if counts['iou'] is not None else 'IoU: N/A'])
    axes[5].text(.05,.9,text,va='top',fontsize=13,transform=axes[5].transAxes)
    for ax,label in zip(axes,['CT + GT continua / pred. discontinua','GT válida','Máscara predicha',f'TP magenta / FP rojo / FN azul · {ROIS[k]}',f'Sigmoid: umbral ≥{threshold}','Conteos de un ROI válido']):ax.set_title(label,fontsize=10)
    fig.suptitle(title+' · '+ROIS[k]+' · investigación, sin validación clínica');_confusion_legend(fig);fig.tight_layout(rect=[0,.06,1,.96]);fig.savefig(path,dpi=300);plt.close(fig)
    return counts


def per_roi_confusion_figure(sample,prob,path,title,threshold=.5):
    fig,axes=plt.subplots(2,3,figsize=(16,10));hu=sample['display_hu'].numpy();allcounts=[]
    for k,ax in enumerate(axes.flat):
        gt=sample['target'][k].numpy()>.5;pred=np.asarray(prob)[k]>=threshold;valid=bool(sample['valid'][k]);rgba,counts=confusion_rgba(gt,pred,valid);allcounts.append(counts)
        ax.imshow(hu,cmap='gray',vmin=-160,vmax=240);ax.imshow(rgba,interpolation='nearest');ax.axis('off')
        if not valid:ax.patch.set_hatch('///');ax.text(.5,.5,'NO EVALUABLE',transform=ax.transAxes,ha='center',color='orange',weight='bold')
        desc=f"TP {counts['TP']} / FP {counts['FP']} / FN {counts['FN']}" if valid else 'NO EVALUABLE'
        ax.set_title(ROIS[k]+'\n'+desc,fontsize=10)
    _confusion_legend(fig);fig.suptitle(title+' · mapas separados por ROI');fig.tight_layout(rect=[0,.06,1,.95]);fig.savefig(path,dpi=300);plt.close(fig)
    return allcounts
