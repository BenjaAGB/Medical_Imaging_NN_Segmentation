"""New 300dpi figures, shared physical array order, explicit TP/FP/FN colors."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from Training.indexed_data import ROIS
from Functions.visualization import confusion_rgba

def binary_preview(hu,gt,prob,valid,path,title):
    fig,axes=plt.subplots(1,5,figsize=(18,4));prediction=prob>=.5
    for ax in axes:ax.axis('off')
    for ax in axes[[0,1,2,4]]:ax.imshow(hu,cmap='gray',vmin=-160,vmax=240)
    if valid and gt.any():axes[1].contour(gt,levels=[.5],colors=['lime'])
    if prediction.any():axes[2].contour(prediction,levels=[.5],colors=['yellow'])
    axes[3].imshow(prob,cmap='magma',vmin=0,vmax=1);error,_=confusion_rgba(gt,prediction,valid);axes[4].imshow(error,interpolation='nearest')
    for ax,name in zip(axes,['CT HU','GT válida' if valid else 'GT desconocida','Predicción0.5','Probabilidad continua','TP magenta/FP rojo/FN azul']):ax.set_title(name)
    fig.suptitle(title+' · investigación, umbral fijo0.5');fig.tight_layout()
    for ext in ['png','svg']:fig.savefig(str(path)+'.'+ext,dpi=300)
    plt.close(fig)

def planar(hu,gt,prob,valid,path,title):
    fig,axes=plt.subplots(2,6,figsize=(21,8));binary=prob>=.5
    for k in range(6):
        for row in range(2):axes[row,k].imshow(hu,cmap='gray',vmin=-160,vmax=240);axes[row,k].axis('off')
        if valid[k]:
            if gt[k].any():axes[0,k].contour(gt[k],levels=[.5],colors=['lime'],linewidths=.7)
        else:axes[0,k].text(.5,.1,'GT NO EVALUABLE',transform=axes[0,k].transAxes,ha='center',color='orange')
        if binary[k].any():axes[0,k].contour(binary[k],levels=[.5],colors=['yellow'],linestyles='dashed',linewidths=.7)
        error,_=confusion_rgba(gt[k],binary[k],bool(valid[k]));axes[1,k].imshow(error,interpolation='nearest');axes[0,k].set_title(ROIS[k]);axes[1,k].set_title('TP magenta · FP rojo · FN azul' if valid[k] else 'Desconocida: no evaluada',fontsize=9)
    fig.suptitle(title+'\nGT verde, predicción amarilla discontinua (0.5); orientación original de la matriz CT; investigación');fig.tight_layout()
    for extension in ['png','svg']:fig.savefig(str(path)+'.'+extension,dpi=300)
    plt.close(fig)

def orthogonal(ct,gt,binary,valid,path,title,geometry):
    z,y,x=np.array(ct.shape)//2
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,image,pred in zip(axes,[ct[z],ct[:,y],ct[:,:,x]],[binary[:,z],binary[:,:,y],binary[:,:,:,x]]):
        ax.imshow(image,cmap='gray',vmin=-160,vmax=240)
        for k in range(6):
            if pred[k].any():ax.contour(pred[k],levels=[.5],colors=[plt.get_cmap('tab10')(k)],linewidths=.7)
        ax.axis('off')
    row,col=geometry['pixel_spacing_mm'];dz=float(np.median(np.diff(geometry['positions_mm'])))
    for ax,name,aspect in zip(axes,['Plano CT','Reforma normal/columna','Reforma normal/fila'],[row/col,dz/col,dz/row]):ax.set_title(name+' · rejilla física');ax.set_aspect(aspect)
    availability=np.asarray(valid,bool)
    handles=[plt.Line2D([],[],color=plt.get_cmap('tab10')(k),label=roi+(' · GT incompleta/no evaluable' if not availability[:,k].all() else '')) for k,roi in enumerate(ROIS)]
    fig.legend(handles=handles,loc='lower center',ncol=3,fontsize=7)
    fig.suptitle(title+' · predicción, no GT; normal positiva hacia abajo en reformateos');fig.tight_layout(rect=[0,.12,1,.92]);fig.savefig(str(path)+'.png',dpi=300);plt.close(fig)
