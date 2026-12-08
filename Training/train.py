"""Public training CLI. Dataset/evaluation/inference/DICOM are separate programs."""
import argparse,json,sys,datetime
from pathlib import Path
from Functions.config import resolve,create_model,channels,ALIASES,NORMALIZATIONS
from Functions.common import ROOT,repo_path,reject_output,write,sha

def parser():
    p=argparse.ArgumentParser(description='Entrenamiento EXCLUSIVO de U-Net5 y PelviNeXt-A/C; investigación')
    p.set_defaults(routine='train',checkpoint=None,model_config=None)
    p.add_argument('--config',type=Path);p.add_argument('--preset',choices=['baseline_unet5_25d']);p.add_argument('--model',choices=list(ALIASES));p.add_argument('--mode',choices=['2d','2_5d','3d']);p.add_argument('--normalization',choices=NORMALIZATIONS);p.add_argument('--windows',nargs=4,type=float);p.add_argument('--window-center',type=float);p.add_argument('--window-width',type=float);p.add_argument('--stats-json',type=Path)
    p.add_argument('--augmentation',choices=['none','rotation','translation','scale']);p.add_argument('--rotation-degrees',type=float);p.add_argument('--rotation-probability','--augmentation-probability','--translation-probability','--scale-probability',dest='augmentation_probability',type=float);p.add_argument('--translation-fraction',type=float);p.add_argument('--scale-min',type=float);p.add_argument('--scale-max',type=float)
    p.add_argument('--loss',choices=['bce','bce_dice','weighted_bce_dice']);p.add_argument('--bce-weight',type=float);p.add_argument('--dice-weight',type=float);p.add_argument('--sampling',choices=['natural','mixed','stratified']);p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--lr',type=float);p.add_argument('--weight-decay',type=float);p.add_argument('--seed',type=int);p.add_argument('--device');p.add_argument('--precision',choices=['auto','fp32','bf16','fp16']);p.add_argument('--num-workers',type=int);p.add_argument('--early-stopping-patience',type=int);p.add_argument('--grad-clip',type=float);p.add_argument('--base-channels',type=int);p.add_argument('--max-channels',type=int);p.add_argument('--patch-voxels',type=int,nargs=3)
    p.add_argument('--dataset-root',type=Path);p.add_argument('--output',type=Path);p.add_argument('--output-root',type=Path);p.add_argument('--run-id');g=p.add_mutually_exclusive_group();g.add_argument('--resume',type=Path);g.add_argument('--init-weights',type=Path);p.add_argument('--dry-run',action='store_true');p.add_argument('--steps-per-epoch',type=int);p.add_argument('--validation-batches',type=int);p.add_argument('--limit-samples',type=int)
    return p

def main(argv=None):
    p=parser()
    if argv is None and len(sys.argv)==1:p.print_help();return
    a=p.parse_args(argv)
    try:
        for k,v in vars(a).items():
            if isinstance(v,Path):setattr(a,k,repo_path(v))
        c,_=resolve(a);root=repo_path(c['dataset_root']);output=a.output or (a.output_root or ROOT/'outputs/runs')/(a.run_id or c['model']+'_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
        out=reject_output(output,bool(a.resume))
        if a.init_weights:
            from Functions.config import validate_checkpoint
            validate_checkpoint(c,a.init_weights)
        if a.dry_run:
            import torch
            torch.set_num_threads(4);model=create_model(c);shape=[1,channels(c),3,64,64] if c['mode']=='3d' else [1,channels(c),128,128]
            with torch.inference_mode():y=model(torch.zeros(shape))
            print(json.dumps(dict(dry_run=True,config=c,input_shape=shape,output_shape=list(y.shape),parameters=sum(v.numel() for v in model.parameters()),output=str(out.relative_to(ROOT)) if out.is_relative_to(ROOT) else str(out),files_written=False),indent=2));return
        if not (root/'validation.json').is_file():raise ValueError('Build and independently validate the processed dataset first')
        from Functions.resources import guard_device
        guard_device(c['device'])
        from Training.engine import train
        result=train(c,root,out,a.resume,a.init_weights);write(out/'cli_manifest.json',dict(command=sys.argv,config=c,result=result,training_only=True));print(json.dumps(result,indent=2))
    except (ValueError,OSError,RuntimeError,ArithmeticError) as e:p.exit(2,f'Error: {e}\n')
if __name__=='__main__':main()
