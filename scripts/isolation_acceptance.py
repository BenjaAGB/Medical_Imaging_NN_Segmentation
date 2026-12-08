"""Copy executable project to unrelated path and prohibit reads of its old home."""
import argparse,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
from Functions.common import ROOT,write,repo_path
from scripts.check_github_safety import candidates
ENTRYPOINTS=['Dataset_Generation.inspect_dicom','Dataset_Generation.build_dataset','Dataset_Generation.validate_dataset','Evaluation.evaluate','Evaluation.evaluate_volume','Evaluation.compare_models','Evaluation.performance','Evaluation.visualize_prediction','Benchmarks.evaluate_pretrained','Benchmarks.compare_external','Inference.infer_dicom','Inference.reconstruct','DICOM.export_rtstruct','DICOM.verify_rtstruct','Training.train','scripts.setup_data','scripts.create_synthetic_demo','scripts.mini_overfit','scripts.package_repository','scripts.check_github_safety','scripts.isolation_acceptance','scripts.verify_release']

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='reports/isolation.json');p.add_argument('--forbid-root',type=Path,help='Optional broader origin to deny; default is this source repository');a=p.parse_args();home=Path(tempfile.mkdtemp(prefix='nnct_portable_'));target=home/'relocated';target.mkdir();commands=[]
    for source in candidates():
        out=target/source.relative_to(ROOT);out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,out)
    # Python audit hook denies old home; no runtime implementation knows an old path.
    hook=home/'hook';hook.mkdir();(hook/'sitecustomize.py').write_text("import os,sys\nfrom pathlib import Path\nforbidden=Path(os.environ['NNCT_FORBIDDEN_ROOT']).resolve()\ndef guard(event,args):\n if event=='open' and isinstance(args[0],(str,bytes,os.PathLike)):\n  p=Path(os.fsdecode(args[0])).resolve()\n  if p==forbidden or forbidden in p.parents:raise PermissionError('Isolation: read outside relocated project forbidden')\nsys.addaudithook(guard)\n")
    forbidden=repo_path(a.forbid_root).resolve() if a.forbid_root else ROOT
    if forbidden==target or forbidden in target.parents:raise ValueError('Forbidden origin also contains relocation target; choose another --forbid-root')
    env=os.environ.copy();env['NNCT_FORBIDDEN_ROOT']=str(forbidden);env['PYTHONPATH']=str(hook)+os.pathsep+str(target);env['PYTHONPYCACHEPREFIX']=str(home/'pycache');env['MPLCONFIGDIR']=str(target/'outputs/cache/matplotlib')
    def run(args):
        c=[sys.executable,*args];r=subprocess.run(c,cwd=target,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);commands.append(dict(command='python '+' '.join(args),returncode=r.returncode,tail=r.stdout[-2000:]));(home/f'command_{len(commands):02}.log').write_text(r.stdout)
        if r.returncode:raise RuntimeError('Isolation command failed; logs retained: '+str(home))
    try:
        run(['-c',"import os\nfrom pathlib import Path\ntry:\n Path(os.environ['NNCT_FORBIDDEN_ROOT'],'AGENTS.md').read_text()\nexcept PermissionError:\n print('Origin read blocked as required')\nelse:\n raise SystemExit('Isolation hook did not block origin')"])
        run(['main.py','--help'])
        for module in ENTRYPOINTS:run(['-m',module,'--help'])
        run(['main.py','--config','configs/train/smoke.yaml','--dry-run'])
        run(['-m','pytest','-q','tests'])
        run(['-m','scripts.create_synthetic_demo','--output','outputs/demo'])
        run(['-m','Dataset_Generation.build_dataset','--source','outputs/demo/originals','--output','Data/Procesados','--config','outputs/demo/build.yaml','--splits','outputs/demo/splits.json'])
        run(['-m','Dataset_Generation.validate_dataset','--root','Data/Procesados'])
        run(['main.py','--config','configs/train/smoke.yaml','--output','outputs/run'])
        run(['main.py','--resume','outputs/run/training_state.pth','--epochs','2','--output','outputs/run'])
        run(['main.py','--config','configs/train/smoke.yaml','--init-weights','outputs/run/best.pth','--output','outputs/run_init'])
        run(['main.py','--config','configs/train/smoke.yaml','--mode','2d','--model','pelvinext_a','--output','outputs/run_2d'])
        run(['main.py','--config','configs/train/smoke.yaml','--mode','3d','--patch-voxels','3','32','32','--output','outputs/run_3d'])
        run(['-m','Evaluation.evaluate','--checkpoint','outputs/run_3d/best.pth','--output','outputs/eval_3d','--split','val'])
        run(['-m','Inference.infer_dicom','--checkpoint','outputs/run_3d/best.pth','--dicom-dir','outputs/demo/originals/S003','--output','outputs/pred_3d'])
        run(['-m','Evaluation.evaluate','--checkpoint','outputs/run/best.pth','--output','outputs/eval','--split','val'])
        run(['-m','Inference.infer_dicom','--checkpoint','outputs/run/best.pth','--dicom-dir','outputs/demo/originals/S003','--output','outputs/pred'])
        run(['-m','DICOM.export_rtstruct','--prediction-dir','outputs/pred','--output','outputs/RT.dcm','--allow-partial'])
        run(['-m','DICOM.verify_rtstruct','--rtstruct','outputs/RT.dcm','--dicom-dir','outputs/demo/originals/S003','--prediction-dir','outputs/pred','--output','outputs/RT_verified.json'])
        write(a.output,dict(status='PASSED',relocated_directory=str(target),old_home_reads_denied=True,clinical_data_copied=False,commands=commands))
    except Exception:
        write(a.output,dict(status='FAILED',relocated_directory=str(target),commands=commands));raise
if __name__=='__main__':main()
