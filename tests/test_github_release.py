"""Synthetic publication-safety regression tests, never clinical fixtures."""
import shutil,subprocess
import pytest
from Functions.common import ROOT
from scripts.check_github_safety import check

@pytest.mark.parametrize('filename',['unapproved.ckpt','unapproved.safetensors','patient_preview.png'])
def test_unapproved_weights_and_images_rejected(tmp_path,filename):
    (tmp_path/filename).write_bytes(b'SYNTHETIC NOT A PATIENT')
    result=check(tmp_path)
    assert result['status']=='FAILED' and result['errors']

def test_gitignore_covers_private_formats_without_creating_data(tmp_path):
    if not shutil.which('git'):pytest.skip('Git unavailable; publication integration test')
    subprocess.run(['git','init','-q',str(tmp_path)],check=True)
    shutil.copyfile(ROOT/'.gitignore',tmp_path/'.gitignore')
    paths=['Data/Originales/SYNTHETIC.dcm','Data/Procesados/array.npy','checkpoints/demo/best.pth','outputs/example.png','reports/private.json','leaked.ckpt','leaked.safetensors','.env','cache/example.txt']
    r=subprocess.run(['git','-C',str(tmp_path),'check-ignore','--stdin'],input='\n'.join(paths)+'\n',text=True,capture_output=True)
    assert r.returncode==0 and set(r.stdout.splitlines())==set(paths)
