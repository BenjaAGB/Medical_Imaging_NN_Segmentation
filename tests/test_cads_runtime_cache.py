"""CADS cache placement, using only synthetic pinned source and no model weights."""
import json,hashlib
from pathlib import Path
from Benchmarks.adapters.cads import module

def test_cads_preprocessor_executes_only_in_its_output_workspace(tmp_path):
    base=tmp_path/'checkpoint';relative='cads/dataset_utils/preprocessing.py';source=base/'source'/relative;source.parent.mkdir(parents=True)
    code="from pathlib import Path\ndef probe():\n p=Path(__file__).parents[2]/'cads/temp_results/probe.txt'\n p.parent.mkdir(parents=True,exist_ok=True)\n p.write_text('synthetic')\n return p\n"
    source.write_text(code);digest=hashlib.sha256(source.read_bytes()).hexdigest();(base/'download_manifest.json').write_text(json.dumps({'source_files':{relative:{'sha256':digest}}}))
    out=tmp_path/'prediction'/'upstream_runtime';m=module(base,relative,'synthetic_cads_prep',runtime_root=out);produced=m.probe()
    assert produced.is_relative_to(out) and produced.read_text()=='synthetic'
    assert not (base/'source/cads/temp_results').exists() and hashlib.sha256(source.read_bytes()).hexdigest()==digest
