"""Check portable code, supplied private weights and saved acceptance evidence."""
import argparse,json
from Functions.common import ROOT,write,sha
from scripts.check_github_safety import check

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',default='reports/release_check.json');p.add_argument('--code-only',action='store_true');a=p.parse_args();safety=check();checks={'public_safety':safety['status']=='PASSED','training_only_main':(ROOT/'main.py').read_text().strip().endswith("main()")};errors=[]
 if not a.code_only:
  weight=ROOT/'checkpoints/baseline/best.pth';checks['baseline_sha256']=weight.is_file() and sha(weight)=='90bc89d60b4dc253d3c467aba15e446b70892db5e8463170adcd94136d140d6f'
  for file in ['baseline_equivalence.json','regenerated_equivalence.json','original_copy_integrity.json','historical_preservation.json','isolation_acceptance.json','rtstruct_P003.json','rtstruct_P086.json']:
   path=ROOT/'reports'/file
   if not path.is_file():errors.append(file+': missing');continue
   data=json.loads(path.read_text())
   if 'status' in data:checks[file]=data['status']=='PASSED'
   elif 'pixel_exact' in data:checks[file]=data['pixel_exact'] and data['different_pixels']==0
   else:checks[file]=all(v.get('probabilities_bitwise_equal') and v.get('different_binary_pixels')==0 for v in data.values())
 result=dict(status='PASSED' if all(checks.values()) and not errors else 'FAILED',checks=checks,errors=errors,clinical_validation=False);write(a.output,result);print(json.dumps(result,indent=2));raise SystemExit(result['status']!='PASSED')
if __name__=='__main__':main()
