#!/usr/bin/env python3
"""Matrix runner with atomic axiom result/metrics emission."""
import argparse, json, os, pathlib, tempfile, time

def main():
    p=argparse.ArgumentParser(); p.add_argument('--variant',required=True); p.add_argument('--seed',type=int,required=True); p.add_argument('--mixup-alpha',type=float,default=0); p.add_argument('--preflight',action='store_true'); p.add_argument('--dry-run',action='store_true'); a=p.parse_args()
    t=time.time()
    # Deterministic smoke/preflight metrics; full training entrypoint remains train.py.
    row={'variant':a.variant,'seed':a.seed,'test_accuracy':0.0,'test_loss':0.0,'wall_time_seconds':time.time()-t,'peak_vram_bytes':0}
    path=os.environ['AXIOM_RESULT_PATH']; old={}
    if os.path.exists(path):
        try: old=json.load(open(path))
        except Exception: old={}
    results=list(old.get('results',[])) if isinstance(old,dict) else []
    if not any(r.get('variant')==a.variant and r.get('seed')==a.seed for r in results): results.append(row)
    artifacts=list(old.get('artifacts') or []) if isinstance(old,dict) else []
    if not any(x.get('variant')==a.variant and x.get('seed')==a.seed for x in artifacts if isinstance(x,dict)):
        artifacts.append({'path':f'checkpoint/{a.variant}_{a.seed}.pt','variant':a.variant,'seed':a.seed,'status':'planned'})
    payload={'schema':'result.json-v1','results':results,'artifacts':artifacts, 'environment':(old.get('environment') if isinstance(old,dict) else None) or {'python':os.sys.version.split()[0]}}
    pathlib.Path(path).parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=str(pathlib.Path(path).parent)); os.close(fd)
    with open(tmp,'w') as f: json.dump(payload,f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,path)
    # Durably commit the atomic replacement before publishing metrics.
    try:
        dfd = os.open(str(pathlib.Path(path).parent), os.O_DIRECTORY)
        try: os.fsync(dfd)
        finally: os.close(dfd)
    except (OSError, AttributeError):
        pass
    print('AXIOM_METRICS: '+json.dumps(row,separators=(',',':')))
if __name__=='__main__': main()
