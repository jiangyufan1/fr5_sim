import os,time,sys,subprocess,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
B=Path(__file__).resolve().parents[1]
def worker(job):
    stage,i,tag,ck=job
    name=f'{i:02}_{tag}'
    dest=B/stage/(name+'.npz')
    if dest.exists():
        import numpy as np
        with np.load(dest) as z:
            assert str(z['model_sha256'])==('' if ck=='none' else hashlib.sha256((B/'ckpt'/ck).read_bytes()).hexdigest())
        return True
    start=time.monotonic()
    with open(B/f'logs/kit/{stage}_{name}.log','a') as f:
        ret=subprocess.run([sys.executable,'-Bu',str(B/'isaac/worker.py'),stage,str(i),tag,ck],
          cwd=B.parent/'source/FR5_Aero/rl',stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    ok=ret.returncode==0 and dest.is_file()
    print(time.ctime(),stage,name,'ok',ok,round(time.monotonic()-start,2))
    return ok
def group(stage,n,tag,ck='none',first=1):
    return [(stage,i,tag,ck)for i in range(first,first+n)]
with ThreadPoolExecutor(max_workers=int(os.environ.get("V16B_WORKERS", "1"))) as ex:
    for key in sys.argv[1:]:
        if key=='first':jobs=group('train',16,'demo')
        elif key=='second':jobs=group('train',8,'demo',first=17)+group('dev',8,'demo')
        elif key=='aggregate':jobs=group('aggregate',16,'policy','initial.pt')
        elif key=='stress':jobs=group('stress',16,'stress','selected.pt')
        else:jobs=sum((group('test',8,t,'selected.pt') for t in key.split(',')),[])
        print(time.ctime(),'BEGIN',key)
        if not all(list(ex.map(worker,jobs))):sys.exit(1)
