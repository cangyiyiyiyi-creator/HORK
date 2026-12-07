import argparse
import fcntl
import json
import os
import subprocess
import sys
from common import HERE, ROOT, ARMS, write, freeze, verify_freeze

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    lock=(HERE/'pipeline.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('pipeline already running')
    write(HERE/'process.json',{'pid':os.getpid()})
    def state(stage,**extra):write(HERE/'STATUS.json',{'stage':stage,**extra})
    def call(script,*args):subprocess.run([sys.executable,'-u',str(HERE/script),*args],cwd=ROOT,check=True)
    try:
        state('synthetic_selftests');call('selftest.py')
        state('preparing_full_shared_cases');call('data.py')
        state('real_cache_selftests');call('selftest.py','--cache')
        freeze();verify_freeze();state('prepared_and_frozen')
        if a.prepare_only:return
        for arm in ARMS:
            state('training',arm=arm,seed=0,max_steps=4800,patience=4)
            call('train.py','--arm',arm)
        state('reporting');call('report.py')
        result=json.loads((HERE/'RESULT.json').read_text())
        state('complete',advance_to_multiseed_planning=result['advance_to_multiseed_planning'])
    except Exception as e:
        state('stopped',error_type=type(e).__name__,error=str(e));raise

if __name__=='__main__':main()
