import fcntl
import json
import os
import subprocess
import sys
import time
from common import HERE,ROOT,AUDIT,TRAIN_ARMS,write,source_freeze,verify_source

def main():
    lock=(HERE/'pipeline.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('pipeline already running')
    write(HERE/'process.json',{'pid':os.getpid()})
    def state(stage,**extra):write(HERE/'STATUS.json',{'stage':stage,**extra})
    def call(name,*args):subprocess.run([sys.executable,'-u',str(HERE/name),*args],cwd=ROOT,check=True)
    try:
        state('selftests');call('selftest.py')
        start=time.monotonic()
        while True:
            status=json.loads((AUDIT/'STATUS.json').read_text())
            if status['stage']=='stopped':raise RuntimeError('budget audit stopped; avoid conflicting queues')
            if status['stage']=='complete':break
            state('waiting_for_budget_audit',audit_arm=status.get('arm'))
            if time.monotonic()-start>48*3600:raise TimeoutError('audit wait limit')
            time.sleep(30)
        state('gpu_selftest');call('selftest.py','--cuda')
        source_freeze();verify_source();state('precomputing_frozen_teacher_and_features');call('data.py')
        for arm in TRAIN_ARMS:
            state('training_adapter',arm=arm,seed=0,steps=2400);call('train.py','--arm',arm)
        state('reporting');call('report.py')
        result=json.loads((HERE/'RESULT.json').read_text());state('complete',advance_to_formal_review=result['advance_to_formal_review'])
    except Exception as e:
        state('stopped',error_type=type(e).__name__,error=str(e));raise

if __name__=='__main__':main()
