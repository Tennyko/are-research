"""Simulated continuous audio; no sound device or real HR required."""
import json
import time
import numpy as np
import tstretch


def check():
    results=[]
    for sr in (22050,44100,48000):
        for block in (512, int(sr*.5)):
            st=tstretch.RealtimeStretcher(sr)
            n=0; elapsed=[]; budget=[]
            rates=np.r_[np.linspace(1,.75,60),np.linspace(.75,1.1,60),np.linspace(1.1,1,60)]
            for rate in rates:
                x=(.1*np.sin(2*np.pi*440*(n+np.arange(block))/sr)).astype('float32')
                n+=block
                start=time.perf_counter(); y=st.feed(x,float(rate));elapsed.append(time.perf_counter()-start)
                budget.append(len(y)/sr)
                assert len(y)==round(block/rate) and np.all(np.isfinite(y))
            result=dict(sr=sr,block=block,blocks=len(rates),underruns=st.underruns,
                        max_compute_ms=1000*max(elapsed),compute_audio_ratio=sum(elapsed)/sum(budget),
                        deadline_misses=sum(a>b for a,b in zip(elapsed,budget)),
                        initial_buffer_ms=1000*st.latency_samples/sr,final_buffer_samples=len(st._fifo))
            results.append(result)
    print(json.dumps(results,indent=2))
    assert all(r['underruns']==0 for r in results), 'Output shortages: not ready for production'
    print('PASS continuous dynamic-rate smoke check (not perceptual/end-to-end latency validation)')


if __name__=='__main__':
    check()
