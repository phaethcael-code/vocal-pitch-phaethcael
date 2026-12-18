from pathlib import Path
import time
import numpy as np,onnxruntime as ort
from scipy.fft import rfft
from scipy.signal.windows import hann
root=Path.cwd()
y=np.load(root/'audio.npy')
f=np.linspace(0,8000,513)
p=np.geomspace(730,8700,130)-700
left=(f-p[:-2,None])/np.diff(p)[:-1,None]
right=(p[2:,None]-f)/np.diff(p)[1:,None]
b=(np.maximum(0,np.minimum(left,right))*2/(p[2:]-p[:-2])[:,None]).astype('f')
z=np.lib.stride_tricks.sliding_window_view(np.pad(y,(512,512),mode='reflect'),1024)[::160]
mel=np.log(np.maximum(b@np.abs(rfft(z*hann(1024,sym=False).astype('f'))).T,1e-5))
o=ort.SessionOptions();o.intra_op_num_threads=6
s=ort.InferenceSession(str(root/'rmvpe.onnx'),o)
a=[]; t=time.time()
for i in range(0,mel.shape[1],1280):
 start=max(0,i-64); end=min(mel.shape[1],i+1344)
 x=mel[:,start:end]
 x=np.pad(x,((0,0),(0,-x.shape[-1]%32)))
 pred=s.run(None,{'input':x[None]})[0][0]
 a.append(pred[i-start:min(i+1280,end)-start])
 if i%5120==0:print(i,time.time()-t,flush=True)
a=np.concatenate(a,axis=0)
q=np.clip(np.argmax(a,axis=-1)[:,None]+np.arange(-4,5),0,359)
w=np.take_along_axis(a,q,axis=-1)
c=(w*q).sum(axis=-1)/w.sum(axis=-1)*20+1997.3794084376191
m=69+12*np.log2(10/440)+c/100
np.savez(root/'rm.npz',m=m,score=a.max(axis=1))
print(len(m),time.time()-t)
