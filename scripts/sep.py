import numpy as np,onnxruntime as ort,time
from scipy.io import wavfile
from scipy.signal.windows import hann
from scipy.fft import rfft,irfft
from pathlib import Path
root=Path.cwd()
o=ort.SessionOptions();o.intra_op_num_threads=8;o.inter_op_num_threads=1
s=ort.InferenceSession(str(root/'Kim_Vocal_2.onnx'),o)
fs,a=wavfile.read(root/'mix.wav')
assert fs==44100
a=a.T.astype('f')/32768
n=7680; hop=1024;L=hop*255; pad=hop*25; step=L-pad*2
win=hann(n,sym=False).astype('f')
norm=np.zeros(L+n,'f')
for i in range(256):norm[hop*i:hop*i+n]+=win**2
out=np.zeros(a.shape[-1],'f')
src=np.pad(a,((0,0),(pad+n//2,L+n)))
start=time.time()
for k in range(0,len(out),step):
 x=src[:,k:k+L+n]
 z=rfft(np.lib.stride_tricks.sliding_window_view(x,n,axis=1)[:,::hop,:]*win,axis=-1)
 z=z[:,:,:3072].transpose(0,2,1)
 v=np.stack([z.real,z.imag],axis=1).reshape(1,4,3072,256)
 v[:,:,:3,:]=0
 y=s.run(None,{'input':np.ascontiguousarray(v)})[0][0]
 w=(y[0]+y[2]+1j*(y[1]+y[3]))*.5
 f=irfft(w.T,n=n,axis=-1)*win
 buf=np.zeros(n+L,'f')
 for i,row in enumerate(f):buf[i*hop:i*hop+n]+=row
 buf=buf/(norm+1e-8)
 l=min(step,len(out)-k)
 out[k:k+l]=buf[n//2+pad:n//2+pad+l]
 if k//step%8==0 or k+l==len(out):
  print(round((k+l)/fs,2),time.time()-start,flush=True)
  wavfile.write(root/'vox.wav',fs,out[:k+l])
