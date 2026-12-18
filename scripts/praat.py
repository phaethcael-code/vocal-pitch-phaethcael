import numpy as np, parselmouth as pm
from pathlib import Path
from scipy.io import wavfile
from scipy.signal import resample_poly
from scipy.ndimage import uniform_filter1d
root=Path.cwd()
sr,y=wavfile.read(root/'vox.wav')
y=resample_poly(y,160,441).astype('f')
np.save(root/'audio.npy',y)
t=np.arange(0,len(y),160)/16000
rms=10*np.log10(1e-12+uniform_filter1d(y.astype(float)**2,720)[::160])
s=pm.Sound(y,16000)
p=s.to_pitch_ac(time_step=.01,pitch_floor=85,pitch_ceiling=820,silence_threshold=.035,voicing_threshold=.49,octave_cost=.018)
a=p.selected_array
f=np.interp(t,p.xs(),a['frequency'])
strength=np.interp(t,p.xs(),a['strength'])
m=69+12*np.log2(np.maximum(f,1)/440)
np.savez(root/'praat.npz',m=m,rms=rms,strength=strength)
for i in range(0,len(t),1000):
 ix=slice(i,i+1000)
 valid=(m[ix]>35)&(strength[ix]>.57)&(rms[ix]>-42)
 z=m[ix][valid]
 print('%3d'%int(t[i]),len(z),np.percentile(z,[2,50,98]).round(1) if len(z) else '-','dB',np.round(np.percentile(rms[ix],[50,90])).astype(int))
