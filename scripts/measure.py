import numpy as np
p=np.load('praat.npz')
m,r,s=[p[k] for k in ('m','rms','strength')]
a=np.load('rm.npz')
n,c=[a[k][:len(m)] for k in ('m','score')]
valid=(r>-38)&(c>.18)&(s>.6)&(np.abs(m-n)<.5)
from scipy.ndimage import median_filter,binary_closing,binary_opening
from itertools import groupby
import csv
def runs(b):
 edges=np.flatnonzero(np.diff(np.r_[0,b.astype(int),0]))
 return edges.reshape(-1,2)
def name(k):return 'C C# D D# E F F# G G# A A# B'.split()[k%12]+str(k//12-1)
zones=[[0,len(n)/100]]
def generate():
 out=[]
 keep=np.zeros(len(n),bool)
 for a,b in zones:keep[round(100*a):round(100*b)]=True
 agree=(s>.52)&(abs(n-m)<.65)
 f=np.where(agree,n*.38+m*.62,n)
 v=keep&(n>=36)&(n<85)&(r>-39)&((c>.49)|((c>.15)&agree))
 v=binary_opening(v,np.ones(4))
 for a,b in runs(binary_closing(v,np.ones(13))):
  if b-a<11:continue
  idx=np.arange(a,b); good=v[idx]
  x=median_filter(np.interp(idx,idx[good],f[idx][good]),5)
  keys=np.arange(36,85)
  d=np.minimum(np.abs(x[:,None]-keys)**1.55,3.6)*np.where(good,1.,0.)[:,None]
  dp=d[0].copy()
  penalty=np.where(np.eye(len(keys)),0,6.7+1.9*np.minimum(np.abs(keys[:,None]-keys),3))
  hist=[]
  for row in d[1:]:
   cost=dp[:,None]+penalty
   hist.append(cost.argmin(axis=0));dp=cost.min(axis=0)+row
  path=[dp.argmin()]
  for row in hist[::-1]:path.append(row[path[-1]])
  vals=keys[path[::-1]]
  start=a
  for k,group in groupby(vals):
   end=start+len(list(group))
   j=np.arange(start,end)
   close=j[(np.abs(f[j]-k)<.90)&v[j]]
   if len(close)>=8 and end-start>=12 and (agree[close].sum()>=4 or c[close].mean()>.8):
    lo=max(start,close[0]-3);hi=min(end,close[-1]+4)
    if out and lo-out[-1][1]<=6 and out[-1][2]==k:out[-1][1]=hi
    else:out.append([lo,hi,k])
   start=end
 # Recover short, high-confidence notes rejected by the smoothing/minimum
 # duration gate. Require both independent estimators to agree, and never
 # overwrite a decoded event. Keep the existing review workflow.
 occupied=np.zeros(len(n),dtype=bool)
 for start,end,_ in out: occupied[start:end]=True
 key=np.rint(np.where(np.isfinite(n),n,0)).astype(int)
 recover=keep&~occupied&np.isfinite(m)&np.isfinite(n)&(key>=36)&(key<85)&(r>-46)&(c>=.80)&(s>=.65)&(np.abs(m-n)<=.35)&(np.abs(n-key)<=.35)&(np.abs(m-key)<=.45)
 extra=[]
 for k in np.unique(key[recover]):
  for lo,hi in runs(recover&(key==k)):
   if hi-lo<7: continue
   # Do not insert a second event immediately adjacent to a decoded
   # occurrence of the same note (unless syllable review splits it).
   if any(old_k==k and lo<=end+6 and hi>=start-6 for start,end,old_k in out):
    continue
   extra.append([int(lo),int(hi),int(k)])
 return sorted(out+extra,key=lambda event:event[0])
import json
from pathlib import Path
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
def get(f):return json.loads(Path(f).read_text(encoding='utf-8-sig')) if Path(f).exists() else []
manual={round(t*100) for t in get('syllables.json')}
auto={int(t+2) for t in find_peaks(-gaussian_filter1d(r,1.5),prominence=7,distance=12)[0] if not any(abs(t-j)<10 for j in manual)}
with open('events.csv','w',encoding='utf-8-sig',newline='') as file:
 w=csv.writer(file);w.writerow(['start','end','note','midi','Hz','agreement','boundary'])
 for a,b,k in get('seed.json') or generate():
  cuts=[a]
  for t in sorted(manual|auto):
   if t-cuts[-1]>=7 and b-t>=7:cuts.append(t)
  for lo,hi in zip(cuts,cuts[1:]+[b]):
   ii=np.arange(lo,hi)
   j=ii[(c[ii]>.15)&(abs(n[ii]-k)<1.1)]
   if len(j)<3:continue
   mid=float(np.median(n[j]));key=round(mid)
   w.writerow([lo/100,hi/100,name(key),key,round(440*2**((mid-69)/12),1),f'{valid[ii].mean():.0%}','note' if lo==a else 'syllable' if lo in manual else 'estimated'])
