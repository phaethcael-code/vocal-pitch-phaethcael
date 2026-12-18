"""Render reviewed events.csv with FFmpeg and libass. Run inside the analysis folder."""
import csv,sys,os,subprocess
from collections import Counter
from pathlib import Path
def ts(t):
 t=round(float(t)*100)
 return f'{t//360000}:{t//6000%60:02}:{t//100%60:02}.{t%100:02}'
ass="""[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: N,Georgia,88,&H00FFFFFF,&H00FFFFFF,&H340B0C10,&H78000000,0,-1,0,0,100,100,0,0,1,2,2,5,0,0,0,1
[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
counts=Counter()
with open('events.csv',encoding='utf-8-sig') as f:
 for a,b,n,k,hz,agreement,edge in list(csv.reader(f))[1:]:
  counts[n]+=1
  color=['E3CBA3','C9E0AB','9EDBF1','91BDF6','9CA3F5','F8BADA'][sum(int(k)>=v for v in [60,64,66,69,72])]
  prefix=f'Dialogue: 0,{ts(a)},{ts(b)},N,,0,0,0,,'
  ass+=prefix+r'{\pos(1125,531)\blur0.65\1c&H'+color+'&}'+n+'\n'
  ass+=prefix+r'{\pos(1125,605)\fs27\i0\blur0.45}'+f'{hz} Hz    × {counts[n]}\n'
Path('pitch.ass').write_text(ass,encoding='utf-8-sig')
subprocess.run([os.getenv('FFMPEG','ffmpeg'),'-nostdin','-v','error','-i',sys.argv[1],'-vf','fps=30,ass=pitch.ass','-c:v',os.getenv('ENCODER','libx264'),'-b:v','4M','-c:a','copy','-movflags','+faststart',sys.argv[2]],check=True)
