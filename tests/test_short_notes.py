import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def run_case(script,segments,seed=None):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d); size=160
        m=np.zeros(size); n=m.copy(); rms=np.full(size,-65.)
        strength=np.zeros(size); score=np.zeros(size)
        for lo,hi,key,level,conf,agreement in segments:
            m[lo:hi]=key+agreement;n[lo:hi]=key
            rms[lo:hi]=level; strength[lo:hi]=.95; score[lo:hi]=conf
        np.savez(root/'praat.npz',m=m,rms=rms,strength=strength)
        np.savez(root/'rm.npz',m=n,score=score)
        if seed is not None:
            import json
            (root/'seed.json').write_text(json.dumps(seed))
        subprocess.run([sys.executable,str(script)],cwd=root,check=True)
        with (root/'events.csv').open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

class ShortNotes(unittest.TestCase):
    def test_recover_isolated_nine_frame_note(self):
        rows=run_case(ROOT/'scripts/measure.py',[(5,35,60,-20,.95,0),(60,69,64,-20,.95,0),(100,130,67,-20,.95,0)])
        self.assertEqual([int(r['midi']) for r in rows],[60,64,67])
        note=rows[1]
        self.assertEqual((float(note['start']),float(note['end'])),(.60,.69))
    def test_do_not_recover_weak_disagreement_or_glitches(self):
        rows=run_case(ROOT/'scripts/measure.py',[(5,35,60,-20,.95,0),(50,59,64,-20,.35,0),(74,83,65,-20,.95,2),(96,100,66,-20,.95,0),(125,134,68,-60,.95,0)])
        self.assertEqual([int(r['midi']) for r in rows],[60])
    def test_seed_still_controls_review(self):
        rows=run_case(ROOT/'scripts/measure.py',[(10,30,60,-20,.95,0),(60,69,64,-20,.95,0)],seed=[[10,30,60]])
        self.assertEqual([int(r['midi']) for r in rows],[60])

if __name__=='__main__':
    unittest.main()
