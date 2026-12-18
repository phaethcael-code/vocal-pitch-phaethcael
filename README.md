---
name: vocal-pitch-phaethcael
description: Measure sung notes, split repeated pitches by lyric articulation, and overlay live pitch on performance video. 歌曲音高测量、逐字计数、音名视频。
---
Install requirements.txt and FFmpeg. Use one clean working folder per song. Put Kim_Vocal_2.onnx and rmvpe.onnx there from the original providers, respecting model terms. Extract stereo mix.wav at 44100 Hz using FFmpeg. Run scripts/sep.py, praat.py, rm.py and measure.py in that order using absolute script paths from that folder.
Listen to vox.wav. Supply syllables.json as a list of onset seconds per sung syllable. Optional seed.json is a list of reviewed [start_centiseconds,end_centiseconds,midi] rows. Re-run measure.py. Inspect events.csv for inferred energy dips (estimated) and remove false splits on vibrato. Verify repeated attacks, silence and octave errors. No scoring. For duets use independent vocal stems or a polyphonic estimator with manual singer verification. Never label a dominant melody as two singers.
Run render.py input.mp4 output.mp4. Check sync and duration. Keep recordings, lyrics, weights and singer identities outside public code.

Models (not included): https://huggingface.co/aaatmy/uvr-mdx-net-onnx and https://huggingface.co/lj1995/VoiceConversionWebUI
