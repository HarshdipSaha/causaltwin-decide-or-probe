"""Transcode the Playwright recording and create a subtitle/transcript sidecar."""
import json
import shutil
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'deck/demo'


def timestamp(seconds):
    millis=round(seconds*1000)
    h,millis=divmod(millis,3600000);m,millis=divmod(millis,60000);s,ms=divmod(millis,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'


if __name__=='__main__':
    manifest=json.loads((OUT/'recording.json').read_text(encoding='utf-8'))
    duration=manifest['scenes'][-1]['end']
    if duration>300:
        raise SystemExit('Walkthrough exceeds the five-minute submission limit; do not publish it.')
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise SystemExit('ffmpeg is required to produce the MP4.')
    subprocess.run([ffmpeg,'-y','-ss',str(manifest['trim_start_s']),'-i',str(OUT/manifest['raw_video']),
                    '-t',str(duration),'-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(OUT/'CausalTwin_Walkthrough.mp4')],check=True,capture_output=True)
    subtitles=[]
    transcript=['# CausalTwin recorded walkthrough','',manifest['disclosure'],'',
                f'Source: {manifest["source_url"]}',f'Recorded commit: {manifest["repo_commit"]}',
                f'Duration: {duration:.1f} seconds. No voice track; captions are visible in the recording.','']
    for i,s in enumerate(manifest['scenes'],1):
        subtitles.extend([str(i),timestamp(s['start'])+' --> '+timestamp(s['end']),s['text'],''])
        transcript.append(f'- {s["start"]:.1f}–{s["end"]:.1f}s: {s["text"]}')
    (OUT/'walkthrough.srt').write_text('\n'.join(subtitles),encoding='utf-8')
    (OUT/'walkthrough.md').write_text('\n'.join(transcript)+'\n',encoding='utf-8')
    print('Built',OUT/'CausalTwin_Walkthrough.mp4',f'({duration:.1f} seconds)')
