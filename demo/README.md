# Demo source

The editable HyperFrames composition uses local media from scripts/browser.py. The MP4 delivery and generated inputs are excluded from version control. To re-create the assets from a fresh run, from the repository root run the following.

```sh
mkdir -p demo/assets
cp evidence/input.wav evidence/answer-1-0.wav demo/assets/
ffmpeg -i evidence/run.webm -c:v libx264 -crf 15 -pix_fmt yuv420p demo/assets/session.mp4
```

Re-align the audio starts in index.html and step highlights in compositions/steps.html to the new run. The checked-in timing corresponds to the original 9.8 second cut. Use HyperFrames 0.10.43 at 1920 x 1080, 30 fps.
