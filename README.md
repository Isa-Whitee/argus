# argus

a real-time vision HUD that runs on my macbook air, using my iphone as the camera.
it finds cars, people, traffic lights, signs and text, tracks them, and draws a
fighter-jet style overlay on top. everything runs locally by default.
there's an optional claude layer (`--ask-claude`) that goes online and uses API credits, but it's off unless you turn it on.

named after argus panoptes, the giant from greek myth with a hundred eyes.

![argus running on a rainy seattle street](media/demo.gif)

this is argus overlaid on someone else's footage for now:
["Seattle Rainy Day Walk in Downtown"](https://www.youtube.com/watch?v=GCQfnkvvPGQ) by
[4K Nature and City Walks](https://www.youtube.com/@4KNatureandCityWalks) on youtube. all credit for the video goes to them.
30 second clip [here](media/demo_seattle.mp4). i'll be adding my own footage soon.

## what it does

- detects 80 kinds of objects with YOLO on the neural engine, plus ~4,500 more with an open-vocab model
- tracks each one with an ID (kalman filter + hungarian matching) so it knows what's moving, which way, and how long something's been stopped
- reads traffic lights (red / yellow / green), text and signs
- names the car make when it's close and clear enough ("SUBARU CAR"), and the color
- pose skeletons and posture for people
- **focus mode** only labels the stuff that matters instead of putting a box on every pole and window
- logs every session to sqlite and turns it into a little html dashboard

runs at about 30 fps on an M2 air (~13 ms per frame).

## what it won't do

- Won't do anything unethical so don't get any bright (or dim in this case) ideas.

## running it

needs a mac with apple silicon and python 3.11 to 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
argus hud -s iphone
```

run it from the Terminal app the first time so macOS asks for camera access.
model weights download on first run.

other stuff:

```bash
argus hud -s some_video.mp4 --loop   # run it on a recorded video instead
argus report                         # dashboard for the last session
argus sessions                       # list past sessions
```

keys in the HUD: `A` focus/all, `R` record, `S` snapshot, `F` fullscreen, `Q` quit.

## tests

```bash
pytest
```
