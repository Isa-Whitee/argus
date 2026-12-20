# argus

a real-time vision HUD that runs on my macbook air, using my iphone as the camera.
it finds cars, people, traffic lights, signs and text, tracks them, and draws a
fighter-jet style overlay on top. everything runs locally, no cloud, no paid APIs.

named after argus panoptes, the giant from greek myth with a hundred eyes.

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

- read number plates
- identify people
- guess anyone's mood or weight
- control anything. it just watches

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
