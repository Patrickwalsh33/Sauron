# How Sauron tracks the ball

Sauron detects the padel ball in each camera and fits a 3D flight path to the observations from both cameras. The fitted path lets the judge estimate where the ball was when the player hit it.

## What is implemented

1. **Detect the ball in each frame.** The OpenCV detector builds a median background for each camera clip. It looks for moving pixels that match the ball's yellow colour, then filters the resulting blobs by size and shape. It returns a pixel centre for a detection or a missing value for that frame. [OpenCV detector](detect/ball.py)
2. **Fit the 3D path.** The fitter uses each observation's timestamp and the calibrated camera projection. It adjusts the ball's starting position and velocity so the gravity-driven path projects as close as possible to the observed pixels in both views. It drops observations with large projection errors. The cameras can capture at different instants as long as their timestamps share a common clock. A fit needs at least two usable detections in each of two cameras. [Ballistic fit](fuse/ballistic_fit.py)
3. **Split the serve into flights.** The tracker fits separate paths for the drop, the flight after the bounce, and the flight after the hit. The judge estimates racket contact from the closest approach of the incoming and outgoing paths. It uses that position to compare the ball height with the player's waist. [Track splitting](fuse/track_split.py) · [Contact estimation](contact/contact.py)

## Run the whole pipeline on a recorded session

```
python main.py run data/sessions/<session> --waist-offset-m 0.12          # with pose (needs onnxruntime)
python main.py run data/sessions/<session> --waist-offset-m 0.12 --no-pose
```

It finds the serves (stage 3), then for each one detects the ball and the body (stage 4), fits the flights and skeleton, applies the hit rules, finds the contact and judges it (stages 5-7), and writes `data/serves/<session>_serveNNN/serve.json` plus a `replay/` clip (stage 8). [Session runner](run_session.py)

The serve is judged at contact from both cameras: the post-bounce flight is fitted from both, and the hit only needs the first two sightings after it in either camera, so the ball can leave the frame straight after (#20). When both cameras also fit the outgoing flight, the contact comes from where the two flights meet; otherwise from the frame window on the post-bounce flight. [Hit rules](contact/hit_rules.py) · [Contact](contact/contact.py)

One gap before it judges real recordings: server-recorded sessions carry no Pi clock sample, so the cameras are lined up from arrival order (tens of ms, too coarse for the 3D fit).

## What still needs court footage

The replay demo uses synthetic serve data. The next step is to record real serves with calibrated cameras and timestamps on a common clock. Start with the OpenCV detector and label sample frames so we can measure how often it finds the ball and how far its centres are from the labels. Include examples with motion blur and partial occlusion. Then compare the draft WASB detector against OpenCV on the same clips and check how each detector affects the fitted contact height.
