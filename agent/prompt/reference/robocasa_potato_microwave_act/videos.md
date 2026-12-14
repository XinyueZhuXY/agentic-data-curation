# Videos and stills

`fx video` turns one recorded episode (a demo, a recorded policy run or a recorded code-check episode) into images for
your file-reading tool. After `fx fetch video NAME`: `results/videos/NAME/sheet.png`, a 4×4 contact sheet (tiles
labelled with the step and, for demos, the privileged code step); `frames/t<step>_<camera>.png`, key frames (the last
step, every `--every K` steps, the `--frames T1,T2` steps) from the head camera (`egoview`, the whole camera view,
uncropped) at 224 px plus a larger copy; `video.mp4`, for people (you cannot play it).

## Visibility reports

`fx visibility` renders the whole `egoview` camera view at 224×224, without the policy's crop, and measures `obj` (the
potato), `microwave`, `door` (the microwave door) and `robot`. Each table cell is: pixels the object covers in this
view, median (10th–90th percentile) · share of it hidden by anything else in the scene · share of frames in which it
is in view.
