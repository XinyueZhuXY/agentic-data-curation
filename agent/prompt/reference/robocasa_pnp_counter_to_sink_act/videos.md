# Videos and stills

`fx video` turns one recorded episode (a demo, a recorded policy run or a recorded code-check episode) into images for
your file-reading tool. After `fx fetch video NAME`: `results/videos/NAME/sheet.png`, a 4×4 contact sheet (tiles
labelled with the step and, for demos, the privileged code step); `frames/t<step>_<camera>.png`, key frames (the last
step, every `--every K` steps, the `--frames T1,T2` steps) from the policy's cameras (`robot0_agentview_left`,
`robot0_agentview_right`, `robot0_eye_in_hand`) at their training resolution plus a third-person view the policy does
not see (`robot0_thirdview`, behind and above the robot); `video.mp4`, for people (you cannot play it).

## Visibility reports

`fx visibility` renders `robot0_agentview_left`, `robot0_agentview_right` and `robot0_eye_in_hand` at 128×128 (the
policy's images) and measures `obj` (the object to move), `sink`, `counter` and `robot`. Each table cell is: pixels
the object covers in the policy image, median (10th–90th percentile) · share of it hidden by anything else in the
scene · share of frames in which it is in view.
