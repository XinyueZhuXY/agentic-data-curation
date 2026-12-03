# Videos and stills

`fx video` turns one recorded episode (a demo, a recorded policy run or a recorded code-check episode) into images for your file-reading tool. After `fx fetch video NAME`: `results/videos/NAME/sheet.png`, a 4×4 contact sheet (tiles labelled with the step and, for demos, the privileged code step); `frames/t<step>_<camera>.png`, key frames (the last step, every `--every K` steps, the `--frames T1,T2` steps) from the policy's camera frames stored with the episode (`eye_in_hand_left_rgb`, `eye_in_hand_right_rgb`); no view beyond the policy's own; `video.mp4`, for people (you cannot play it).

## Visibility reports

`fx visibility` renders `eye_in_hand_left` and `eye_in_hand_right` at 320×180 (the policy's images) and measures `scissors_1`, `scissor_hook_1`, `pegboard` and `left_arm`, `right_arm`. Each table cell is: pixels the object covers in the policy image, median (10th–90th percentile) · share of it hidden by anything else in the scene · share of frames in which it is in view.
