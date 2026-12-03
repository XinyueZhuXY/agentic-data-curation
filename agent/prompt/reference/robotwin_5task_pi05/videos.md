# Videos and stills

`fx video` turns one recorded episode (a demo or a recorded policy run) into images for your file-reading tool. After `fx fetch video NAME`: `results/videos/NAME/sheet.png`, a 4×4 contact sheet (tiles labelled with the step and, for demos, the privileged code step); `frames/t<step>_<camera>.png`, key frames (the last step, every `--every K` steps, the `--frames T1,T2` steps) from the camera frames stored with the episode: for policy runs `head_camera_jpeg`; for demos `head_camera`, `left_camera`, `right_camera` plus a third-person view the policy does not see (`front_camera`) (policy runs have no such view); `video.mp4`, for people (you cannot play it).

## Visibility reports

`fx visibility` renders `head_camera`, `left_camera` and `right_camera` at 224×168 (the policy's images) and measures the objects of each episode's task (e.g. `bell`, `switch`, `can`, `pot`; tables of demos and code checks are per task and privileged code step) and `left_arm`, `right_arm`, `robot_base`. Each table cell is: pixels the object covers in the policy image, median (10th–90th percentile) · share of it hidden by anything else in the scene · share of frames in which it is in view.
