# RoboSimStudio Tape in Drawer: final privileged code

One version of the code, `v19`, with the graph `survey`, `right_pick`, `place`, `close_drawer`. The final code data are
1,200 demonstrations from it (`scripts/settings.py`).

| Script | What it does |
|---|---|
| `scripts/right_pick.py` | grasp with a 75 mm jaw opening, retried from the tape's current position after an empty close |
| `scripts/place.py`, `scripts/tapelib.py` | one descent to the release over the middle of the drawer opening, retreat as soon as the jaws are open |
| `scripts/close_drawer.py` | one open-hand push (jaws at 80 mm, 15 degree pitch, 60% of the front's height) |

See `../CHANGES.md`.
