"""Episode seed -> frozen realistic native scene (shared real cell + plate, box stack, rack)."""
from .core.randomize import materialize
from pathlib import Path
import fcntl
from robosimstudio_bench.taskbuild.episodes import episode_seed

def sample(task, episode_id, rng):
    del rng
    seed=episode_seed(task,episode_id)
    locks=Path(__file__).resolve().parent/'core/run/dr_locks';locks.mkdir(parents=True,exist_ok=True)
    with (locks/f'{seed}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        xml,draws=materialize(seed,profile='realistic')
    return {'insert_seed':seed,'insert_xml':str(xml),'insert_draws':draws}
sample.model_key_fields=('insert_seed',)
