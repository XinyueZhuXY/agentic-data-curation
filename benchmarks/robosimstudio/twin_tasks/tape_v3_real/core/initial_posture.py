"""Episode start targets, distinct from joint references and sensor errors."""
import numpy as np

def arm_start_q(draws):
    group = (draws or {}).get('groups', {}).get('robot_start', {})
    return {side: np.array([group.get(f'{side}_joint{i}', 0.) for i in range(1,7)], dtype=float)
            for side in ('left','right')}
