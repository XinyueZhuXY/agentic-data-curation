# Initial privileged code: MimicGen Three Piece Assembly (D1)

GaP privileged code written by the coding agent. It reads simulator object poses (base and the two pieces) and the
robot's proprioception, which are also part of the BC-Transformer policy's observations.

The graph in `workflow/` chains four subtasks: `pick_piece_1` -> `insert_piece_1` -> `pick_piece_2` ->
`stack_piece_2`. Before each pick, a reach node routes a piece that lies beyond the arm's comfortable radius to a
`relocate_piece_*` subgraph that first moves it closer. Insertions use a variable number of mating moves chosen from the program's
internal state.

Held-out success: 485/500 (97.0%).
