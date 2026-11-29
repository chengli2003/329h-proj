"""Launch the remaining BT grid, then test all frozen selected checkpoints."""
import os
from launch_objective_comparison import main

if __name__=='__main__':
    os.environ['CUDA_LAUNCH_BLOCKING']='1'
    main(full_grid=True)
