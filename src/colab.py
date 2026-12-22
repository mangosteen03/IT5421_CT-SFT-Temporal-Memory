"""Set text-only backends before importing Transformers or any model code."""
import os

os.environ.update(USE_TF="0", USE_TORCH="1", USE_FLAX="0")

if __name__ == "__main__":
    from .gpu import execute

    execute()
