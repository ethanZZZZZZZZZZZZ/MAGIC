"""Train and evaluate MAGIC for one missing-modality protocol."""
import os

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

from magic.runner import main

if __name__ == '__main__':
    main()
