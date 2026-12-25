"""Write the prediction contract for a baseline running in PyTorch. Run val first: it sets the threshold."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.baselines.predict_cli import main  # noqa: E402

if __name__ == "__main__":
    main(__doc__, ".pt")
