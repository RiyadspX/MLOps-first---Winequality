import pandas as pd
from pathlib import Path
if __name__ == "__main__":
    data = Path("data/winequality-red.csv")
    df = pd.read_csv(data, sep=";")
