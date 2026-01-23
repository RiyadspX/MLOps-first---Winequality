from sklearn.model_selection import train_test_split
import pandas as pd
from config.config import TRAIN_PATH, TEST_PATH, DATA_PREPROCESSED_PATH, INPUT_PATH
from sklearn.preprocessing import MinMaxScaler

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
import joblib




from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler


import pandas as pd
from sklearn.model_selection import train_test_split



def main():
    df = pd.read_csv(INPUT_PATH, sep=";")
    df = df.dropna(axis=0)

    train, test = train_test_split(
        df,
        test_size=0.2,
        random_state=42
    )

    output_dir = Path(DATA_PREPROCESSED_PATH)
    output_dir.mkdir(parents=True, exist_ok=True)

    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print("Preprocessing done")

if __name__ == "__main__":
    main()



    


