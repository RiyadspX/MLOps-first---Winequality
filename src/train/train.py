"""
Docstring for train.train

Pipeline d'entrainement.
prendre data from data/raw, faire preprocessing, 

prendre les X train et ytrain entrainer rainrmse_trainmodele.
lrainer vite fait
sauvegarder le modele en pkl.

input : dataset original
output : model.pkl dans le fichier models.


"""

import pandas as pd
from config.config import TARGET, TRAIN_PATH, TEST_PATH, MODEL_PATH
import mlflow
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
import joblib



def main():
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    X_train = train.drop(columns=[TARGET])
    Y_train = train[TARGET]
    X_test = test.drop(columns=[TARGET])
    Y_test = test[TARGET]

    with mlflow.start_run():
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, Y_train)
        rmse_train = root_mean_squared_error(Y_train, model.predict(X_train))
        y_pred = model.predict(X_test)
        rmse_test = root_mean_squared_error(y_pred, Y_test)

        mlflow.log_metric('rmse_test', rmse_test,)
        mlflow.log_metric('rmse_train',rmse_train)

        mlflow.sklearn.log_model(model, 'rf model')
        
        joblib.dump(model, MODEL_PATH)

        print(f"Training done | RMSE test = {rmse_test}")


if __name__ =="__main__":
    main()







