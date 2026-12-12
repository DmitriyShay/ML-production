# -*- coding: utf-8 -*-
# ДО рефакторинга: типичный "ноутбучный" скрипт из ML-проекта.
# Проблемы: магические числа и пути, захардкоженные параметры, print вместо логов,
# отсутствие типов и докстрингов, всё в одной функции, нет обработки ошибок,
# нет валидации данных, дублирование кода.
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle


def main():
    df = pd.read_csv("data/raw/churn.csv")
    df = df.dropna()
    X = df.drop(columns=["churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42
    )
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print("accuracy:", accuracy_score(y_test, preds))
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("saved model.pkl")


if __name__ == "__main__":
    main()
