import warnings
warnings.filterwarnings('ignore')

import pandas as pd
from sklearn.datasets import load_wine

from sklearn.model_selection import train_test_split, GridSearchCV

import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

wine = load_wine()

wine_df = pd.DataFrame(wine.data, columns=wine.feature_names)
wine_df['target'] = wine.target

X = wine_df.drop('target', axis=1)
y = wine_df['target']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


####### A 작업자 작업 수행 #######

dt_model = DecisionTreeClassifier(random_state=42)

dt_param_grid = {
    'criterion': ['gini', 'entropy'],
    'max_depth': [2, 3, 4, 5],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

dt_grid = GridSearchCV(
    estimator=dt_model,
    param_grid=dt_param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

dt_grid.fit(X_train, y_train)

best_dt_model = dt_grid.best_estimator_
dt_pred = best_dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)

print('DT 최적 하이퍼파라미터:', dt_grid.best_params_)
print('DT CV 최고 정확도:', dt_grid.best_score_)
print('DT Test 정확도:', dt_accuracy)

dt_importance = pd.Series(
    best_dt_model.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(dt_importance.index, dt_importance.values)
plt.title('Decision Tree Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()



####### B 작업자 작업 수행 #######

xgb_model = XGBClassifier(
    random_state=42,
    eval_metric='mlogloss',
    n_jobs=1
)

xgb_param_grid = {
    'max_depth': [3, 5, 7, 9, 15],
    'learning_rate': [0.1, 0.01, 0.001],
    'n_estimators': [50, 100, 200, 300]
}

xgb_grid = GridSearchCV(
    estimator=xgb_model,
    param_grid=xgb_param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

xgb_grid.fit(X_train, y_train)

best_xgb_model = xgb_grid.best_estimator_
xgb_pred = best_xgb_model.predict(X_test)
xgb_accuracy = accuracy_score(y_test, xgb_pred)

print('XGB 최적 하이퍼파라미터:', xgb_grid.best_params_)
print('XGB CV 최고 정확도:', xgb_grid.best_score_)
print('XGB Test 정확도:', xgb_accuracy)

xgb_importance = pd.Series(
    best_xgb_model.feature_importances_,
    index=X.columns
).sort_values(ascending=True)

plt.figure(figsize=(10, 6))
plt.barh(xgb_importance.index, xgb_importance.values)
plt.title('XGB Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()

result_df = pd.DataFrame({
    'Model': ['DT', 'XGB'],
    'Accuracy': [dt_accuracy, xgb_accuracy]
})

print(result_df)
