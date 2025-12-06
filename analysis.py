
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Charger le CSV depuis le dossier Téléchargements
df = pd.read_csv('/Users/admin/5G_energy_project/5G_energy_small.csv')

# Infos et premières lignes
print(df.info())
print(df.head())

# Profiling

# Supprimer doublons
df = df.drop_duplicates()

# Gestion des valeurs manquantes simples
df = df.fillna(df.median())

# Encodage des variables catégorielles
categorical_cols = df.select_dtypes(include=['object','category']).columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Définir cible et features
y = df['Energy']  # remplacer par le nom exact si différent
X = df.drop('Energy', axis=1)

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modèle
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Évaluation
print('MAE:', mean_absolute_error(y_test, y_pred))
print('MSE:', mean_squared_error(y_test, y_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_pred)))
print('R²:', r2_score(y_test, y_pred))

