import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import NearestCentroid
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import numpy as np

# Nombre del archivo
file_name = 'Sleep_health_and_lifestyle_dataset.csv'


# 1. PREPROCESAMIENTO DE DATOS (Bloque Robusto)


# 1.0. Recargar el DataFrame para asegurar un estado limpio en cada ejecución
try:
    df = pd.read_csv(file_name)
except FileNotFoundError:
    print(f"Error: No se encontró el archivo {file_name}")
    exit()

# 1.1. Transformar 'Blood Pressure' y eliminar columnas de identificación

# Separar 'Blood Pressure' en dos columnas numéricas
if 'Blood Pressure' in df.columns:
    try:
        df[['Systolic BP', 'Diastolic BP']] = df['Blood Pressure'].str.split('/', expand=True).astype(int)
        df = df.drop('Blood Pressure', axis=1)
    except Exception as e:
        print(f"Error al transformar 'Blood Pressure': {e}")

# Eliminar 'Person ID'
if 'Person ID' in df.columns:
    df = df.drop('Person ID', axis=1)

# 1.2. Codificar la variable objetivo 'Sleep Disorder'
le = LabelEncoder()
df['Sleep Disorder Encoded'] = le.fit_transform(df['Sleep Disorder'])
class_names = le.classes_ # Guardar los nombres de las clases

# 1.3. Codificar variables categóricas (One-Hot Encoding)
categorical_cols = ['Gender', 'Occupation', 'BMI Category']
df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

# 1.4. Definir X (features) y y (target)
X = df_encoded.drop(['Sleep Disorder', 'Sleep Disorder Encoded'], axis=1)
y = df_encoded['Sleep Disorder Encoded']

# 1.5. Escalar características numéricas
numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

print("--- Preprocesamiento Completado ---")
for i, name in enumerate(class_names):
    print(f"Clase '{name}' codificada como: {i}")


# 2. CLASIFICADOR DE DISTANCIA MÍNIMA (NearestCentroid)


# Inicializar el clasificador
mdc = NearestCentroid()

# -------------------------------------------------------
# A) Validación Hold-Out 70/30
# -------------------------------------------------------
print("\n--- A) Validación Hold-Out 70/30 ---")
# División estratificada (preserva la proporción de clases)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Entrenar, Predecir y Calcular Accuracy
mdc.fit(X_train, y_train)
y_pred_holdout = mdc.predict(X_test)
accuracy_holdout = accuracy_score(y_test, y_pred_holdout)
print(f"Accuracy (Hold-Out 70/30): {accuracy_holdout:.4f}")

# Matriz de Confusión (Hold-Out)
cm_holdout = confusion_matrix(y_test, y_pred_holdout)
fig, ax = plt.subplots(figsize=(8, 8))
disp_holdout = ConfusionMatrixDisplay(confusion_matrix=cm_holdout, display_labels=class_names)
disp_holdout.plot(cmap=plt.cm.Blues, ax=ax)
ax.set_title("Matriz de Confusión (Hold-Out 70/30)")
plt.show()



# B) Validación 10-Fold Cross-Validation

print("\n--- B) Validación 10-Fold Cross-Validation ---")
k_folds = 10

# Calcular Accuracy Promedio
cv_scores = cross_val_score(mdc, X, y, cv=k_folds, scoring='accuracy')
print(f"Accuracy por Fold (10-Fold CV): {cv_scores}")
print(f"Accuracy Promedio (10-Fold CV): {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# Matriz de Confusión Global (usando cross_val_predict)
y_pred_cv = cross_val_predict(mdc, X, y, cv=k_folds)
cm_cv = confusion_matrix(y, y_pred_cv)
fig, ax = plt.subplots(figsize=(8, 8))
disp_cv = ConfusionMatrixDisplay(confusion_matrix=cm_cv, display_labels=class_names)
disp_cv.plot(cmap=plt.cm.Blues, ax=ax)
ax.set_title(f"Matriz de Confusión ({k_folds}-Fold Cross-Validation)")
plt.show()
