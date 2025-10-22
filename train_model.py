import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import pickle

# === 1. Baca data ===
df = pd.read_csv("Data/survey_results_public.csv")

# === 2. Pilih kolom penting ===
df = df[["Country", "EdLevel", "YearsCodePro", "ConvertedComp"]]
df = df.rename({"ConvertedComp": "Salary"}, axis=1)
df = df.dropna()

# === 3. Bersihkan data ===
def clean_experience(x):
    if x == 'More than 50 years':
        return 50
    if x == 'Less than 1 year':
        return 0.5
    return float(x)

def clean_education(x):
    if 'Bachelor’s degree' in x:
        return 'Bachelor’s degree'
    if 'Master’s degree' in x:
        return 'Master’s degree'
    if 'Professional degree' in x or 'Other doctoral' in x:
        return 'Post grad'
    return 'Less than a Bachelors'

df["YearsCodePro"] = df["YearsCodePro"].apply(clean_experience)
df["EdLevel"] = df["EdLevel"].apply(clean_education)

df = df[df["Salary"] <= 250000]
df = df[df["Salary"] >= 10000]

# === 4. Encode fitur ===
le_country = LabelEncoder()
le_education = LabelEncoder()
df["Country"] = le_country.fit_transform(df["Country"])
df["EdLevel"] = le_education.fit_transform(df["EdLevel"])

X = df[["Country", "EdLevel", "YearsCodePro"]]
y = df["Salary"]

# === 5. Latih model ===
regressor = LinearRegression()
regressor.fit(X, y)

# === 6. Simpan model ===
data = {
    "model": regressor,
    "le_country": le_country,
    "le_education": le_education
}

with open("saved_steps.pkl", "wb") as file:
    pickle.dump(data, file)

print("✅ Model berhasil disimpan sebagai 'saved_steps.pkl'")

