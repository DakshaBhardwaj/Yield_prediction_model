import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

# Load & Merge
fao = pd.read_csv('FAOSTAT_data_en_7-4-2025.csv')
rain = pd.read_csv('rain-agriculture.csv')
fao.columns, rain.columns = fao.columns.str.strip(), rain.columns.str.strip()

if 'Element' in fao.columns:
    fao_pivoted = fao.pivot_table(index=['Year', 'Item'], columns='Element', values='Value').reset_index()
else:
    fao_pivoted = fao

df = pd.merge(fao_pivoted, rain, on='Year', how='inner')
feats_fair = ['Area harvested', 'Year', 'JUN', 'JUL', 'AUG', 'SEP', 'Item']
df = df.dropna(subset=feats_fair + ['Yield']).copy()
df = pd.get_dummies(df, columns=['Item'])

# Prepare X and y (WITHOUT Production)
item_cols = [c for c in df.columns if c.startswith('Item_')]
X = df[['Area harvested', 'Year', 'JUN', 'JUL', 'AUG', 'SEP'] + item_cols]
y = df['Yield']

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

# Cap max_depth and use n_jobs=-1 to prevent crash and run instantly
m = RandomForestRegressor(n_estimators=100, max_depth=12, min_samples_split=5, n_jobs=-1, random_state=42).fit(Xtr, ytr)
pred = m.predict(Xte)

print(f"\n=== FAIR MODEL (Leaked feature removed) ===")
print(f"Honest Test R2:  {r2_score(yte, pred):.4f}")
print(f"Honest Test MAE: {mean_absolute_error(yte, pred):.2f} kg/ha")

imp = pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 5 honest features:")
print(imp.head(5).to_string())