import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
RNG = 42
def build_features_for_prediction(df, medians):
    X = pd.DataFrame(index=df.index)
    h = df['hours'].astype(float)
    X['hours'] = h
    X['sqrt_hours'] = np.sqrt(h.clip(lower=0))
    X['log1p_hours'] = np.log1p(h.clip(lower=0))
    X['has_length'] = df['length_bp'].notna().astype(int)
    len_fill = df['length_bp'].fillna(medians['length_bp'])
    X['log_length'] = np.log(len_fill)
    X['length_x_hours'] = X['log_length'] * X['log1p_hours'] * X['has_length']
    X['has_particle'] = df['particle_um'].notna().astype(int)
    part_fill = df['particle_um'].fillna(medians['particle_um'])
    X['log_particle'] = np.log(part_fill)
    X['particle_x_hours'] = X['log_particle'] * X['log1p_hours'] * X['has_particle']
    X['has_temp'] = df['temperature_C'].notna().astype(int)
    temp_fill = df['temperature_C'].fillna(medians['temperature_C'])
    X['temp'] = temp_fill
    X['temp_x_hours'] = X['temp'] * X['log1p_hours'] * X['has_temp']
    return X
FEATURE_COLS = ['hours', 'sqrt_hours', 'log1p_hours', 'has_length', 'log_length', 'length_x_hours', 'has_particle', 'log_particle', 'particle_x_hours', 'has_temp', 'temp', 'temp_x_hours']

def train_final_model(pooled_csv_path):
    df = pd.read_csv(pooled_csv_path)
    df = df.dropna(subset=['group', 'hours', 'y_ratio']).copy()
    medians = {
        'length_bp': df['length_bp'].median(), 'particle_um': df['particle_um'].median(), 'temperature_C': df['temperature_C'].median(),
    }
    X = build_features_for_prediction(df, medians)[FEATURE_COLS]
    y = df['y_ratio'].values
    model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=RNG, n_jobs=-1)
    model.fit(X, y)
    from sklearn.metrics import r2_score
    in_sample_r2 = r2_score(y, model.predict(X))
    print(f'In sample R^2 (fit): {in_sample_r2:.3f}')
  
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print('\nFeature importances:')
    print(importances.to_string())
    return model, medians, importances

if __name__ == '__main__':
    import os
    os.makedirs('./output', exist_ok=True)
    model, medians, importances = train_final_model('./output/pooled_4of4_normalized.csv')
    joblib.dump((model, medians, FEATURE_COLS), './output/edna_model.pkl')
    print('\nSaved edna_model.pkl')
