import pandas as pd
import numpy as np
import yaml
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler

def train():
    # 1. Cargar configuración
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # 2. Carga y Limpieza de Datos (según tu código)
    df_train = pd.read_csv(config['data']['train_path'])
    df_train.columns = df_train.columns.str.replace(" ", "_")
    
    # 3. Selección de Variables por Correlación
    numeric_cols = df_train.select_dtypes(include=['int64', 'float64']).drop(["Id"], errors="ignore").columns
    matriz_corr = df_train[numeric_cols].corr()
    corr_target = matriz_corr[config['data']['target_column']]
    
    # Umbral definido en config o por defecto 0.5
    umbral = config['data'].get('umbral_corr', 0.5)
    features = corr_target[abs(corr_target) > umbral].index.tolist()
    
    # Filtrado manual según tu lógica[cite: 2]
    features = [f for f in features if f not in ["TotRmsAbvGrd", "GarageArea", config['data']['target_column']]]
    
    X = df_train[features]
    y = df_train[config['data']['target_column']]

    # 4. Preparación y Escalado
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config['data']['test_size'], random_state=config['data']['random_state']
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Entrenamiento y Tracking con MLflow[cite: 1]
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment(config['mlflow']['experiment_name'])
    
    with mlflow.start_run(run_name=config['mlflow']['run_name']):
        model = SGDRegressor(
            eta0=config['learning_rate'], 
            max_iter=config['epochs'],
            random_state=config['random_state']
        )
        model.fit(X_train_scaled, y_train)
        
        y_pred = model.predict(X_test_scaled)
        
        # Métricas[cite: 1, 2]
        metrics = {
            "r2": round(r2_score(y_test, y_pred) * 100, 2),
            "mae": round(mean_absolute_error(y_test, y_pred), 0),
            "mse": round(mean_squared_error(y_test, y_pred), 0),
            "rmse": round(np.sqrt(mean_squared_error(y_test, y_pred)), 0)
        }
        
        # Registro en MLflow[cite: 1]
        mlflow.log_params(config)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model_housing")
        
        print(f"✅Entrenamiento finalizado. R2: {metrics['r2']}%")

if __name__ == "__main__":
    train()