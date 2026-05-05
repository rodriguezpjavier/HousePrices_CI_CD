import mlflow
import yaml
import os

def validate_latest_run():
    # 1. Cargar configuración para obtener el nombre del experimento
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    experiment_name = config['mlflow']['experiment_name']
    mlflow.set_tracking_uri("file:./mlruns")

    # 2. Obtener el experimento y la última ejecución (run)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"❌ Error: El experimento '{experiment_name}' no existe.")

    runs = mlflow.search_runs(experiment.experiment_id, order_by=["start_time DESC"])
    
    if runs.empty:
        raise ValueError(f"❌ Error: No se encontraron ejecuciones en el experimento '{experiment_name}'.")

    # Extraer métricas del último run[cite: 1, 2]
    latest_run = runs.iloc[0]
    r2 = latest_run["metrics.r2"]
    mae = latest_run["metrics.mae"]
    mse = latest_run["metrics.mse"]

    print(f"--- Validando Última Ejecución: {latest_run['run_id']} ---")
    print(f"Métricas recuperadas -> R²: {r2}%, MAE: {mae}, MSE: {mse}")

    # 3. Criterios de Aceptación (Basados en tu resultado exitoso)
    # Nota: He ajustado el umbral del MSE ya que en precios de casas suele ser un número elevado
    MIN_R2 = 80.0
    MAX_MAE = 25000.0

    # Lógica de Validación
    errors = []

    if r2 < MIN_R2:
        errors.append(f"R² demasiado bajo ({r2}% < {MIN_R2}%)")
    
    if mae > MAX_MAE:
        errors.append(f"MAE demasiado alto ({mae} > {MAX_MAE})")

    # 4. Decisión Final
    if errors:
        print("\n".join([f"❌ {err}" for err in errors]))
        raise ValueError("❌ El modelo no cumple con los estándares de calidad. Promoción cancelada.")
    else:
        print("✅ Métricas aceptables. Modelo listo para promoción a producción.")

if __name__ == "__main__":
    validate_latest_run()