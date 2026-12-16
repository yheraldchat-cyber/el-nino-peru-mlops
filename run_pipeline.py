from __future__ import annotations

import argparse
import json

from src.application.training_pipeline import ejecutar_pipeline_mlops


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pipeline MLOps automatizado: ETL Silver -> Gold (A+B+C+D) -> Entrenamiento -> Registro."
    )
    parser.add_argument(
        "--region",
        default="costa_norte",
        choices=["costa_norte", "nacional", "resto_costa", "sierra", "selva"],
        help="Región objetivo para entrenar el modelo.",
    )
    parser.add_argument(
        "--no-dl",
        action="store_true",
        help="Omitir redes neuronales PyTorch para ejecución rápida.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Máximo de épocas para modelos Deep Learning.",
    )
    args = parser.parse_args()

    evidencia = ejecutar_pipeline_mlops(
        region_objetivo=args.region,
        incluir_deep_learning=not args.no_dl,
        epochs_dl=args.epochs,
    )
    print(json.dumps(evidencia, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
