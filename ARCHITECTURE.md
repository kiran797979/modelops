# Architecture inspection

MLflow covers experiment tracking and model registry; Evidently covers data/ML monitoring. The local environment has neither installed. ModelOps will implement a small reproducible lifecycle around scikit-learn, with SQLite metadata, saved model artifacts, drift checks and a validation-gated retraining decision. No existing ModelOps code was present; baseline build/test **NOT RUN**. It is a learning prototype, not an MLflow or Evidently service.
