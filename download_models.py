"""Download models/ufld.onnx (238 MB) from the team MLflow model registry (lane-ufld v1), checked by sha256.

  python download_models.py                      # asks for the guest account
  MLFLOW_TRACKING_USERNAME=... MLFLOW_TRACKING_PASSWORD=... python download_models.py
"""
import getpass
import os

from perception.lane_seq import download_ufld

user = os.environ.get('MLFLOW_TRACKING_USERNAME') or input('MLflow user: ')
password = os.environ.get('MLFLOW_TRACKING_PASSWORD') or getpass.getpass('MLflow password: ')
print(download_ufld(user=user, password=password))
