import os
import torch
from .defs import CNNModel, LSTMModel, featurize, tf_eval

HERE = os.path.dirname(__file__)
device = "cuda" if torch.cuda.is_available() else "cpu"


def _load(model, name):
    sd = torch.load(os.path.join(HERE, name), map_location=device, weights_only=True)
    model.load_state_dict(sd)
    return model.to(device).eval()


cnn_model = _load(CNNModel(), "deepfake_model.pth")
lstm_model = _load(LSTMModel(), "session_lstm.pth")
