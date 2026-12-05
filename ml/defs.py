import math
import torch
import torch.nn as nn
from torchvision import models, transforms

# =====================================================
#  CNN (deepfake face check): EfficientNet-B0
# =====================================================
def CNNModel():
    m = models.efficientnet_b0(weights=None)
    m.classifier[1] = nn.Linear(1280, 2)
    return m


norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_eval = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    norm,
])

# =====================================================
#  LSTM (session hijack risk)
# =====================================================
import random

INDIA = {
    "Mathura": (27.49, 77.67), "Delhi": (28.61, 77.21), "Agra": (27.18, 78.02),
    "Noida": (28.54, 77.39), "Gurugram": (28.46, 77.03), "Jaipur": (26.91, 75.79),
    "Lucknow": (26.85, 80.95), "Kanpur": (26.45, 80.35), "Mumbai": (19.08, 72.88),
    "Pune": (18.52, 73.86), "Bengaluru": (12.97, 77.59), "Hyderabad": (17.39, 78.49),
    "Chennai": (13.08, 80.27), "Kolkata": (22.57, 88.36),
}
ABROAD = {
    "Moscow": (55.75, 37.62), "London": (51.51, -0.13), "New York": (40.71, -74.01),
    "Singapore": (1.35, 103.82), "Lagos": (6.52, 3.38), "Beijing": (39.90, 116.41),
    "Dubai": (25.20, 55.27), "Sydney": (-33.87, 151.21), "Frankfurt": (50.11, 8.68),
    "Sao Paulo": (-23.55, -46.63), "Toronto": (43.65, -79.38), "Tokyo": (35.68, 139.69),
}
ALL = {**INDIA, **ABROAD}
SEQ_LEN = 8
N_FEATURES = 9


def country(city):
    return "IN" if city in INDIA else city


def haversine(a, b):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))


def featurize(events, noise=False):
    """Har login = [city, device_id, hour, gap_hours, (optional) ip_changed_flag].
    noise=True sirf training jaisa random 15% ip-flip dega. Inference me noise=False rakho, warna same login ka risk har baar badal jaata hai."""
    feats, devs, first, prev = [], [], None, None
    for e in events:
        city, dev, hour, gap = e[:4]
        force_ip = e[4] if len(e) > 4 else 0
        coord = ALL[city]
        dist_prev = haversine(prev["coord"], coord) if prev else 0.0
        dist_first = haversine(first, coord) if first else 0.0
        new_dev = 1.0 if (devs and dev not in devs) else 0.0
        dev_freq = (devs.count(dev) / len(devs)) if devs else 1.0
        ip_changed = 1.0 if (dist_prev > 50 or force_ip or (noise and random.random() < 0.15)) else 0.0
        country_changed = 1.0 if (prev and country(city) != prev["country"]) else 0.0
        feats.append([
            math.log1p(dist_prev) / 10,
            math.log1p(dist_first) / 10,
            new_dev,
            dev_freq,
            ip_changed,
            country_changed,
            math.sin(2 * math.pi * hour / 24),
            math.cos(2 * math.pi * hour / 24),
            math.log1p(gap) / 5,
        ])
        devs.append(dev)
        first = first or coord
        prev = {"coord": coord, "country": country(city)}
    return feats


class SessionLSTM(nn.Module):
    def __init__(self, n_features=N_FEATURES, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(1)


# loader.py isi naam se import karta hai
LSTMModel = SessionLSTM
