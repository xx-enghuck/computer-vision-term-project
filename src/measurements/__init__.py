"""Additional measurements for the report, generated with the corresponding experiment."""
import csv
import json

import numpy as np
from PIL import Image


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pixels(path):
    with Image.open(path) as image:
        return np.array(image)
