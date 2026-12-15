import numpy as np
import pandas as pd
import pytest
from openpyxl import Workbook
from PIL import Image

from rop.prepare import load_shenzhen


def test_missing_birth_weight_is_nan_and_ids_keep_zeros(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.append(["ID", "img_name", "eye"])
    ws.append(["00095", "Normal_1.jpg", "OD"])
    ws2 = wb.create_sheet()
    ws2.append(["ID", "Gender", "Gestational age at birth(week)", "Gestational age at birth(day)", "Birth weight(g)"])
    ws2.append(["00095", "Female", 29, 6, None])
    x = tmp_path / "info.xlsx"
    wb.save(x)
    root = tmp_path / "images" / "Normal"
    root.mkdir(parents=True)
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(root / "Normal_1.jpg")
    df = load_shenzhen(x, tmp_path / "images")
    row = df.iloc[0]
    assert row.infant_id == "00095" and row.label == "normal" and row.sex == "F"
    assert row.ga_weeks == pytest.approx(29 + 6 / 7)
    assert pd.isna(row.bw_g)
