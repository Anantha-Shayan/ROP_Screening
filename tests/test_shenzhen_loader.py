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


def test_zero_birth_weight_is_treated_as_missing(tmp_path):
    """0 g is impossible: the source sheet uses it for 'not recorded'."""
    import pandas as pd
    from PIL import Image

    from rop.prepare import load_shenzhen

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("Normal_1.jpg", "Stage_3_ROP_2.jpg"):
        Image.new("RGB", (8, 8)).save(img_dir / name)

    xlsx = tmp_path / "info.xlsx"
    with pd.ExcelWriter(xlsx) as w:
        pd.DataFrame({"ID": ["00001", "00002"],
                      "img_name": ["Normal_1.jpg", "Stage_3_ROP_2.jpg"],
                      "eye": ["OD", "OS"]}).to_excel(w, sheet_name="imgs", index=False)
        pd.DataFrame({"ID": ["00001", "00002"], "Gender": ["Female", "Male"],
                      "Gestational age at birth(week)": [30, 26],
                      "Gestational age at birth(day)": [0, 2],
                      "Birth weight(g)": [1400, 0]}).to_excel(w, sheet_name="clin", index=False)

    df = load_shenzhen(xlsx, img_dir).set_index("infant_id")
    assert df.loc["00001", "bw_g"] == 1400
    assert pd.isna(df.loc["00002", "bw_g"]), "0 g must become NaN, not stay 0"
