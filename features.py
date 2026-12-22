import numpy as np


def normalize_landmarks(lm_xyz):
    # 1) نحول الـ 63 رقم لمصفوفة شكلها 21 صف × 3 أعمدة
    pts = np.asarray(lm_xyz, dtype=float).reshape(21, 3)

    # 2) نطرح المعصم (النقطة 0) من كل النقط
    pts = pts - pts[0]

    # 3) نحسب أكبر مسافة من المعصم في المستوى (x, y)
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1)) + 1e-6

    # 4) نقسم على المقياس، ونرجّع الـ 63 رقم في صف واحد
    return (pts / scale).flatten()