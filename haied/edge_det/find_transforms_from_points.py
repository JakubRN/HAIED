"""Point-based LLD/LOD measurement from keypoint coordinates."""

import numpy as np


def _to_np(a):
    return np.array([[a[0]], [a[1]]])


def _to_tuple(a):
    return (a[0][0], a[1][0])


def _rot(alfa, P):
    return np.array([[np.cos(alfa), -np.sin(alfa)], [np.sin(alfa), np.cos(alfa)]]).dot(P)


def _to_vect(a, b):
    x = a[0] - b[0]
    y = a[1] - b[1]
    Lm = np.sqrt(x * x + y * y)
    x /= Lm
    y /= Lm
    if y < 0 or (y == 0 and x < 0):
        x = -x
        y = -y
    return _to_np((x, y))


def _getPoints(p1, p2):
    p1 = _to_np(p1)
    p2 = _to_np(p2)
    return (np.array([p1[0], p1[1]]).flatten(), np.array([p2[0], p2[1]]).flatten())


def _get_intersect(a1, a2, b1, b2):
    s = np.vstack([a1, a2, b1, b2])
    h = np.hstack((s, np.ones((4, 1))))
    l1 = np.cross(h[0], h[1])
    l2 = np.cross(h[2], h[3])
    x, y, z = np.cross(l1, l2)
    if z == 0:
        return (float("inf"), float("inf"))
    return (float(x / z), float(y / z))


def _bisector(pA1, pA2, pB1, pB2, sharpen=True):
    pA1, pA2 = _getPoints(pA1, pA2)
    pB1, pB2 = _getPoints(pB1, pB2)
    VA = _to_vect(pA1, pA2).reshape(2)
    VB = _to_vect(pB1, pB2).reshape(2)
    A = pA1[0]
    B = pA1[1]
    E = pB1[0]
    F = pB1[1]
    if abs(np.cross(VA, VB)) < 1e-03:
        avg1 = ((pA1[0] + pB1[0]) / 2, (pA1[1] + pB1[1]) / 2)
        avg2 = ((pA2[0] + pB2[0]) / 2, (pA2[1] + pB2[1]) / 2)
        return (*_getPoints(avg1, avg2), (avg1, avg2))
    alfaA = np.arctan2(VA[1], VA[0])
    alfaB = np.arctan2(VB[1], VB[0])
    alfa = (alfaA + alfaB) / 2
    u1AB = np.cos(alfa)
    u2AB = np.sin(alfa)
    t2 = (-(E - A) * VA[1] + (-B + F) * VA[0]) / np.cross(VB, VA)
    k1 = t2 * VB[0] + pB1[0]
    k2 = t2 * VB[1] + pB1[1]
    return (*_getPoints((k1, k2), (k1 + u1AB, k2 + u2AB)), (int(k1), int(k2)))


# The artificial scale points sit at indices 18 and 19.
_SCALE_IDX_A = 18
_SCALE_IDX_B = 19


def _get_transform(resultingCoordinates, kretarz_mnieszy=False, apply_correction=True):
    # right femoral axis bisector
    p1, p2, k = _bisector(
        resultingCoordinates[10], resultingCoordinates[11],
        resultingCoordinates[12], resultingCoordinates[13],
    )
    vectp = _to_vect(p1, p2)
    vectp *= np.sign(vectp[1][0])
    alfaP = np.arctan2(vectp[1][0], vectp[0][0])

    # left femoral axis bisector
    l1, l2, k = _bisector(
        resultingCoordinates[4], resultingCoordinates[5],
        resultingCoordinates[6], resultingCoordinates[7],
    )
    vectl = _to_vect(l1, l2)
    vectl *= np.sign(vectl[1][0])
    alfaL = np.arctan2(vectl[1][0], vectl[0][0])

    k1, k2 = _getPoints(resultingCoordinates[0], resultingCoordinates[1])
    vectk = _to_vect(k1, k2)
    vectk *= np.sign(vectk[0][0])
    alfa_k = np.arctan2(vectk[1][0], vectk[0][0])

    alfa_p_k = np.arccos(np.vdot(vectp, vectk))
    alfa_l_k = np.arccos(np.vdot(vectl, -vectk))

    if apply_correction:
        dalfaL = -(alfa_p_k - alfa_l_k) / 2
        dalfaP = -(alfa_p_k - alfa_l_k) / 2
    else:
        dalfaL = 0.0
        dalfaP = 0.0

    # left
    coordsl1 = _to_np(l1)
    coordsl2 = _to_np(l2)
    abl = _to_np(resultingCoordinates[16 if kretarz_mnieszy else 8])
    xsl = _to_np(resultingCoordinates[9])
    Lsrot1 = xsl + _rot(dalfaL, coordsl1 - xsl)
    Lsrot2 = xsl + _rot(dalfaL, coordsl2 - xsl)
    ab2 = _to_tuple(xsl + _rot(dalfaL, abl - xsl))

    # right
    coordsp1 = _to_np(p1)
    coordsp2 = _to_np(p2)
    abp = _to_np(resultingCoordinates[17 if kretarz_mnieszy else 14])
    xsp = _to_np(resultingCoordinates[15])
    Psrot1 = xsp + _rot(dalfaP, coordsp1 - xsp)
    Psrot2 = xsp + _rot(dalfaP, coordsp2 - xsp)
    cd2 = _to_tuple(xsp + _rot(dalfaP, abp - xsp))

    _, _, PoffL = _bisector(
        resultingCoordinates[0], resultingCoordinates[1],
        _to_tuple(Psrot1), _to_tuple(Psrot2), sharpen=False,
    )
    _, _, PoffR = _bisector(
        resultingCoordinates[0], resultingCoordinates[1],
        _to_tuple(Lsrot1), _to_tuple(Lsrot2), sharpen=False,
    )

    os1, os2 = resultingCoordinates[2], resultingCoordinates[3]
    OSAVG = ((os1[0] + os2[0]) / 2, (os1[1] + os2[1]) / 2)
    vectKul = _to_vect(resultingCoordinates[0], resultingCoordinates[1]).reshape(2)
    OSAVG2 = (OSAVG[0] - vectKul[1], OSAVG[1] + vectKul[0])

    _, _, SrKulsz = _bisector(
        resultingCoordinates[0], resultingCoordinates[1], OSAVG, OSAVG2, sharpen=False
    )

    PoffR = np.asarray(PoffR, dtype=float)
    PoffL = np.asarray(PoffL, dtype=float)
    SrKulsz = np.asarray(SrKulsz, dtype=float)

    OffP = _rot(-alfa_k, PoffR + PoffL - 2 * SrKulsz).reshape(2)

    _, _, PwydlL = _bisector(
        resultingCoordinates[0], resultingCoordinates[1],
        ab2, (ab2[0] - vectKul[1], ab2[1] + vectKul[0]), sharpen=False,
    )
    _, _, PwydlR = _bisector(
        resultingCoordinates[0], resultingCoordinates[1],
        cd2, (cd2[0] - vectKul[1], cd2[1] + vectKul[0]), sharpen=False,
    )

    ab2 = (int(ab2[0]), int(ab2[1]))
    cd2 = (int(cd2[0]), int(cd2[1]))

    PwydlL = np.asarray(PwydlL)
    PwydlR = np.asarray(PwydlR)
    cd2 = np.asarray(cd2)
    ab2 = np.asarray(ab2)

    WydlR = _rot(-alfa_k, cd2 - PwydlR - (ab2 - PwydlL)).reshape(2)

    return OffP, WydlR


def calculate_transforms_from_points(resultingCoordinates, ball_diameter_mm, apply_correction=True):
    """Calculate LLD/LOD from keypoint coordinates.

    Args:
        resultingCoordinates: List of 20 (x, y) tuples (18 keypoints + 2 scale points).
        ball_diameter_mm: Reference scale value.
        apply_correction: Apply rotation correction for leg alignment.

    Returns:
        Dict with horizontal/vertical offsets for greater and smaller trochanters.
    """
    OffP, WydlR = _get_transform(resultingCoordinates, kretarz_mnieszy=False, apply_correction=apply_correction)

    a, b = resultingCoordinates[_SCALE_IDX_A][:2], resultingCoordinates[_SCALE_IDX_B][:2]
    dpiks = np.linalg.norm([a[0] - b[0], a[1] - b[1]])
    skala = ball_diameter_mm / dpiks

    keller_a, keller_b = resultingCoordinates[2][:2], resultingCoordinates[3][:2]

    analysis_output = {}
    analysis_output["horizontal_offset_greater_trochanters"] = -round(OffP[0] * skala, 3)
    analysis_output["vertical_offset_greater_trochanters"] = round(WydlR[1] * skala, 3)
    analysis_output["keller_mm_greater_trochanters"] = skala * np.linalg.norm(
        [keller_a[0] - keller_b[0], keller_a[1] - keller_b[1]]
    )

    OffP, WydlR = _get_transform(resultingCoordinates, kretarz_mnieszy=True, apply_correction=apply_correction)

    analysis_output["horizontal_offset_smaller_trochanters"] = -round(OffP[0] * skala, 3)
    analysis_output["vertical_offset_smaller_trochanters"] = round(WydlR[1] * skala, 3)
    analysis_output["keller_mm_smaller_trochanters"] = skala * np.linalg.norm(
        [keller_a[0] - keller_b[0], keller_a[1] - keller_b[1]]
    )

    return analysis_output
