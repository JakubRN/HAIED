"""Detect all anatomical edges from keypoints on a pelvic radiograph."""

import numpy as np
from .utils import (
    wpisz_punkty_na_mape,
    line_through_points,
    transposed_line_through_points,
    przytnij_cofniecie_w_glowie,
    log_matrix_to_points_list,
)
from .find_edges import wydobadzKrawedz
from scipy.ndimage import distance_transform_edt


def wyznaczKrawedzieAutomatycznie(RTG, punkty, dystansOdniesieniaMM):
    """Detect all four anatomical edges on a pelvic radiograph.

    Args:
        RTG: Grayscale image as numpy array.
        punkty: 20-element keypoint array (18 anatomical + 2 artificial scale).
        dystansOdniesieniaMM: Reference distance in mm for scale calibration.

    Returns:
        List of (left_hip_edge, right_hip_edge, left_leg, right_leg, edge_map).
    """
    PRZYCIECIE = 20

    sizeRTG = RTG.shape

    guzyKulszowe = punkty[0:2, :]
    kretarzMalyPrawy = punkty[17, :]
    kretarzDuzyPrawy = punkty[14, :]
    kretarzMalyLewy = punkty[16, :]
    kretarzDuzyLewy = punkty[8, :]

    skala = dystansOdniesieniaMM / np.linalg.norm(punkty[19, :] - punkty[18, :])
    margines1cm = 10 / skala

    AyBPrawaZewnetrzna = transposed_line_through_points(punkty[10:12, :])
    AyBPrawaWewnetrzna = transposed_line_through_points(punkty[12:14, :])
    if np.dot(np.array([sizeRTG[0], 1]), AyBPrawaZewnetrzna) > np.dot(np.array([sizeRTG[0], 1]), AyBPrawaWewnetrzna):
        AyBPrawaZewnetrzna, AyBPrawaWewnetrzna = AyBPrawaWewnetrzna, AyBPrawaZewnetrzna

    AyBLewaZewnetrzna = transposed_line_through_points(punkty[4:6, :])
    AyBLewaWewnetrzna = transposed_line_through_points(punkty[6:8, :])
    if np.dot(np.array([sizeRTG[0], 1]), AyBLewaZewnetrzna) < np.dot(np.array([sizeRTG[0], 1]), AyBLewaWewnetrzna):
        AyBLewaZewnetrzna, AyBLewaWewnetrzna = AyBLewaWewnetrzna, AyBLewaZewnetrzna

    AxBLiniaKulszowa = line_through_points(guzyKulszowe)
    rozstawXguzow = guzyKulszowe[0, 0] - guzyKulszowe[1, 0]
    if rozstawXguzow < 0:
        temp = guzyKulszowe[0, :].copy()
        guzyKulszowe[0, :] = guzyKulszowe[1, :]
        guzyKulszowe[1, :] = temp
    rozstawXguzow = abs(rozstawXguzow)

    # --- hip tumor 1 ---
    prostokat = [
        guzyKulszowe[0, :] - [rozstawXguzow / 3, 3 * margines1cm],
        guzyKulszowe[0, :] + [rozstawXguzow / 3, 0.5 * margines1cm],
    ]
    spodziewanySrodek = guzyKulszowe[0, :] + np.array([AxBLiniaKulszowa[0], -1]) * rozstawXguzow / 3
    guz1, _ = wydobadzKrawedz(RTG, guzyKulszowe[0, :], prostokat, spodziewanySrodek, 45, margines1cm)

    # --- hip tumor 2 ---
    prostokat = [
        guzyKulszowe[1, :] - [rozstawXguzow / 3, 3 * margines1cm],
        guzyKulszowe[1, :] + [rozstawXguzow / 3, 0.5 * margines1cm],
    ]
    spodziewanySrodek = guzyKulszowe[1, :] + np.array([AxBLiniaKulszowa[0], -1]) * rozstawXguzow / 3
    guz2, _ = wydobadzKrawedz(RTG, guzyKulszowe[1, :], prostokat, spodziewanySrodek, 45, margines1cm)

    # --- right leg external ---
    xLinii = np.sort([
        np.dot(np.array([sizeRTG[0], 1]), AyBPrawaZewnetrzna),
        np.dot(np.array([kretarzDuzyPrawy[1], 1]), AyBPrawaZewnetrzna),
    ])
    prostokat = np.array([
        [xLinii[0] - 2 * margines1cm, kretarzDuzyPrawy[1] + 4 * margines1cm],
        [xLinii[1] + 0.3 * margines1cm, sizeRTG[0] - 0.5 * margines1cm],
    ])
    polowaOdcinka = np.array([np.dot(np.array([np.mean(prostokat[:, 1]), 1]), AyBPrawaZewnetrzna), np.mean(prostokat[:, 1])])
    spodziewanySrodek = polowaOdcinka + 1000 * margines1cm * np.array([1, -AyBPrawaZewnetrzna[0]])
    krawedzPrawaZew, _ = wydobadzKrawedz(RTG, polowaOdcinka, prostokat, spodziewanySrodek, 45, margines1cm)

    # --- right leg internal ---
    xLinii = np.sort([
        np.dot(np.array([sizeRTG[0], 1]), AyBPrawaWewnetrzna),
        np.dot(np.array([kretarzMalyPrawy[1], 1]), AyBPrawaWewnetrzna),
    ])
    prostokat = np.array([
        [xLinii[0] - 0.3 * margines1cm, kretarzMalyPrawy[1]],
        [xLinii[1] + 3 * margines1cm, sizeRTG[0] - 0.5 * margines1cm],
    ])
    polowaOdcinka = np.array([np.dot(np.array([np.mean(prostokat[:, 1]), 1]), AyBPrawaWewnetrzna), np.mean(prostokat[:, 1])])
    spodziewanySrodek = polowaOdcinka - 1000 * margines1cm * np.array([1, -AyBPrawaWewnetrzna[0]])
    krawedzPrawaWew, _ = wydobadzKrawedz(RTG, polowaOdcinka, prostokat, spodziewanySrodek, 45, margines1cm)

    # --- right leg small trochanter ---
    prostokat = np.array([
        [np.dot(np.array([kretarzMalyPrawy[1] + 2 * margines1cm, 1]), AyBPrawaWewnetrzna) - 0.5 * margines1cm,
         kretarzMalyPrawy[1] - 2 * margines1cm],
        kretarzMalyPrawy + margines1cm * np.array([1, 5]),
    ])
    katObrotuKrawedzi = np.arctan(-AyBPrawaWewnetrzna[0])
    macierzRotacji = np.array([
        [np.cos(katObrotuKrawedzi), -np.sin(katObrotuKrawedzi)],
        [np.sin(katObrotuKrawedzi), np.cos(katObrotuKrawedzi)],
    ])
    spodziewanySrodek = kretarzMalyPrawy + margines1cm * np.dot(macierzRotacji, np.array([-3, -1]))
    kretarzMalyPrawyKrawedz, _ = wydobadzKrawedz(RTG, kretarzMalyPrawy, prostokat, spodziewanySrodek, 60, margines1cm)

    # --- left leg external ---
    xLinii = np.sort([
        np.dot(np.array([sizeRTG[0], 1]), AyBLewaZewnetrzna),
        np.dot(np.array([kretarzDuzyLewy[1], 1]), AyBLewaZewnetrzna),
    ])
    prostokat = np.array([
        [xLinii[0] - 0.3 * margines1cm, kretarzDuzyLewy[1] + 4 * margines1cm],
        [xLinii[1] + 2 * margines1cm, sizeRTG[0] - 0.5 * margines1cm],
    ])
    polowaOdcinka = np.array([np.dot(np.array([np.mean(prostokat[:, 1]), 1]), AyBLewaZewnetrzna), np.mean(prostokat[:, 1])])
    spodziewanySrodek = polowaOdcinka - 1000 * margines1cm * np.array([1, -AyBLewaZewnetrzna[0]])
    krawedzLewaZew, _ = wydobadzKrawedz(RTG, polowaOdcinka, prostokat, spodziewanySrodek, 45, margines1cm)

    # --- left leg internal ---
    xLinii = np.sort([
        np.dot(np.array([sizeRTG[0], 1]), AyBLewaWewnetrzna),
        np.dot(np.array([kretarzMalyLewy[1], 1]), AyBLewaWewnetrzna),
    ])
    prostokat = np.array([
        [xLinii[0] - 3 * margines1cm, kretarzMalyLewy[1]],
        [xLinii[1] + 0.3 * margines1cm, sizeRTG[0] - 0.5 * margines1cm],
    ])
    polowaOdcinka = np.array([np.dot(np.array([np.mean(prostokat[:, 1]), 1]), AyBLewaWewnetrzna), np.mean(prostokat[:, 1])])
    spodziewanySrodek = polowaOdcinka + 1000 * margines1cm * np.array([1, -AyBLewaWewnetrzna[0]])
    krawedzLewaWew, _ = wydobadzKrawedz(RTG, polowaOdcinka, prostokat, spodziewanySrodek, 45, margines1cm)

    # --- left leg small trochanter ---
    prostokat = np.array([
        kretarzMalyLewy - margines1cm * np.array([1, 2]),
        [np.dot(np.array([kretarzMalyLewy[1] + 2 * margines1cm, 1]), AyBLewaWewnetrzna) + 0.5 * margines1cm,
         kretarzMalyLewy[1] + margines1cm * 5],
    ])
    katObrotuKrawedzi = np.arctan(-AyBLewaWewnetrzna[0])
    macierzRotacji = np.array([
        [np.cos(katObrotuKrawedzi), -np.sin(katObrotuKrawedzi)],
        [np.sin(katObrotuKrawedzi), np.cos(katObrotuKrawedzi)],
    ])
    spodziewanySrodek = kretarzMalyLewy + margines1cm * np.dot(macierzRotacji, np.array([3, -1]))
    kretarzMalyLewyKrawedz, _ = wydobadzKrawedz(RTG, kretarzMalyLewy, prostokat, spodziewanySrodek, 60, margines1cm)

    # --- edge correction and join ---
    krawedzPrawaZew = przytnij_cofniecie_w_glowie(krawedzPrawaZew, AyBPrawaZewnetrzna, True, 0)
    krawedzPrawaWew = przytnij_cofniecie_w_glowie(krawedzPrawaWew, AyBPrawaWewnetrzna, False, np.max(kretarzMalyPrawyKrawedz[:, 1]))
    krawedzLewaZew = przytnij_cofniecie_w_glowie(krawedzLewaZew, AyBLewaZewnetrzna, False, 0)
    krawedzLewaWew = przytnij_cofniecie_w_glowie(krawedzLewaWew, AyBLewaWewnetrzna, True, np.max(kretarzMalyLewyKrawedz[:, 1]))

    guzKulszowyPrawyKrawedz = guz2
    guzKulszowyLewyKrawedz = guz1
    lewa = np.vstack([krawedzLewaWew, kretarzMalyLewyKrawedz, krawedzLewaZew])
    prawa = np.vstack([krawedzPrawaWew, kretarzMalyPrawyKrawedz, krawedzPrawaZew])

    # Trim hip edges to ischial line neighbourhood
    normAB = np.linalg.norm([1, -AxBLiniaKulszowa[0]])
    ABCliniaKulszowa = [-AxBLiniaKulszowa[0], 1, -AxBLiniaKulszowa[1]] / normAB

    guzKulszowyPrawyKrawedzWycieta = guzKulszowyPrawyKrawedz
    lWycieta = 0
    for i in range(guzKulszowyPrawyKrawedz.shape[0]):
        if abs(np.dot(guzKulszowyPrawyKrawedz[i, :], ABCliniaKulszowa)) < PRZYCIECIE / skala:
            lWycieta += 1
            guzKulszowyPrawyKrawedzWycieta[lWycieta - 1, :] = guzKulszowyPrawyKrawedz[i, :]
    guzKulszowyPrawyKrawedzWycieta = guzKulszowyPrawyKrawedzWycieta[:lWycieta, :]

    guzKulszowyLewyKrawedzWycieta = guzKulszowyLewyKrawedz
    lWycieta = 0
    for i in range(guzKulszowyLewyKrawedz.shape[0]):
        if abs(np.dot(guzKulszowyLewyKrawedz[i, :], ABCliniaKulszowa)) < PRZYCIECIE / skala:
            lWycieta += 1
            guzKulszowyLewyKrawedzWycieta[lWycieta - 1, :] = guzKulszowyLewyKrawedz[i, :]
    guzKulszowyLewyKrawedzWycieta = guzKulszowyLewyKrawedzWycieta[:lWycieta, :]

    mapa = np.zeros(RTG.shape)
    mapa = wpisz_punkty_na_mape(mapa, guzKulszowyLewyKrawedzWycieta, 20)
    mapa = wpisz_punkty_na_mape(mapa, guzKulszowyPrawyKrawedzWycieta, 40)
    mapa = wpisz_punkty_na_mape(mapa, lewa, 60)
    mapa = wpisz_punkty_na_mape(mapa, prawa, 80)

    edgeIndices = distance_transform_edt((1 - mapa.astype(bool)), return_indices=True, return_distances=False)
    for x in range(mapa.shape[1]):
        for y in range(mapa.shape[0]):
            if not mapa[y, x]:
                mapa[y, x] = 100 + mapa[edgeIndices[0][y, x], edgeIndices[1][y, x]]

    return list((guzKulszowyLewyKrawedzWycieta, guzKulszowyPrawyKrawedzWycieta, lewa, prawa, mapa))
