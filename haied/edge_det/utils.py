"""Geometric utilities for edge detection and transform calculation."""

import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt
from scipy.optimize import least_squares


def log_matrix_to_points_list(input_data):
    data = np.array(input_data, dtype=bool)
    lp = np.sum(data)
    sizeF = data.shape
    liczbaPunktow = 0
    xyzPoints = np.zeros((lp, 3), dtype=float)

    for y in range(sizeF[0]):
        for x in range(sizeF[1]):
            if data[y, x]:
                liczbaPunktow += 1
                xyzPoints[liczbaPunktow - 1, :] = [x + 1, y + 1, 1]

    return xyzPoints[:liczbaPunktow, :]


def line_through_points(points):
    X = np.column_stack((points[:2, 0], np.ones(2)))
    Y = points[:2, 1]

    if points[0, 0] == points[1, 0]:
        AB = [0, 0]
    else:
        AB = np.linalg.solve(X, Y)

    return AB


def transposed_line_through_points(points):
    swapped_points = np.column_stack((points[:, 1], points[:, 0]))
    return line_through_points(swapped_points)


def find_longest_angle_connection(krawedzRozgaleziona, rozKierPunktuNormalizowana, macierzWag):
    kier = rozKierPunktuNormalizowana
    prawieInf = 1000000
    kierMin = np.min(np.minimum(prawieInf, prawieInf * (krawedzRozgaleziona == 0) + kier + (macierzWag - 1)), axis=None)
    kierMax = np.max(np.maximum(-prawieInf, -prawieInf * (krawedzRozgaleziona == 0) + kier - (macierzWag - 1)), axis=None)

    nKierMin = np.argmin(np.minimum(prawieInf, prawieInf * (krawedzRozgaleziona == 0) + kier + (macierzWag - 1)), axis=None)
    nKierMax = np.argmax(np.maximum(-prawieInf, -prawieInf * (krawedzRozgaleziona == 0) + kier - (macierzWag - 1)), axis=None)

    y_start, x_start = np.unravel_index(nKierMin, krawedzRozgaleziona.shape)
    endY, endX = np.unravel_index(nKierMax, krawedzRozgaleziona.shape)

    wagi = macierzWag

    startPoint = [x_start, y_start]
    wavefrontImage = np.full(krawedzRozgaleziona.shape, np.inf)
    wavefrontImage[startPoint[1], startPoint[0]] = 0
    queue = [startPoint]

    neighborhood = np.array([[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]])
    kosztPrzejscia = np.linalg.norm(neighborhood, axis=1)

    while len(queue) > 0:
        currentPoint = queue[0]
        queue = queue[1:]
        for i in range(neighborhood.shape[0]):
            neighbor = currentPoint + neighborhood[i]
            if (0 <= neighbor[0] < krawedzRozgaleziona.shape[1] and
                    0 <= neighbor[1] < krawedzRozgaleziona.shape[0]):
                if krawedzRozgaleziona[neighbor[1], neighbor[0]]:
                    cost = (wavefrontImage[currentPoint[1], currentPoint[0]] +
                            kosztPrzejscia[i] * wagi[currentPoint[1], currentPoint[0]])
                    if cost < wavefrontImage[neighbor[1], neighbor[0]]:
                        wavefrontImage[neighbor[1], neighbor[0]] = cost
                        queue.append(neighbor)

    maxCost = wavefrontImage[endY, endX]

    if maxCost == np.inf:
        return krawedzRozgaleziona, maxCost, x_start, y_start, endX, endY

    path = [endX, endY]
    currentPoint = [endX, endY]
    krawedzNierozgaleziona = np.zeros_like(krawedzRozgaleziona, dtype=bool)
    krawedzNierozgaleziona[currentPoint[1], currentPoint[0]] = True

    while not np.array_equal(currentPoint, startPoint):
        for i in range(neighborhood.shape[0]):
            neighbor = currentPoint + neighborhood[i]
            if (0 <= neighbor[0] < krawedzRozgaleziona.shape[1] and
                    0 <= neighbor[1] < krawedzRozgaleziona.shape[0]):
                if wavefrontImage[neighbor[1], neighbor[0]] < wavefrontImage[currentPoint[1], currentPoint[0]]:
                    path.append(list(neighbor))
                    currentPoint = neighbor
                    krawedzNierozgaleziona[currentPoint[1], currentPoint[0]] = True

    return krawedzNierozgaleziona, maxCost, x_start, y_start, endX, endY


def draw_line(linieLaczace, x1, y1, x2, y2):
    dx = abs(x2 - x1)
    dy = abs(y2 - y1)
    sx = 1 if x1 < x2 else -1
    sy = 1 if y1 < y2 else -1
    err = dx - dy

    while x1 != x2 or y1 != y2:
        linieLaczace[y1, x1] = True
        e2 = 2 * err
        if e2 > -dy:
            err = err - dy
            x1 = x1 + sx
        if e2 < dx:
            err = err + dx
            y1 = y1 + sy

    linieLaczace[y2, x2] = True
    return linieLaczace


def norm_pi_pi(input):
    return np.mod(input + 3 * np.pi, 2 * np.pi) - np.pi


def przytnij_cofniecie_w_glowie(krawedz, AB, krawedz_lewa_rysunkowo, Ymin):
    min_krawedz = np.min(krawedz[:, :2], axis=0)
    max_krawedz = np.max(krawedz[:, :2], axis=0)
    znak = 1 - 2 * krawedz_lewa_rysunkowo
    dystans_x_od_linii = krawedz[:, 0] - (AB[0] * krawedz[:, 1] + AB[1])
    odsuniecie, ind_max = znak * dystans_x_od_linii.max(), znak * dystans_x_od_linii.argmax()
    przycinaj = krawedz[ind_max, 1] - min_krawedz[1] < 0.25 * (max_krawedz[1] - min_krawedz[1])
    n_przycieta = 0
    przycieta = np.zeros_like(krawedz)

    for i in range(krawedz.shape[0]):
        if (krawedz[i, 1] >= krawedz[ind_max, 1] or not przycinaj) and (krawedz[i, 1] >= Ymin):
            n_przycieta += 1
            przycieta[n_przycieta - 1] = krawedz[i]

    return przycieta[:n_przycieta, :]


def wpisz_punkty_na_mape(mapa, lista, wartosc):
    for i in range(lista.shape[0]):
        mapa[int(lista[i, 1]), int(lista[i, 0])] = wartosc
    return mapa


def prosta_styczna_do_okregow(center1, radius1, center2, radius2):
    distance = np.linalg.norm(center2 - center1)

    if distance > abs(radius1 - radius2):
        alpha = np.arccos((radius1 - radius2) / distance)
        beta = np.arctan2(center2[1] - center1[1], center2[0] - center1[0])

        tangent_points1 = np.array([
            [center1[0] + radius1 * np.cos(beta + alpha), center1[1] + radius1 * np.sin(beta + alpha)],
            [center1[0] + radius1 * np.cos(beta - alpha), center1[1] + radius1 * np.sin(beta - alpha)],
        ])
        tangent_points2 = np.array([
            [center2[0] + radius2 * np.cos(beta + alpha), center2[1] + radius2 * np.sin(beta + alpha)],
            [center2[0] + radius2 * np.cos(beta - alpha), center2[1] + radius2 * np.sin(beta - alpha)],
        ])

        if center2[0] > center1[0]:
            tangent_points1 = tangent_points1[0, :]
            tangent_points2 = tangent_points2[0, :]
        else:
            tangent_points1 = tangent_points1[1, :]
            tangent_points2 = tangent_points2[1, :]

        return line_through_points(np.array([tangent_points1, tangent_points2]))
    else:
        return None


def bisector(punkty1, punkty2):
    L1 = transposed_line_through_points(punkty1)
    L2 = transposed_line_through_points(punkty2)

    nL1 = (1 + L1[0] ** 2) ** 0.5
    nL2 = (1 + L2[0] ** 2) ** 0.5
    wspx = 1 / nL1 + 1 / nL2
    wspy = -L1[0] / nL1 - L2[0] / nL2
    wspwol = -L1[1] / nL1 - L2[1] / nL2

    A = -wspy / wspx
    B = -wspwol / wspx

    return np.array([A, B])


def przytnij_lewa_do_prawej(lewa, prawa, T_mat, ufnosc):
    przycieta = lewa.copy()
    TL = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    n = lewa.shape[0]
    lewaT = np.round(TL @ T_mat @ lewa.conj().T).conj().T
    minSumy = np.floor(np.min(np.vstack((prawa, lewaT)), axis=0))
    maxSumy = np.ceil(np.max(np.vstack((prawa, lewaT)), axis=0))

    prawaM = np.zeros((int(maxSumy[1] - minSumy[1] + 1), int(maxSumy[0] - minSumy[0] + 1)), dtype=int)
    prawa_indices = ((prawa[:, 1] - minSumy[1]).astype(int), (prawa[:, 0] - minSumy[0]).astype(int))
    prawaM[prawa_indices] = 1

    odlegloscOdPrawej = distance_transform_edt((1 - prawaM.astype(bool)), return_indices=False, return_distances=True)
    lewa_indices = ((lewaT[:, 1] - minSumy[1]).astype(int), (lewaT[:, 0] - minSumy[0]).astype(int))
    lewaOdleglosci = odlegloscOdPrawej[lewa_indices]
    odlegloscSrednia = np.mean(lewaOdleglosci)
    lPrzycieta = 0
    oknoX = int(np.ceil(ufnosc * odlegloscSrednia))
    oknoY = int(np.ceil(ufnosc * odlegloscSrednia / 4))

    for i in range(n):
        minX = max(int(lewaT[i, 0] - minSumy[0] - oknoX), 0)
        maxX = min(int(lewaT[i, 0] - minSumy[0] + oknoX), int(maxSumy[0] - minSumy[0] + 1))
        minY = max(int(lewaT[i, 1] - minSumy[1] - oknoY), 0)
        maxY = min(int(lewaT[i, 1] - minSumy[1] + oknoY), int(maxSumy[1] - minSumy[1] + 1))

        if np.sum(prawaM[minY:maxY, minX:maxX]) > 0:
            przycieta[lPrzycieta] = lewa[i]
            lPrzycieta += 1

    return przycieta[:lPrzycieta, :]


def fitcircle(data):
    def fun(params, data):
        x0, y0, R = params
        x, y = data
        return (x - x0) ** 2 + (y - y0) ** 2 - R ** 2

    initial_guess = (0, 0, 1)
    result = least_squares(fun, initial_guess, args=(data,))
    x0, y0, R = result.x
    return np.array([x0, y0]), abs(R), result.cost


def dopasuj_okrag_do_guza(guzKulszowyKrawedz, wierzcholekGuza):
    if guzKulszowyKrawedz.shape[0] > 2:
        guzSrodek, guzR, RMS = fitcircle(guzKulszowyKrawedz[:, :2].conj().T)
        if guzSrodek[1] > wierzcholekGuza[1]:
            guzSrodek = wierzcholekGuza
            guzR = 0.01
            RMS = 0
    else:
        guzSrodek = wierzcholekGuza
        guzR = 0.01
        RMS = 0
    return guzSrodek, guzR, RMS


def rotz(angle):
    c = np.cos(angle)
    s = np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rigid3d(rotation_matrix, translation_vector):
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = translation_vector
    return transformation_matrix


def T(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], dtype=np.float32)


def R(theta):
    return np.array(
        [[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]],
        dtype=np.float32,
    )
