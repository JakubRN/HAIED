"""Single anatomical edge detection via Canny + wavefront propagation."""

import numpy as np
import cv2
from .utils import norm_pi_pi, find_longest_angle_connection, log_matrix_to_points_list, draw_line
from scipy.ndimage import distance_transform_edt
from skimage import feature


def wydobadzKrawedz(RTG, punktKrawedzi, prostokatXldYldXpgYpg, srodekLuku, tolerancjaGradientuDeg, margines1cm):
    SIGMA_FILTRA = int(np.round(margines1cm / 10))
    MAKSYMALNY_DYSTANS_DO_POLACZENIA = int(1 * margines1cm)
    MAKSYMALNY_DYSTANS_DO_POLACZENIA_PROMIENIOWO = MAKSYMALNY_DYSTANS_DO_POLACZENIA / 2
    MAKSYMALNA_ODLEGLOSC_OD_OKREGU_ESTYMOWANEGO = int(2 * margines1cm)
    PRZESUNIECIE_PUNKTU_NA_ZEWNATRZ = int(0.2 * margines1cm)

    sRy, sRx = RTG.shape
    prostokatXldYldXpgYpg = np.round(prostokatXldYldXpgYpg).astype(int)
    prostokatXldYldXpgYpg = np.array([
        [max(1, prostokatXldYldXpgYpg[0, 0]), max(1, prostokatXldYldXpgYpg[0, 1])],
        [min(sRx, prostokatXldYldXpgYpg[1, 0]), min(sRy, prostokatXldYldXpgYpg[1, 1])],
    ])
    wycinekRTG = RTG[
        prostokatXldYldXpgYpg[0, 1] : prostokatXldYldXpgYpg[1, 1],
        prostokatXldYldXpgYpg[0, 0] : prostokatXldYldXpgYpg[1, 0],
    ]
    I = wycinekRTG.astype(float)
    sIy, sIx = I.shape
    srodek = srodekLuku - prostokatXldYldXpgYpg[0, :] + 1
    punkt = (np.round(punktKrawedzi - prostokatXldYldXpgYpg[0, :]) + 1).astype(np.uint32)
    promienPunktu = np.linalg.norm(srodek - punkt)
    kierunekPunktu = np.arctan2(srodek[1] - punkt[1], srodek[0] - punkt[0])

    frtg = cv2.GaussianBlur(
        I,
        ksize=(4 * SIGMA_FILTRA + 7, 4 * SIGMA_FILTRA + 7),
        sigmaX=SIGMA_FILTRA,
        sigmaY=SIGMA_FILTRA,
        borderType=cv2.BORDER_REPLICATE,
    )

    Gx = cv2.Sobel(frtg, cv2.CV_64F, 1, 0, ksize=3)
    Gy = cv2.Sobel(frtg, cv2.CV_64F, 0, 1, ksize=3)

    PercentOfPixelsNotEdges = 0.7
    ThresholdRatio = 0.4

    magGrad = np.hypot(Gx, Gy)
    magmax = np.max(magGrad)
    if magmax > 0:
        magGrad = magGrad / magmax

    counts, bin_edges = np.histogram(magGrad, bins=64, range=(0, 1))
    cumulative_sum = np.cumsum(counts)
    total_pixels = magGrad.size
    target = PercentOfPixelsNotEdges * total_pixels

    highThresh_idx = np.where(cumulative_sum > target)[0][0]
    highThresh = bin_edges[highThresh_idx] * magmax
    lowThresh = ThresholdRatio * highThresh

    BW = feature.canny(np.uint8(frtg), sigma=3, low_threshold=lowThresh, high_threshold=highThresh)

    theta = np.arctan2(Gy, Gx)

    kierSrodek = np.zeros_like(I)
    dysSrodek = np.zeros_like(I)
    for x in range(sIx):
        for y in range(sIy):
            kierSrodek[y, x] = np.arctan2(srodek[1] - y, srodek[0] - x)
            dysSrodek[y, x] = np.linalg.norm([srodek[1] - y, srodek[0] - x])

    rozKier = np.abs(norm_pi_pi(kierSrodek - theta))
    rozKierPunktu = norm_pi_pi(kierSrodek - kierunekPunktu)
    rozKierPunktuNormalizowana = 3 * rozKierPunktu * promienPunktu / MAKSYMALNY_DYSTANS_DO_POLACZENIA_PROMIENIOWO

    macierzWag = 1 + 3 * np.abs(dysSrodek - (promienPunktu + PRZESUNIECIE_PUNKTU_NA_ZEWNATRZ)) / MAKSYMALNY_DYSTANS_DO_POLACZENIA_PROMIENIOWO
    macierzWag1 = np.ones_like(I, dtype=float)

    krawedzieDoObliczen = BW & (rozKier < tolerancjaGradientuDeg * np.pi / 180)
    krawedzieDoObliczen = krawedzieDoObliczen & (np.abs(dysSrodek - promienPunktu) < MAKSYMALNA_ODLEGLOSC_OD_OKREGU_ESTYMOWANEGO)

    n, L = cv2.connectedComponents(krawedzieDoObliczen.astype(np.uint8), connectivity=8)
    n = n - 1
    if n == 0:
        raise RuntimeError("edge not found, cannot continue")

    edgeIndices = distance_transform_edt(1 - krawedzieDoObliczen.astype(np.uint8), return_indices=True, return_distances=False)
    closestEdgeIndex = L[edgeIndices[0][punkt[1], punkt[0]], edgeIndices[1][punkt[1], punkt[0]]]

    konceLewe = np.zeros((n, 2), dtype=int)
    koncePrawe = np.zeros((n, 2), dtype=int)
    jakoscKrawedzi = np.zeros(n, dtype=float)
    krawedzDodana = np.zeros(n, dtype=bool)
    krawedzieNierozgalezione = np.zeros_like(L, dtype=int)

    for i in range(n):
        krawedzI = (L == i + 1).astype(np.uint8)
        krawedzNierozgaleziona, maxCost, x1, y1, x2, y2 = find_longest_angle_connection(
            krawedzI, rozKierPunktuNormalizowana, macierzWag1
        )
        katKonca1 = rozKierPunktuNormalizowana[y1, x1]
        katKonca2 = rozKierPunktuNormalizowana[y2, x2]
        if katKonca1 - katKonca2 > 0:
            konceLewe[i, :] = [x1, y1]
            koncePrawe[i, :] = [x2, y2]
        else:
            konceLewe[i, :] = [x2, y2]
            koncePrawe[i, :] = [x1, y1]
        krawedzieNierozgalezione += (i + 1) * krawedzNierozgaleziona.astype(int)
        jakoscKrawedzi[i] = np.sum(krawedzNierozgaleziona / macierzWag)

    kolejnoscKrawedzi = np.argsort(jakoscKrawedzi)[::-1]
    koniecPrawy = koncePrawe[closestEdgeIndex - 1]
    koniecLewy = konceLewe[closestEdgeIndex - 1]
    krawedzPolaczona = krawedzieNierozgalezione == closestEdgeIndex
    krawedzDodana[closestEdgeIndex - 1] = True

    # Join edges rightward
    cosDodano = True
    while cosDodano:
        cosDodano = False
        for lewySortowany in range(n):
            lewy = kolejnoscKrawedzi[lewySortowany]
            if krawedzDodana[lewy]:
                continue
            odleglosc = np.linalg.norm(koniecPrawy - konceLewe[lewy])
            roznicaPromieni = np.abs(
                dysSrodek[konceLewe[lewy, 1], konceLewe[lewy, 0]]
                - dysSrodek[koniecPrawy[1], koniecPrawy[0]]
            )
            roznicaKatowa = kierSrodek[koniecPrawy[1], koniecPrawy[0]] - kierSrodek[konceLewe[lewy, 1], konceLewe[lewy, 0]]
            roznicaKatowa = (roznicaKatowa + 3 * np.pi) % (2 * np.pi) - np.pi
            roznicaKatowaDoPrawego = norm_pi_pi(
                kierSrodek[koniecPrawy[1], koniecPrawy[0]] - kierSrodek[koncePrawe[lewy, 1], koncePrawe[lewy, 0]]
            )
            if (
                odleglosc < MAKSYMALNY_DYSTANS_DO_POLACZENIA
                and roznicaPromieni < MAKSYMALNY_DYSTANS_DO_POLACZENIA_PROMIENIOWO
                and roznicaKatowaDoPrawego > 0
            ):
                if roznicaKatowa > 0:
                    krawedzPolaczona = draw_line(
                        krawedzPolaczona, konceLewe[lewy, 0], konceLewe[lewy, 1], koniecPrawy[0], koniecPrawy[1]
                    )
                    krawedzPolaczona = krawedzPolaczona | (krawedzieNierozgalezione == lewy + 1)
                    koniecPrawy = koncePrawe[lewy]
                    krawedzDodana[lewy - 1] = True
                    cosDodano = True
                    break
                else:
                    edgeIndexesOdLewej = distance_transform_edt(
                        (krawedzieNierozgalezione != (lewy + 1)).astype(np.uint8), return_indices=True, return_distances=False
                    )
                    prawieKoniecLewyY, prawieKoniecLewyX = edgeIndexesOdLewej[:, koniecPrawy[1], koniecPrawy[0]]

                    edgeIndexesOdPrawej = distance_transform_edt(
                        1 - krawedzPolaczona.astype(bool), return_indices=True, return_distances=False
                    )
                    prawieKoniecPrawyY, prawieKoniecPrawyX = edgeIndexesOdPrawej[:, konceLewe[lewy, 1], konceLewe[lewy, 0]]

                    roznicaKatowa = kierSrodek[prawieKoniecPrawyY, prawieKoniecPrawyX] - kierSrodek[prawieKoniecLewyY, prawieKoniecLewyX]
                    roznicaKatowa = (roznicaKatowa + 3 * np.pi) % (2 * np.pi) - np.pi
                    if roznicaKatowa > 0:
                        krawedzPrzycieta = krawedzieNierozgalezione == (lewy + 1)
                        krawedzPolaczona = krawedzPolaczona | krawedzPrzycieta
                        krawedzPolaczona = draw_line(
                            krawedzPolaczona,
                            prawieKoniecPrawyX, prawieKoniecPrawyY,
                            prawieKoniecLewyX, prawieKoniecLewyY,
                        )
                        koniecPrawy = koncePrawe[lewy]
                        krawedzDodana[lewy] = True
                        cosDodano = True
                        break

    # Join edges leftward
    cosDodano = True
    while cosDodano:
        cosDodano = False
        for prawySortowany in range(n):
            prawy = kolejnoscKrawedzi[prawySortowany]
            if krawedzDodana[prawy]:
                continue
            odleglosc = np.linalg.norm(koniecLewy - koncePrawe[prawy])
            roznicaPromieni = np.abs(
                dysSrodek[koncePrawe[prawy, 1], koncePrawe[prawy, 0]]
                - dysSrodek[koniecLewy[1], koniecLewy[0]]
            )
            roznicaKatowa = -(
                kierSrodek[koniecLewy[1], koniecLewy[0]] - kierSrodek[koncePrawe[prawy, 1], koncePrawe[prawy, 0]]
            )
            roznicaKatowa = (roznicaKatowa + 3 * np.pi) % (2 * np.pi) - np.pi
            roznicaKatowaDoLewego = norm_pi_pi(
                -(kierSrodek[koniecLewy[1], koniecLewy[0]] - kierSrodek[konceLewe[prawy, 1], konceLewe[prawy, 0]])
            )
            if (
                odleglosc < MAKSYMALNY_DYSTANS_DO_POLACZENIA
                and roznicaPromieni < MAKSYMALNY_DYSTANS_DO_POLACZENIA_PROMIENIOWO
                and roznicaKatowaDoLewego > 0
            ):
                if roznicaKatowa > 0:
                    krawedzPolaczona = draw_line(
                        krawedzPolaczona, koncePrawe[prawy, 0], koncePrawe[prawy, 1], koniecLewy[0], koniecLewy[1]
                    )
                    krawedzPolaczona = krawedzPolaczona | (krawedzieNierozgalezione == prawy + 1)
                    koniecLewy = konceLewe[prawy]
                    krawedzDodana[prawy] = True
                    cosDodano = True
                    break
                else:
                    edgeIndexesOdLewej = distance_transform_edt(
                        (krawedzieNierozgalezione != (prawy + 1)).astype(np.uint8), return_indices=True, return_distances=False
                    )
                    prawieKoniecPrawyY, prawieKoniecPrawyX = edgeIndexesOdLewej[:, koniecLewy[1], koniecLewy[0]]

                    edgeIndexesOdPrawej = distance_transform_edt(
                        1 - krawedzPolaczona.astype(bool), return_indices=True, return_distances=False
                    )
                    prawieKoniecLewyY, prawieKoniecLewyX = edgeIndexesOdPrawej[:, koncePrawe[prawy, 1], koncePrawe[prawy, 0]]

                    roznicaKatowa = kierSrodek[prawieKoniecPrawyY, prawieKoniecPrawyX] - kierSrodek[prawieKoniecLewyY, prawieKoniecLewyX]
                    roznicaKatowa = (roznicaKatowa + 3 * np.pi) % (2 * np.pi) - np.pi
                    if roznicaKatowa > 0:
                        krawedzPrzycieta = krawedzieNierozgalezione == (prawy + 1)
                        krawedzPolaczona = krawedzPolaczona | krawedzPrzycieta
                        krawedzPolaczona = draw_line(
                            krawedzPolaczona,
                            prawieKoniecPrawyX, prawieKoniecPrawyY,
                            prawieKoniecLewyX, prawieKoniecLewyY,
                        )
                        koniecLewy = konceLewe[prawy]
                        krawedzDodana[prawy] = True
                        cosDodano = True
                        break

    krawedzNierozgaleziona, maxCost = find_longest_angle_connection(
        krawedzPolaczona, rozKierPunktuNormalizowana, macierzWag1
    )[:2]

    prostokatXldYldXpgYpg = prostokatXldYldXpgYpg.astype(int)
    krawedz = np.zeros_like(RTG, dtype=bool)
    krawedz[
        prostokatXldYldXpgYpg[0, 1] : prostokatXldYldXpgYpg[1, 1],
        prostokatXldYldXpgYpg[0, 0] : prostokatXldYldXpgYpg[1, 0],
    ] = krawedzNierozgaleziona
    krawedzLista = log_matrix_to_points_list(krawedz)

    return krawedzLista, maxCost
