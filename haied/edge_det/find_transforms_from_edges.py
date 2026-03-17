"""Edge-based LLD/LOD measurement via ICP registration."""

import numpy as np
from .utils import bisector, dopasuj_okrag_do_guza, prosta_styczna_do_okregow, rotz, przytnij_lewa_do_prawej, rigid3d, T, R
import open3d as o3d
from numpy.linalg import inv


def transformatyZKrawedzi(guzKulszowyLewyKrawedzWycieta, guzKulszowyPrawyKrawedzWycieta, lewa, prawa, punkty, dystansOdniesieniaMM):
    guzKulszowyLewyKrawedzWycieta = guzKulszowyLewyKrawedzWycieta.astype(float)
    guzKulszowyPrawyKrawedzWycieta = guzKulszowyPrawyKrawedzWycieta.astype(float)
    lewa = lewa.astype(float)
    prawa = prawa.astype(float)
    UFNOSC = 3
    NOMINALNY_KAT_PRZYWIEDZENIA = np.deg2rad(6)
    RMS = np.zeros(7)

    lewyPrzegub = punkty[9, :]
    prawyPrzegub = punkty[15, :]
    punktyLewa1 = punkty[4:6, :]
    punktyLewa2 = punkty[6:8, :]
    punktyPrawa1 = punkty[10:12, :]
    punktyPrawa2 = punkty[12:14, :]
    guzyKulszowe = punkty[0:2, :]
    lzyKelleera = punkty[2:4, :]
    kretarzDuzyPrawy = punkty[14, :]
    kretarzDuzyLewy = punkty[8, :]
    YkretarzMalyLewy = punkty[16, 1]
    YkretarzDuzyLewy = punkty[8, 1]

    dystansOdniesieniaPiksele = np.linalg.norm(punkty[19, :] - punkty[18, :])
    skala = dystansOdniesieniaMM / dystansOdniesieniaPiksele

    AyBOsPrawej = bisector(punktyPrawa1, punktyPrawa2)
    AyBOsLewej = bisector(punktyLewa1, punktyLewa2)

    rozstawXguzow = guzyKulszowe[0, 0] - guzyKulszowe[1, 0]
    if rozstawXguzow < 0:
        temp = np.copy(guzyKulszowe[0, :])
        guzyKulszowe[0, :] = guzyKulszowe[1, :]
        guzyKulszowe[1, :] = temp

    prawyGuzSrodek, prawyGuzR, RMS[2] = dopasuj_okrag_do_guza(guzKulszowyPrawyKrawedzWycieta, guzyKulszowe[1, :])
    lewyGuzSrodek, lewyGuzR, RMS[3] = dopasuj_okrag_do_guza(guzKulszowyLewyKrawedzWycieta, guzyKulszowe[0, :])

    AxBliniaKulszowaKrawedzie = prosta_styczna_do_okregow(lewyGuzSrodek, lewyGuzR, prawyGuzSrodek, prawyGuzR)
    AyBOsSymetriiGuzy = [-AxBliniaKulszowaKrawedzie[0], np.mean(lzyKelleera[0:2, 0]) + AxBliniaKulszowaKrawedzie[0] * np.mean(lzyKelleera[0:2, 1])]

    TL = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])

    minYlewa = YkretarzMalyLewy - 0.5 * (YkretarzMalyLewy - YkretarzDuzyLewy)

    lewaWycieta = np.copy(lewa)
    lWycieta = 0
    for i in range(len(lewa)):
        if lewa[i, 1] > minYlewa:
            lWycieta += 1
            lewaWycieta[lWycieta - 1, :] = lewa[i, :]
    lewaWycieta = lewaWycieta[: lWycieta - 1, :]

    x0 = np.zeros(3)
    x0[2] = np.arctan(AyBOsPrawej[0]) + np.arctan(AyBOsLewej[0])
    rz = rotz(x0[2])
    kgT = rz[0:2, 0:2] @ kretarzDuzyLewy
    x0[0] = -kgT[0] - kretarzDuzyPrawy[0]
    x0[1] = -kgT[1] + kretarzDuzyPrawy[1]

    transformation_scale = 0.01

    Trys0icp = rigid3d(rz, [x0[0], x0[1], 0])
    Trys0 = rz.copy()
    Trys0[:2, 2] = [x0[0], x0[1]]

    lewaPrzycieta = przytnij_lewa_do_prawej(lewaWycieta, prawa, Trys0, UFNOSC)

    prawaLustro = (TL @ prawa.conj().T).conj().T
    ptCloudL = o3d.geometry.PointCloud()
    ptCloudL.points = o3d.utility.Vector3dVector(lewaPrzycieta * transformation_scale)
    ptCloudPLustro = o3d.geometry.PointCloud()
    ptCloudPLustro.points = o3d.utility.Vector3dVector(prawaLustro * transformation_scale)
    Trys0icp[:3, 3] = Trys0icp[:3, 3] * transformation_scale
    max_correspondence_dist = float(
        int(dystansOdniesieniaPiksele * (500.0 / dystansOdniesieniaMM)) * transformation_scale
    )
    reg_p2p = o3d.pipelines.registration.registration_icp(
        ptCloudL,
        ptCloudPLustro,
        max_correspondence_distance=max_correspondence_dist,
        init=Trys0icp,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=100000, relative_fitness=1e-09, relative_rmse=1e-09
        ),
    )
    tformX0 = reg_p2p.transformation

    TrysICP_T = np.identity(3)
    TrysICP_T[:2, :2] = tformX0[:2, :2]
    TrysICP_T[:2, 2] = tformX0[:2, 3] / transformation_scale

    lewaPrzycieta = przytnij_lewa_do_prawej(lewaWycieta, prawa, TrysICP_T, UFNOSC)

    ptCloudL = o3d.geometry.PointCloud()
    ptCloudL.points = o3d.utility.Vector3dVector(lewaPrzycieta * transformation_scale)

    reg_p2p = o3d.pipelines.registration.registration_icp(
        ptCloudL,
        ptCloudPLustro,
        max_correspondence_distance=max_correspondence_dist,
        init=Trys0icp,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=10000, relative_fitness=1e-09, relative_rmse=1e-09
        ),
    )
    tformX0 = reg_p2p.transformation
    RMS[5] = reg_p2p.inlier_rmse
    indeks = 0
    TablicaTransformat = np.zeros((3, 3, 5))
    TablicaRMS = np.zeros(5)

    for dy in np.arange(-20 / skala, 21 / skala, 10 / skala):
        Trys0icp = tformX0.copy()
        Trys0icp[1, 2] = tformX0[1, 2] + dy * transformation_scale

        reg_p2p = o3d.pipelines.registration.registration_icp(
            ptCloudL,
            ptCloudPLustro,
            max_correspondence_distance=max_correspondence_dist,
            init=Trys0icp,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=10000, relative_fitness=1e-09, relative_rmse=1e-09
            ),
        )
        tformXi = reg_p2p.transformation
        TablicaRMS[indeks] = reg_p2p.inlier_rmse
        TrysICP_T = np.identity(3)
        TrysICP_T[:2, :2] = tformXi[:2, :2]
        TrysICP_T[:2, 2] = tformXi[:2, 3] / transformation_scale
        TablicaTransformat[:, :, indeks] = TrysICP_T
        indeks += 1

    RMS[6] = np.min(TablicaRMS)
    indeks = np.argmin(TablicaRMS)

    TrysICP_T = TablicaTransformat[:, :, indeks]
    Trys = TrysICP_T

    xl = lewyPrzegub[0]
    yl = lewyPrzegub[1]
    xp = prawyPrzegub[0]
    yp = prawyPrzegub[1]
    ap0 = AyBOsPrawej[0]
    al0 = AyBOsLewej[0]

    tl0 = np.arctan(al0)
    tp0 = np.arctan(ap0)
    am = AyBOsSymetriiGuzy[0]
    bm = AyBOsSymetriiGuzy[1]
    tm = np.arctan(am)
    trys = np.arctan2(Trys[1, 0], Trys[0, 0])
    dtlp = (trys - tp0 - tl0) / 2.0
    tl = tl0 + dtlp
    tp = tp0 + dtlp

    T1 = T(xl, yl) @ R(-(tl - tm + NOMINALNY_KAT_PRZYWIEDZENIA)) @ T(-xl, -yl)
    T2 = T(bm, 0) @ R(-tm) @ TL @ R(tm) @ T(-bm, 0)
    T4 = T(xp, yp) @ R(-(NOMINALNY_KAT_PRZYWIEDZENIA + tm - tp)) @ T(-xp, -yp)
    T5 = TL

    Topwp = R(tm) @ inv(T2) @ inv(T1) @ inv(Trys) @ inv(T5) @ inv(T4) @ R(-tm)
    op = Topwp[0, 2]
    wp = -Topwp[1, 2]

    wydluzeniePrawejMM = wp * skala
    offsetPrawejMM = op * skala

    return wydluzeniePrawejMM, offsetPrawejMM, prawyGuzR, prawyGuzSrodek, lewyGuzR, lewyGuzSrodek, AyBOsSymetriiGuzy, AxBliniaKulszowaKrawedzie, T1, T2, T(op, -wp), T4
