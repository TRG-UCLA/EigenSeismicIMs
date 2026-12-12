"""OpenSeesPy ports of the helper procedures of the Elkady-Lignos archetype steel SMF models
(github.com/amaelkady/OpenSEES_Models_SMF, 2019, GPL-3.0): Spring_IMK, Spring_PZ, ConstructPanel_Rectangle,
Spring_Rigid, Spring_Zero. Expressions are transcribed term by term. The random perturbations of the original
(lognormal with standard deviation 1e-9) are replaced by the medians. Units: kip, inch, second."""

def tdiv(a, b):
    """Division with the semantics of Tcl's expr: two integer operands give integer (floor) division."""
    return a // b if isinstance(a, int) and isinstance(b, int) else a / b

def Spring_IMK(ops, SpringID, NodeI, NodeJ, E, Fy, Ix, d, htw, bftf, ry, L, Ls, Lb, My, PgPye, CompositeFlag, ConnectionType, Units):
    n = 10.0
    if Units == 1: c1, c2, c3, c4 = 1.0, 1.0, 25.4, 1000.0
    else: c1, c2, c3, c4 = 25.4, 6.895, 1.0, 1.0
    K = (n + 1.0) * 6 * E * Ix / L
    ke = lambda: 6 * E * Ix / L
    def flags(theta_p, theta_pc):
        if CompositeFlag == 0:
            MyPMy, MyNMy, McMyP, McMyN = 1.0, 1.0, 1.1, 1.1
            theta_y = My / ke()
            tp = theta_p - (McMyP - 1.0) * My / ke(); tpc = theta_pc + theta_y + (McMyP - 1.0) * My / ke()
            return MyPMy, MyNMy, McMyP, McMyN, tp, tp, tpc, tpc, 0.2, 1.0, 1.0, 0.4, 0.4
        MyPMy, MyNMy, McMyP, McMyN = 1.35, 1.25, 1.30, 1.05
        theta_y = My / ke()
        tp_p = theta_p - (McMyP - 1.0) * My / ke(); tp_n = theta_p - (McMyN - 1.0) * My / ke()
        tpc_p = theta_pc + theta_y + (McMyP - 1.0) * My / ke(); tpc_n = theta_pc + theta_y + (McMyN - 1.0) * My / ke()
        return MyPMy, MyNMy, McMyP, McMyN, 1.80 * tp_p, 0.95 * tp_n, 1.35 * tpc_p, 0.95 * tpc_n, 0.2, 1.15, 1.0, 0.3, 0.2
    fyr = c2 * Fy * c4 / 355
    if ConnectionType == 0:          # reduced beam section
        theta_p = 0.19 * pow(htw, -0.314) * pow(bftf, -0.100) * pow(tdiv(Lb, ry), -0.185) * pow(tdiv(Ls, d), 0.113) * pow(c1 * d / 533, -0.760) * pow(fyr, -0.070)
        theta_pc = 9.52 * pow(htw, -0.513) * pow(bftf, -0.863) * pow(tdiv(Lb, ry), -0.108) * pow(fyr, -0.360)
        Lmda = 585 * pow(htw, -1.140) * pow(bftf, -0.632) * pow(tdiv(Lb, ry), -0.205) * pow(fyr, -0.391)
        MyPMy, MyNMy, McMyP, McMyN, theta_p_P, theta_p_N, theta_pc_P, theta_pc_N, theta_u, D_P, D_N, Res_P, Res_N = flags(theta_p, theta_pc)
    elif ConnectionType == 1:        # other than reduced beam section
        if d > c3 * 21.0:
            theta_p = 0.318 * pow(htw, -0.550) * pow(bftf, -0.345) * pow(tdiv(Lb, ry), -0.023) * pow(tdiv(Ls, d), 0.090) * pow(c1 * d / 533, -0.330) * pow(fyr, -0.130)
            theta_pc = 7.500 * pow(htw, -0.610) * pow(bftf, -0.710) * pow(tdiv(Lb, ry), -0.110) * pow(c1 * d / 533, -0.161) * pow(fyr, -0.320)
            Lmda = 536 * pow(htw, -1.260) * pow(bftf, -0.525) * pow(tdiv(Lb, ry), -0.130) * pow(fyr, -0.291)
        else:
            theta_p = 0.0865 * pow(htw, -0.360) * pow(bftf, -0.140) * pow(tdiv(Ls, d), 0.340) * pow(c1 * d / 533, -0.721) * pow(fyr, -0.230)
            theta_pc = 5.6300 * pow(htw, -0.565) * pow(bftf, -0.800) * pow(c1 * d / 533, -0.280) * pow(fyr, -0.430)
            Lmda = 495 * pow(htw, -1.340) * pow(bftf, -0.595) * pow(fyr, -0.360)
        MyPMy, MyNMy, McMyP, McMyN, theta_p_P, theta_p_N, theta_pc_P, theta_pc_N, theta_u, D_P, D_N, Res_P, Res_N = flags(theta_p, theta_pc)
    elif ConnectionType == 2:        # column
        theta_p = min(294 * pow(htw, -1.700) * pow(tdiv(Lb, ry), -0.700) * pow(1 - PgPye, 1.600), 0.2)
        theta_pc = min(90 * pow(htw, -0.800) * pow(tdiv(Lb, ry), -0.800) * pow(1 - PgPye, 2.500), 0.3)
        if PgPye <= 0.35: Lmda = 25500 * pow(htw, -2.140) * pow(tdiv(Lb, ry), -0.530) * pow(1 - PgPye, 4.920)
        else: Lmda = 268000 * pow(htw, -2.300) * pow(tdiv(Lb, ry), -1.300) * pow(1 - PgPye, 1.190)
        if PgPye <= 0.2: My = (1.15 / 1.1) * My * (1 - tdiv(PgPye, 2))
        else: My = (1.15 / 1.1) * My * tdiv(9, 8) * (1 - PgPye)       # the original writes (9/8), which Tcl evaluates as 1
        McMy = min(max(12.5 * pow(htw, -0.200) * pow(tdiv(Lb, ry), -0.400) * pow(1 - PgPye, 0.400), 1.0), 1.3)
        MyPMy, MyNMy, McMyP, McMyN = 1.0, 1.0, McMy, McMy
        theta_y = My / ke()
        theta_p = theta_p - (McMyP - 1.0) * My / ke(); theta_pc = theta_pc + theta_y + (McMyP - 1.0) * My / ke()
        theta_p_P = theta_p_N = theta_p; theta_pc_P = theta_pc_N = theta_pc; theta_u = 0.15; D_P = D_N = 1.0
        Res_P = Res_N = 0.5 - 0.4 * PgPye
    else:
        raise ValueError('ConnectionType')
    My_P, My_N = MyPMy * My, MyNMy * My
    # The original now draws each parameter from a lognormal distribution with sigma_ln = 1e-9; the medians are kept here.
    # For columns and for bare beams the original copies the positive-side draw to the negative side.
    if ConnectionType == 2 or CompositeFlag == 0:
        My_N = My_P
        McMyP = max(1.01, McMyP); McMyN = McMyP
        Res_N = Res_P; theta_p_N = theta_p_P; theta_pc_N = theta_pc_P
    elif CompositeFlag == 1:
        McMyP = max(1.01, McMyP); McMyN = max(1.01, McMyN)
    if ConnectionType == 2: L_S, L_C, L_A, L_K = Lmda, 0.9 * Lmda, Lmda, 0.9 * Lmda
    else: L_S = L_C = L_A = L_K = Lmda
    c_S = c_C = c_A = c_K = 1.0
    ops.uniaxialMaterial('IMKBilin', SpringID, K, theta_p_P, theta_pc_P, theta_u, My_P, McMyP, Res_P, theta_p_N, theta_pc_N, theta_u, My_N, McMyN, Res_N,
                         L_S, L_C, L_K, c_S, c_C, c_K, D_P, D_N)
    ops.element('zeroLength', SpringID, NodeI, NodeJ, '-mat', 99, 99, SpringID, '-dir', 1, 2, 6, '-doRayleigh', 1)
    return dict(K=K, My_P=My_P, My_N=My_N, McMyP=McMyP, McMyN=McMyN, theta_p_P=theta_p_P, theta_p_N=theta_p_N, theta_pc_P=theta_pc_P,
                theta_pc_N=theta_pc_N, theta_u=theta_u, Res_P=Res_P, Res_N=Res_N, Lmda=Lmda, D_P=D_P, D_N=D_N)

def Spring_PZ(ops, P_Elm, NodeI, NodeJ, E, mu, fy, tw_Col, tdp, d_Col, d_Beam, tf_Col, bf_Col, Ix_Col, trib, ts, Response_ID, transfTag):
    tpz = tw_Col + tdp; G = E / (2.0 * (1.0 + mu))
    d_BeamP = d_Beam if Response_ID == 2 else d_Beam + trib + 0.5 * ts
    d_BeamN = d_Beam
    Ks = tpz * (d_Col - tf_Col) * G
    Kb = 12 * E * (Ix_Col + tdp * pow(d_Col - 2 * tf_Col, 3) / 12.) / pow(d_Beam, 3) * d_Beam
    Ke = (Ks * Kb) / (Ks + Kb)
    Ksf = 2 * (bf_Col * tf_Col) * G
    Kbf = 2 * 12 * E * bf_Col * pow(tf_Col, 3) / 12. / pow(d_Beam, 3) * d_Beam
    Kef = (Ksf * Kbf) / (Ksf + Kbf)
    ay = (0.58 * Kef / Ke + 0.88) / (1 - Kef / Ke)
    aw4, aw6 = 1.10, 1.15; af4 = 0.93 * Kef / Ke + 0.015; af6 = 1.05 * Kef / Ke + 0.020
    Vy = 0.577 * fy * ay * (d_Col - tf_Col) * tpz
    Vp4 = 0.577 * fy * (aw4 * (d_Col - tf_Col) * tpz + af4 * (bf_Col - tw_Col) * 2 * tf_Col)
    Vp6 = 0.577 * fy * (aw6 * (d_Col - tf_Col) * tpz + af6 * (bf_Col - tw_Col) * 2 * tf_Col)
    Vp4 = max(1.01 * Vy, Vp4); Vp6 = max(1.01 * Vp4, Vp6)
    gamma_y = Vy / Ke; gamma4_y = 4.0 * gamma_y
    My_P, Mp4_P, Mp6_P = Vy * d_BeamP, Vp4 * d_BeamP, Vp6 * d_BeamP
    My_N, Mp4_N, Mp6_N = Vy * d_BeamN, Vp4 * d_BeamN, Vp6 * d_BeamN
    S_P = (Mp6_P - Mp4_P) / (2 * gamma_y); S_N = (Mp6_N - Mp4_N) / (2 * gamma_y)
    g1, g2, g3 = gamma_y, gamma4_y, 100 * gamma_y
    M1_P, M2_P, M3_P = My_P, Mp4_P, Mp4_P + S_P * (100 * gamma_y - gamma4_y)
    M1_N, M2_N, M3_N = My_N, Mp4_N, Mp4_N + S_N * (100 * gamma_y - gamma4_y)
    Dummy_ID = 12 * P_Elm
    if Response_ID == 0: pos, neg = (M1_P, M2_P, M3_P), (M1_P, M2_P, M3_P)
    elif Response_ID == 1: pos, neg = (M1_P, M2_P, M3_P), (M1_N, M2_N, M3_N)
    elif Response_ID == 2: pos, neg = (M1_N, M2_N, M3_N), (M1_N, M2_N, M3_N)
    else: raise ValueError('Response_ID')
    ops.uniaxialMaterial('Hysteretic', Dummy_ID, pos[0], g1, pos[1], g2, pos[2], g3, -neg[0], -g1, -neg[1], -g2, -neg[2], -g3, 0.25, 0.75, 0., 0., 0.)
    ops.uniaxialMaterial('MinMax', P_Elm, Dummy_ID, '-min', -0.3, '-max', 0.3)
    ops.element('zeroLength', P_Elm, NodeI, NodeJ, '-mat', P_Elm, '-dir', 6)
    return dict(Ke=Ke, Vy=Vy, gamma_y=gamma_y)

def ConstructPanel_Rectangle(ops, Axis, Floor, X_Axis, Y_Floor, E, A_Panel, I_Panel, d_Col, d_Beam, transfTag):
    NodeCL = 400000 + Floor * 1000 + Axis * 100
    N = {i: NodeCL + i for i in range(1, 11)}; N[11] = NodeCL + 88; N[12] = NodeCL + 99
    P0 = 7000000 + Floor * 1000 + Axis * 100
    hb, hc = tdiv(d_Beam, 2), tdiv(d_Col, 2)
    xy = {1: (X_Axis, Y_Floor - hb), 2: (X_Axis - hc, Y_Floor), 3: (X_Axis, Y_Floor + hb), 4: (X_Axis + hc, Y_Floor),
          5: (X_Axis - hc, Y_Floor - hb), 6: (X_Axis - hc, Y_Floor - hb), 7: (X_Axis - hc, Y_Floor + hb), 8: (X_Axis - hc, Y_Floor + hb),
          9: (X_Axis + hc, Y_Floor + hb), 10: (X_Axis + hc, Y_Floor + hb), 11: (X_Axis + hc, Y_Floor - hb), 12: (X_Axis + hc, Y_Floor - hb)}
    for i in range(1, 13): ops.node(N[i], *xy[i])
    for k, (a, b) in enumerate([(1, 5), (6, 2), (2, 7), (8, 3), (3, 9), (10, 4), (4, 11), (12, 1)], start=1):
        ops.element('elasticBeamColumn', P0 + k, N[a], N[b], A_Panel, E, I_Panel, transfTag)
    for a, b in [(5, 6), (7, 8), (9, 10), (11, 12)]: ops.equalDOF(N[a], N[b], 1, 2)

def Spring_Rigid(ops, SpringID, NodeI, NodeJ):
    ops.element('zeroLength', SpringID, NodeI, NodeJ, '-mat', 99, 99, 99, '-dir', 1, 2, 6, '-doRayleigh', 1)

def Spring_Zero(ops, SpringID, NodeI, NodeJ):
    ops.element('zeroLength', SpringID, NodeI, NodeJ, '-mat', 99, 99, 9, '-dir', 1, 2, 6)

def Spring_Pinching(ops, SpringID, NodeI, NodeJ, M_p, gap, ResponseID):
    """Shear-tab (gravity) connection: Pinching4 with a rotation limit. Port of Spring_Pinching.tcl."""
    if ResponseID == 0:
        # the original's branch for this case calls a procedure and a variable that the files do not define
        raise NotImplementedError('Spring_Pinching with ResponseID 0 cannot run in the original either')
    if ResponseID == 1:
        M_max_pos = 0.35 * M_p; M_max_neg = 0.64 * 0.35 * M_p
        M1_P, M1_N = 0.250 * M_max_pos, -0.250 * M_max_pos          # the original uses M_max_pos on the negative side here
        M2_P, M2_N = 1.000 * M_max_pos, -1.000 * M_max_neg
        M3_P, M3_N = 1.001 * M_max_pos, -1.001 * M_max_neg
        M4_P, M4_N = 0.530 * M_max_pos, -0.540 * M_max_neg
        Th_1_P, Th_1_N = 0.0042, -0.0042; Th_2_P, Th_2_N = 0.0200, -0.0110; Th_3_P, Th_3_N = 0.0390, -0.0300; Th_4_P, Th_4_N = 0.0400, -0.0550
        rDispP, rDispN, rForceP, rForceN, uForceP, uForceN = 0.40, 0.50, 0.13, 0.53, 0.01, 0.05
        gKLim, gDLim, gFLim = 0.30, 0.05, 0.05
        Th_U_P, Th_U_N = gap + 0.000, -gap - 0.000
    elif ResponseID == 2:
        M_max_pos = 0.35 * M_p; M_max_neg = 0.49 * 0.35 * M_p
        M1_P, M1_N = 0.250 * M_max_pos, -1.000 * M_max_neg
        M2_P, M2_N = 1.000 * M_max_pos, -1.001 * M_max_neg
        M3_P, M3_N = 1.001 * M_max_pos, -2.353 * M_max_neg
        M4_P, M4_N = 0.530 * M_max_pos, -2.350 * M_max_neg
        Th_1_P, Th_1_N = 0.0042, -0.0080; Th_2_P, Th_2_N = 0.0200, -1.0 * gap; Th_3_P, Th_3_N = 0.0390, -1.0 * gap - 0.015; Th_4_P, Th_4_N = 0.0400, -1.0 * gap - 0.040
        rDispP, rDispN, rForceP, rForceN, uForceP, uForceN = 0.40, 0.50, 0.13, 0.53, 0.01, 0.05
        gKLim, gDLim, gFLim = 0.30, 0.05, 0.05
        Th_U_P, Th_U_N = gap + 0.040, -gap - 0.040
    else:
        raise ValueError('ResponseID')
    gE = 10; Dummy_ID = 12 * SpringID
    ops.uniaxialMaterial('Pinching4', Dummy_ID, M1_P, Th_1_P, M2_P, Th_2_P, M3_P, Th_3_P, M4_P, Th_4_P, M1_N, Th_1_N, M2_N, Th_2_N, M3_N, Th_3_N, M4_N, Th_4_N,
                         rDispP, rForceP, uForceP, rDispN, rForceN, uForceN, 0.0, 0.0, 0.0, 0.0, gKLim, 0.0, 0.0, 0.0, 0.0, gDLim, 0.0, 0.0, 0.0, 0.0, gFLim, gE, 'energy')
    ops.uniaxialMaterial('MinMax', SpringID, Dummy_ID, '-min', Th_U_N, '-max', Th_U_P)
    ops.element('zeroLength', SpringID, NodeI, NodeJ, '-mat', 99, 99, SpringID, '-dir', 1, 2, 6)
    if ResponseID == 2:
        Esc = M_max_pos / Th_2_P; My = 0.71 * M_max_pos; eta = 0.0001
        SpringID2 = SpringID + 8; Dummy_ID2 = SpringID2 + 1
        ops.uniaxialMaterial('ElasticPPGap', Dummy_ID2, Esc, My, gap, eta, 'damage')
        ops.uniaxialMaterial('MinMax', SpringID2, Dummy_ID2, '-max', gap + 0.040)
        ops.element('zeroLength', SpringID2, NodeI, NodeJ, '-mat', 99, 99, SpringID2, '-dir', 1, 2, 6)
    return dict(K0=M1_P / Th_1_P, M_max_pos=M_max_pos, M_max_neg=M_max_neg)
