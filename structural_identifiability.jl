# Structural identifiability of the single-compartment model (camp_model.py).
# Reductions compared with the full 87-state model:
# - one PDE4D pool stands for all nine isoforms (they share their kinetics), with free, ERK-P, PKA-P
#   and dual-P forms, each with its Gebr-32a-bound partner; PDE4A and PDE4B kept as separate pools
# - AMP dropped (it feeds back on nothing and is not measured)
# - Epac_ON, Rap1-GTP and pCREB replaced by their conservation relations
# - the Hill term h = cAMP^1.6 / (k_m_PKA^1.6 + cAMP^1.6) becomes the state x2, with
#   x2' = 1.6 * x2 * (1 - x2) * cAMP' / cAMP, so k_m_PKA moves into the initial value of x2
# - PP1 is given as an output, which declares it known (it only scales the dephosphorylation rates)

using StructuralIdentifiability

ode = @ODEmodel(
    # cAMP: basal synthesis, hydrolysis by every PDE form, Epac binding, cooperative binding to PKA
    cAMP'(t) = AMP_BASAL
        - kcat_D * D(t) * cAMP(t) / (Km_D + cAMP(t))
        - kcat_D_ERK * D_ERK(t) * cAMP(t) / (Km_D_ERK + cAMP(t))
        - kcat_D_PKA * D_PKA(t) * cAMP(t) / (Km_D_PKA + cAMP(t))
        - kcat_D_DP * D_DP(t) * cAMP(t) / (Km_D_DP + cAMP(t))
        - kcat_A * A(t) * cAMP(t) / (Km_A + cAMP(t))
        - kcat_B * B(t) * cAMP(t) / (Km_B + cAMP(t))
        - k_on_EPAC * Epac(t) * cAMP(t) / (K_m_EPAC + cAMP(t)) + k_off_EPAC * (Epac_tot - Epac(t))
        - 4 * k_on_C1 * PKA_tet(t) * x2(t) + 4 * k_deg_C1 * C1(t),

    # Hill term as a state: x2' = 1.6 * x2 * (1 - x2) * cAMP' / cAMP (cAMP' written out in full)
    x2'(t) = 1.6 * x2(t) * (1 - x2(t)) / cAMP(t) * (AMP_BASAL
        - kcat_D * D(t) * cAMP(t) / (Km_D + cAMP(t))
        - kcat_D_ERK * D_ERK(t) * cAMP(t) / (Km_D_ERK + cAMP(t))
        - kcat_D_PKA * D_PKA(t) * cAMP(t) / (Km_D_PKA + cAMP(t))
        - kcat_D_DP * D_DP(t) * cAMP(t) / (Km_D_DP + cAMP(t))
        - kcat_A * A(t) * cAMP(t) / (Km_A + cAMP(t))
        - kcat_B * B(t) * cAMP(t) / (Km_B + cAMP(t))
        - k_on_EPAC * Epac(t) * cAMP(t) / (K_m_EPAC + cAMP(t)) + k_off_EPAC * (Epac_tot - Epac(t))
        - 4 * k_on_C1 * PKA_tet(t) * x2(t) + 4 * k_deg_C1 * C1(t)),

    # Epac -> Rap1 -> ERK -> ERK dimer
    Epac'(t) = - k_on_EPAC * Epac(t) * cAMP(t) / (K_m_EPAC + cAMP(t)) + k_off_EPAC * (Epac_tot - Epac(t)),
    RAP1_GDP'(t) = - k_on_RAP * (Epac_tot - Epac(t)) * RAP1_GDP(t) + k_off_RAP * (RAP_tot - RAP1_GDP(t)),
    ERK'(t) = - k_on_ERK * (RAP_tot - RAP1_GDP(t)) * ERK(t) + k_off_ERK * pERK(t),
    pERK'(t) = k_on_ERK * (RAP_tot - RAP1_GDP(t)) * ERK(t) - k_off_ERK * pERK(t)
        - 2 * k_on_dimer * pERK(t)^2 + 2 * k_off_dimer * ERK_dimer(t),
    ERK_dimer'(t) = 2 * k_on_dimer * pERK(t)^2 - 2 * k_off_dimer * ERK_dimer(t),

    # PKA
    C1'(t) = k_on_C1 * PKA_tet(t) * x2(t) - k_deg_C1 * C1(t),
    PKA_tet'(t) = - k_on_C1 * PKA_tet(t) * x2(t)
        + k_on_PKA * PKA_cat(t)^2 * PKA_reg(t)^2 - k_off_PKA * PKA_tet(t),
    PKA_reg'(t) = 2 * k_off_PKA * PKA_tet(t) - 2 * k_on_PKA * PKA_cat(t)^2 * PKA_reg(t)^2 + 2 * k_deg_C1 * C1(t),
    PKA_cat'(t) = k_deg_1 * PKA_cat1(t) + 2 * k_off_PKA * PKA_tet(t) - 2 * k_on_PKA * PKA_cat(t)^2 * PKA_reg(t)^2,
    PKA_cat1'(t) = 2 * k_deg_C1 * C1(t) - k_deg_1 * PKA_cat1(t),

    # PDE4D phosphorylation cycle, PP1 dephosphorylation, Gebr-32a binding
    D'(t) = - k_c_ERK * ERK_dimer(t) * D(t) / (K_m_ERK + D(t))
        - k_c_PKA * PKA_cat1(t) * D(t) / (K_m_PKA + D(t))
        + k_deg_ERK * PP1 * D_ERK(t) / (K_m_deg_ERK + D_ERK(t))
        + k_deg_PKA * PP1 * D_PKA(t) / (K_m_deg_PKA + D_PKA(t))
        + k_deg_DP * PP1 * D_DP(t) / (K_m_deg_DP + D_DP(t))
        - ki_D * I(t) * D(t) / (Km_inh_D + I(t)) + koff_D * Di(t),
    D_ERK'(t) = k_c_ERK * ERK_dimer(t) * D(t) / (K_m_ERK + D(t))
        - k_deg_ERK * PP1 * D_ERK(t) / (K_m_deg_ERK + D_ERK(t))
        - k_c_ERK_PKA * PKA_cat1(t) * D_ERK(t) / (K_m_ERK_PKA + D_ERK(t))
        - ki_D_ERK * I(t) * D_ERK(t) / (Km_inh_D_ERK + I(t)) + koff_D_ERK * Di_ERK(t),
    D_PKA'(t) = k_c_PKA * PKA_cat1(t) * D(t) / (K_m_PKA + D(t))
        - k_deg_PKA * PP1 * D_PKA(t) / (K_m_deg_PKA + D_PKA(t))
        - k_c_PKA_ERK * ERK_dimer(t) * D_PKA(t) / (K_m_PKA_ERK + D_PKA(t))
        - ki_D_PKA * I(t) * D_PKA(t) / (Km_inh_D_PKA + I(t)) + koff_D_PKA * Di_PKA(t),
    D_DP'(t) = k_c_ERK_PKA * PKA_cat1(t) * D_ERK(t) / (K_m_ERK_PKA + D_ERK(t))
        + k_c_PKA_ERK * ERK_dimer(t) * D_PKA(t) / (K_m_PKA_ERK + D_PKA(t))
        - k_deg_DP * PP1 * D_DP(t) / (K_m_deg_DP + D_DP(t))
        - ki_D_DP * I(t) * D_DP(t) / (Km_inh_D_DP + I(t)) + koff_D_DP * Di_DP(t),

    Di'(t) = ki_D * I(t) * D(t) / (Km_inh_D + I(t)) - koff_D * Di(t),
    Di_ERK'(t) = ki_D_ERK * I(t) * D_ERK(t) / (Km_inh_D_ERK + I(t)) - koff_D_ERK * Di_ERK(t),
    Di_PKA'(t) = ki_D_PKA * I(t) * D_PKA(t) / (Km_inh_D_PKA + I(t)) - koff_D_PKA * Di_PKA(t),
    Di_DP'(t) = ki_D_DP * I(t) * D_DP(t) / (Km_inh_D_DP + I(t)) - koff_D_DP * Di_DP(t),

    # PDE4A
    A'(t) = - ki_A * I(t) * A(t) / (Km_inh_A + I(t)) + koff_A * Ai(t),
    Ai'(t) = ki_A * I(t) * A(t) / (Km_inh_A + I(t)) - koff_A * Ai(t),

    # PDE4B
    B'(t) = - ki_B * I(t) * B(t) / (Km_inh_B + I(t)) + koff_B * Bi(t),
    Bi'(t) = ki_B * I(t) * B(t) / (Km_inh_B + I(t)) - koff_B * Bi(t),

    # free Gebr-32a
    I'(t) = - ki_D * I(t) * D(t) / (Km_inh_D + I(t)) + koff_D * Di(t)
        - ki_D_ERK * I(t) * D_ERK(t) / (Km_inh_D_ERK + I(t)) + koff_D_ERK * Di_ERK(t)
        - ki_D_PKA * I(t) * D_PKA(t) / (Km_inh_D_PKA + I(t)) + koff_D_PKA * Di_PKA(t)
        - ki_D_DP * I(t) * D_DP(t) / (Km_inh_D_DP + I(t)) + koff_D_DP * Di_DP(t)
        - ki_A * I(t) * A(t) / (Km_inh_A + I(t)) + koff_A * Ai(t)
        - ki_B * I(t) * B(t) / (Km_inh_B + I(t)) + koff_B * Bi(t),

    # CREB, with pCREB = CREB_tot - CREB
    CREB'(t) = - k_creb_PKA * CREB(t) * PKA_cat1(t) - k_creb_ERK * CREB(t) * ERK_dimer(t)
        + k_creb_d * (CREB_tot - CREB(t)),

    # outputs: whole-cell cAMP (ELISA), pCREB/CREB (Western blot), PP1 known, total Gebr-32a known
    y1(t) = cAMP(t),
    y2(t) = (CREB_tot - CREB(t)) / CREB(t),
    y3(t) = PP1,
    y4(t) = time(t),
    y5(t) = I(t) + Di(t) + Di_ERK(t) + Di_PKA(t) + Di_DP(t) + Ai(t) + Bi(t)
)

result = assess_local_identifiability(ode)

identifiable = sort([string(k) for (k, v) in result if v])
non_identifiable = sort([string(k) for (k, v) in result if !v])
println("locally identifiable ($(length(identifiable))): ", join(identifiable, ", "))
println("\nnot identifiable ($(length(non_identifiable))): ", join(non_identifiable, ", "))

open("identifiability_single_compartment.txt", "w") do f
    for (k, v) in sort(collect(result), by = x -> string(x[1]))
        println(f, string(k), "\t", v ? "identifiable" : "not identifiable")
    end
end