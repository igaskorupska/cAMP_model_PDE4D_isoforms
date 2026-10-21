"""cAMP/PKA/PDE4D/ERK/CREB model, one well-mixed compartment, 87 states, time in minutes."""
import os
from types import SimpleNamespace
import numpy as np
import pandas as pd

# the Excel file is expected next to this script
data_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_parameters.xlsx")

_sheet = pd.read_excel(data_file, sheet_name="parameters_literature", engine="openpyxl")
literature_params = dict(zip(_sheet["name"], _sheet["value"]))
_ic = pd.read_excel(data_file, sheet_name="IC_literature", engine="openpyxl")
literature_ic = _ic.sort_values("index")["value"].to_numpy(float).copy()


class Params:
    """Plain container; the scripts copy the literature values onto it and overwrite the fitted ones."""


# State layout
#   0 cAMP, 1 AMP, 2 Epac, 3 Epac_ON, 4 Rap1-GDP, 5 Rap1-GTP, 6 ERK, 7 pERK, 8 ERK dimer,
#   9 C1, 10 PKA tetramer, 11 PKA_reg, 12 PKA_cat, 13 PKA_cat1,
#   14-49 PDE4D isoforms, four slots each (free, ERK-P, PKA-P, dual-P) in the order below,
#   50-73 Gebr-32a-bound long isoforms (four each), 74-79 bound short isoforms (free, ERK-P),
#   80 CREB, 81 pCREB, 82 PDE4A, 83 bound PDE4A, 84 PDE4B, 85 bound PDE4B, 86 free Gebr-32a
n_states = 87
long_isoforms = ["D7", "D4", "D5", "D3", "D8", "D9"]
short_isoforms = ["D1", "D2", "D6"]          # short and supershort
all_isoforms = long_isoforms + short_isoforms

base = {iso: 14 + 4 * k for k, iso in enumerate(all_isoforms)}
bound = {iso: 50 + 4 * k for k, iso in enumerate(long_isoforms)}
bound.update({iso: 74 + 2 * k for k, iso in enumerate(short_isoforms)})

# every PDE4D form that hydrolyses cAMP and can bind Gebr-32a: (isoform, suffix, free index, bound index)
pde_forms = []
for iso in all_isoforms:
    suffixes = ["", "_ERK", "_PKA", "_DP"] if iso in long_isoforms else ["", "_ERK"]
    for j, s in enumerate(suffixes):
        pde_forms.append((iso, s, base[iso] + j, bound[iso] + j))


def rate_constants(p):
    """Pack the parameters into arrays once per parameter set, so the right-hand side
    doesn't have to look up hundreds of attributes at every solver step."""
    g = lambda name: float(getattr(p, name))
    r = SimpleNamespace()
    for name in ("k_on_EPAC", "K_m_EPAC", "k_off_EPAC", "k_on_RAP", "k_off_RAP", "k_on_ERK", "k_off_ERK",
                 "k_on_dimer", "k_off_dimer", "k_on_C1", "k_m_PKA", "k_deg_C1", "k_deg_1", "k_on_PKA",
                 "k_off_PKA", "AMP_BASAL", "PP1", "k_creb_PKA", "k_creb_ERK", "k_creb_d"):
        setattr(r, name, g(name))

    # hydrolysis and Gebr-32a binding: all PDE4D forms, then PDE4A and PDE4B
    r.pde = np.array([f for _, _, f, _ in pde_forms] + [82, 84])
    r.pde_bound = np.array([b for _, _, _, b in pde_forms] + [83, 85])
    r.kcat = np.array([g(f"kcat_{iso}{s}") for iso, s, _, _ in pde_forms] + [g("kcat_A"), g("kcat_B")])
    r.km = np.array([g(f"Km_{iso}{s}") for iso, s, _, _ in pde_forms] + [g("Km_A"), g("Km_B")])
    r.ki = np.array([g(f"Ki_{iso}{s}_inhibitor") for iso, s, _, _ in pde_forms]
                    + [g("Ki_A_inhibitor"), g("Ki_B_inhibitor")])
    r.km_inh = np.array([g(f"Km_{iso}{s}_inhibitor") for iso, s, _, _ in pde_forms]
                        + [g("Km_A_inhibitor"), g("Km_B_inhibitor")])
    r.k_unbind = np.array([g(f"k_{iso}_deg_inhibitor{s}") for iso, s, _, _ in pde_forms]
                          + [g("k_A_deg_inhibitor"), g("k_B_deg_inhibitor")])

    # ERK phosphorylation cycle (all nine isoforms)
    r.free9 = np.array([base[i] for i in all_isoforms])
    r.erk9 = r.free9 + 1
    r.kc_erk = np.array([g(f"k_c_ERK_{i}") for i in all_isoforms])
    r.km_erk = np.array([g(f"K_m_ERK_{i}") for i in all_isoforms])
    r.kd_erk = np.array([g(f"k_deg_ERK_{i}") for i in all_isoforms])
    r.kmd_erk = np.array([g(f"K_m_deg_ERK_{i}") for i in all_isoforms])

    # PKA and dual phosphorylation (long isoforms only)
    r.free6 = np.array([base[i] for i in long_isoforms])
    r.erk6, r.pka6, r.dp6 = r.free6 + 1, r.free6 + 2, r.free6 + 3
    r.kc_pka = np.array([g(f"k_c_PKA_{i}") for i in long_isoforms])
    r.km_pka = np.array([g(f"K_m_PKA_{i}") for i in long_isoforms])
    r.kd_pka = np.array([g(f"k_deg_PKA_{i}") for i in long_isoforms])
    r.kmd_pka = np.array([g(f"K_m_deg_PKA_{i}") for i in long_isoforms])
    r.kd_dp = np.array([g(f"k_deg_DP_{i}") for i in long_isoforms])
    r.kmd_dp = np.array([g(f"K_m_deg_DP_{i}") for i in long_isoforms])
    r.kc_erk_pka = np.array([g(f"k_c_ERK_PKA_{i}") for i in long_isoforms])
    r.km_erk_pka = np.array([g(f"K_m_ERK_PKA_{i}") for i in long_isoforms])
    r.kc_pka_erk = np.array([g(f"k_c_PKA_ERK_{i}") for i in long_isoforms])
    r.km_pka_erk = np.array([g(f"K_m_PKA_ERK_{i}") for i in long_isoforms])
    return r


def camp_model(t, y, r):
    dy = np.zeros(n_states)
    camp, erk_dimer, pka_cat1, inhibitor = y[0], y[8], y[13], y[86]

    # cAMP: basal synthesis, hydrolysis by all PDE forms, Epac binding and
    # cooperative binding to the PKA tetramer (Hill coefficient 1.6)
    hydrolysis = np.sum(r.kcat * y[r.pde] * camp / (r.km + camp))
    epac_on = r.k_on_EPAC * y[2] * camp / (r.K_m_EPAC + camp)
    epac_off = r.k_off_EPAC * y[3]
    hill = np.float_power(camp, 1.6) / (np.float_power(r.k_m_PKA, 1.6) + np.float_power(camp, 1.6))
    c1_form = r.k_on_C1 * y[10] * hill
    c1_release = r.k_deg_C1 * y[9]
    dy[0] = r.AMP_BASAL - hydrolysis - epac_on + epac_off - 4 * c1_form + 4 * c1_release
    dy[1] = hydrolysis

    # Epac -> Rap1 -> ERK -> ERK dimer
    dy[2] = -epac_on + epac_off
    dy[3] = epac_on - epac_off
    rap = r.k_on_RAP * y[3] * y[4] - r.k_off_RAP * y[5]
    dy[4], dy[5] = -rap, rap
    erk_act = r.k_on_ERK * y[5] * y[6] - r.k_off_ERK * y[7]
    dimer = 2 * r.k_on_dimer * y[7] ** 2 - 2 * r.k_off_dimer * erk_dimer
    dy[6] = -erk_act
    dy[7] = erk_act - dimer
    dy[8] = dimer

    # PKA: C1 forms, releases its catalytic subunits, and the subunits reassociate
    tet_form = r.k_on_PKA * y[12] ** 2 * y[11] ** 2
    tet_off = r.k_off_PKA * y[10]
    dy[9] = c1_form - c1_release
    dy[10] = -c1_form + tet_form - tet_off
    dy[11] = 2 * tet_off - 2 * tet_form + 2 * c1_release
    dy[12] = r.k_deg_1 * pka_cat1 + 2 * tet_off - 2 * tet_form
    dy[13] = 2 * c1_release - r.k_deg_1 * pka_cat1

    # ERK-dimer phosphorylation of PDE4D (all isoforms), dephosphorylation by PP1
    free, erk_p = y[r.free9], y[r.erk9]
    to_erk = r.kc_erk * erk_dimer * free / (r.km_erk + free)
    from_erk = r.kd_erk * r.PP1 * erk_p / (r.kmd_erk + erk_p)
    dy[r.free9] += from_erk - to_erk
    dy[r.erk9] += to_erk - from_erk

    # PKA and dual phosphorylation of the long isoforms
    free, erk_p, pka_p, dual = y[r.free6], y[r.erk6], y[r.pka6], y[r.dp6]
    to_pka = r.kc_pka * pka_cat1 * free / (r.km_pka + free)
    from_pka = r.kd_pka * r.PP1 * pka_p / (r.kmd_pka + pka_p)
    from_dual = r.kd_dp * r.PP1 * dual / (r.kmd_dp + dual)
    erk_to_dual = r.kc_erk_pka * pka_cat1 * erk_p / (r.km_erk_pka + erk_p)
    pka_to_dual = r.kc_pka_erk * erk_dimer * pka_p / (r.km_pka_erk + pka_p)
    dy[r.free6] += from_pka + from_dual - to_pka
    dy[r.pka6] += to_pka - from_pka - pka_to_dual
    dy[r.erk6] -= erk_to_dual
    dy[r.dp6] += erk_to_dual + pka_to_dual - from_dual

    # Gebr-32a binds every PDE form and unbinds at a first-order rate
    net_bind = r.ki * inhibitor * y[r.pde] / (r.km_inh + inhibitor) - r.k_unbind * y[r.pde_bound]
    dy[r.pde] -= net_bind
    dy[r.pde_bound] += net_bind
    dy[86] = -np.sum(net_bind)

    # CREB phosphorylation by PKA and the ERK dimer
    creb_p = r.k_creb_PKA * y[80] * pka_cat1 + r.k_creb_ERK * y[80] * erk_dimer - r.k_creb_d * y[81]
    dy[80], dy[81] = -creb_p, creb_p
    return dy
