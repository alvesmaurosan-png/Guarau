import numpy as np
from scipy.optimize import differential_evolution, brentq
import matplotlib.pyplot as plt
import copy

# ----------------------------------------------------------------------
# 1. PARÂMETROS FIXOS E DADOS DE ENTRADA (Valores Realistas Aplicados)
# ----------------------------------------------------------------------
N_proj = 15  # Período de Análise (anos)
i = 0.15  # Taxa de Desconto (Custo de Capital - 15%)
C_PV_kW = 3500.0  # Custo CAPEX PV (R$/kW) - VALOR REALISTA
C_Cap_kWh = 3000.0  # Custo CAPEX BESS Capacidade (R$/kWh) - VALOR REALISTA
C_Pow_kW = 1500.0  # Custo CAPEX BESS Potência (R$/kW) - VALOR REALISTA
P_grid_tarifa = 0.70  # Tarifa de Energia (Compra/Venda) (R$/kWh) - VALOR REALISTA
OPEX_fator = 0.01  # Fator de OPEX Anual (1% do CAPEX total)
N_cal_BESS = 10  # Vida Útil Calendário da BESS (Anos)
eta_ch = 0.95  # Eficiência de Carga BESS
eta_dis = 0.95  # Eficiência de Descarga BESS
T_horizonte = 24  # Horizonte de despacho (horas)

# INSERÇÃO PARA CORREÇÃO DA INCONSISTÊNCIA DO HORIZONTE TEMPORAL
f_cost_escalation = 0.02 # Fator de Escalonamento de Custos da BESS (2% a.a.)

# Custo de Penalidade por Degradação
C_Degrad_kWh = 0.005  # Custo de penalidade por degradação (R$/kWh)

# --- Definição dos Cenários de Dias Típicos ---
G_norm_medio = np.array([
    0, 0, 0, 0, 0, 0, 0.1, 0.3, 0.6, 0.8, 1.0, 1.0,
    0.9, 0.7, 0.5, 0.3, 0.1, 0, 0, 0, 0, 0, 0, 0
])
D_medio = np.array([
    15, 12, 10, 10, 10, 12, 15, 20, 25, 30, 30, 35,
    30, 25, 20, 20, 25, 35, 40, 35, 30, 25, 20, 18
])

G_norm_sol = G_norm_medio * 1.1
D_sol = D_medio * 1.05

G_norm_nublado = G_norm_medio * 0.6
D_nublado = D_medio * 0.95

WEIGHTS = {
    'medio': 1 / 3,
    'sol': 1 / 3,
    'nublado': 1 / 3
}
N_DAYS_YEAR = 365


# ----------------------------------------------------------------------
# 2. FUNÇÃO DE DESPACHO (SIMULAÇÃO MILP)
# ----------------------------------------------------------------------
def dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_t, D_t, P_grid_tarifa_new, C_Degrad_kWh_new):
    T = T_horizonte
    dt = 1
    P_grid_custo = P_grid_tarifa_new
    P_grid_venda = P_grid_tarifa_new

    SoC_min = 1.0 - DoD_max
    SoC_max = 1.0

    P_PV_t = P_PV_inst * G_norm_t

    SoC_t = np.zeros(T)
    SoC_t[0] = SoC_max

    P_ch_t = np.zeros(T)
    P_dis_t = np.zeros(T)
    P_grid_buy_t = np.zeros(T)
    P_grid_sell_t = np.zeros(T)

    cost_diario = 0.0
    total_degrad_cost_dia = 0.0

    for t in range(T):
        P_prev = P_PV_t[t] - D_t[t]
        SoC_atual = SoC_t[t]

        Max_Charge = P_BESS_nom
        Max_Discharge = P_BESS_nom

        Cap_Ch = (SoC_max - SoC_atual) * C_BESS
        Cap_Dis = (SoC_atual - SoC_min) * C_BESS

        P_ch_max_limit = min(Max_Charge, Cap_Ch / dt)
        P_dis_max_limit = min(Max_Discharge, Cap_Dis / dt)

        P_ch = 0.0
        P_dis = 0.0

        if P_prev > 0:
            P_ch = min(P_prev / eta_ch, P_ch_max_limit)
            P_ch_t[t] = P_ch

            P_excedente_final = P_prev - P_ch * eta_ch
            P_grid_sell_t[t] = P_excedente_final
            cost_diario -= P_grid_sell_t[t] * P_grid_venda * dt

        elif P_prev < 0:
            P_deficit = -P_prev
            P_dis = min(P_deficit * eta_dis, P_dis_max_limit)
            P_dis_t[t] = P_dis

            P_deficit_final = P_deficit - P_dis / eta_dis
            P_grid_buy_t[t] = P_deficit_final
            cost_diario += P_grid_buy_t[t] * P_grid_custo * dt

        cost_degrad_t = (P_dis / eta_dis) * C_Degrad_kWh_new * dt
        cost_diario += cost_degrad_t
        total_degrad_cost_dia += cost_degrad_t

        SoC_next = SoC_atual + (dt / C_BESS) * (P_ch_t[t] * eta_ch - P_dis_t[t] / eta_dis)
        if t < T - 1:
            SoC_t[t + 1] = SoC_next

    DoD_max_dia = SoC_max - np.min(SoC_t)

    # Retorna 9 valores: cost_diario, DoD_max_dia, total_degrad_cost_dia, SoC_t, P_PV_t, P_ch_t, P_dis_t, P_grid_buy_t, P_grid_sell_t
    return cost_diario, DoD_max_dia, total_degrad_cost_dia, SoC_t, P_PV_t, P_ch_t, P_dis_t, P_grid_buy_t, P_grid_sell_t


# ----------------------------------------------------------------------
# 3. FUNÇÃO OBJETIVO (VPL RESILIENTE)
# ----------------------------------------------------------------------
def objective_function_vpl(x):
    P_PV_inst, C_BESS, P_BESS_nom, DoD_max = x

    CAPEX_PV = P_PV_inst * C_PV_kW
    CAPEX_BESS_Cap = C_BESS * C_Cap_kWh
    CAPEX_BESS_Pow = P_BESS_nom * C_Pow_kW
    CAPEX_Total = CAPEX_PV + CAPEX_BESS_Cap + CAPEX_BESS_Pow

    simulations = {
        'medio': dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_medio, D_medio, P_grid_tarifa,
                                   C_Degrad_kWh),
        'sol': dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_sol, D_sol, P_grid_tarifa,
                                 C_Degrad_kWh),
        'nublado': dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_nublado, D_nublado, P_grid_tarifa,
                                     C_Degrad_kWh),
    }

    cost_operacional_diario_medio = 0.0
    total_gross_demand_cost = 0.0
    DoD_max_critico = 0.0
    Custo_Degradacao_Anual_Ponderado = 0.0

    for scenario, result in simulations.items():
        daily_cost, dod_dia, degrad_cost_dia, _, _, _, _, _, _ = result
        cost_operacional_diario_medio += daily_cost * WEIGHTS[scenario]
        DoD_max_critico = max(DoD_max_critico, dod_dia)
        Custo_Degradacao_Anual_Ponderado += degrad_cost_dia * WEIGHTS[scenario] * N_DAYS_YEAR

        D_t_scenario = D_medio
        if scenario == 'sol': D_t_scenario = D_sol
        if scenario == 'nublado': D_t_scenario = D_nublado

        total_gross_demand_cost += np.sum(D_t_scenario) * WEIGHTS[scenario]

    DoD_clip = np.clip(DoD_max_critico, 0.10, 0.90)
    N_eff_float = 15.0 - 12.0 * ((DoD_clip - 0.1) / 0.8)
    N_cycle_life = max(3, int(np.floor(N_eff_float)))
    N_subst = min(N_cal_BESS, N_cycle_life)

    Custo_Total_Rede_Bruto = total_gross_demand_cost * N_DAYS_YEAR * P_grid_tarifa
    Custo_Rede_Liquido_Anual = cost_operacional_diario_medio * N_DAYS_YEAR
    Receita_Operacional_Anual = Custo_Total_Rede_Bruto - Custo_Rede_Liquido_Anual
    OPEX_anual = CAPEX_Total * OPEX_fator

    VPL = -CAPEX_Total

    for n in range(1, N_proj + 1):
        Custo_Substituicao_BESS = 0
        if N_subst > 0 and n > 0 and n % N_subst == 0:
            # CORREÇÃO: Aplicar escalonamento do custo da BESS no ano 'n'
            Custo_Substituicao_BESS = (CAPEX_BESS_Cap + CAPEX_BESS_Pow) * (1 + f_cost_escalation) ** n
        FC_n = Receita_Operacional_Anual - OPEX_anual - Custo_Substituicao_BESS
        VPL += FC_n / (1 + i) ** n

    return -VPL


# ----------------------------------------------------------------------
# 3b. FUNÇÃO DE VPL PARA ANÁLISE DE SENSIBILIDADE E TIR
# ----------------------------------------------------------------------
def objective_function_vpl_fixed_params(x_opt, i_new, capex_mult, P_grid_new):
    P_PV_inst, C_BESS, P_BESS_nom, DoD_max = x_opt

    CAPEX_PV = P_PV_inst * C_PV_kW * capex_mult
    CAPEX_BESS_Cap = C_BESS * C_Cap_kWh * capex_mult
    CAPEX_BESS_Pow = P_BESS_nom * C_Pow_kW * capex_mult
    CAPEX_Total = CAPEX_PV + CAPEX_BESS_Cap + CAPEX_BESS_Pow

    simulations = {
        'medio': dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_medio, D_medio, P_grid_new,
                                   C_Degrad_kWh),
        'sol': dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_sol, D_sol, P_grid_new, C_Degrad_kWh),
        'nublado': dispatch_milp_sim(P_PV_inst, C_BESS, P_BESS_nom, DoD_max, G_norm_nublado, D_nublado, P_grid_new,
                                     C_Degrad_kWh),
    }

    cost_operacional_diario_medio = 0.0
    total_gross_demand_cost = 0.0
    DoD_max_critico = 0.0

    for scenario, result in simulations.items():
        daily_cost, dod_dia, _, _, _, _, _, _, _ = result
        cost_operacional_diario_medio += daily_cost * WEIGHTS[scenario]
        DoD_max_critico = max(DoD_max_critico, dod_dia)

        D_t_scenario = D_medio
        if scenario == 'sol': D_t_scenario = D_sol
        if scenario == 'nublado': D_t_scenario = D_nublado

        total_gross_demand_cost += np.sum(D_t_scenario) * WEIGHTS[scenario]

    DoD_clip = np.clip(DoD_max_critico, 0.10, 0.90)
    N_eff_float = 15.0 - 12.0 * ((DoD_clip - 0.1) / 0.8)
    N_cycle_life = max(3, int(np.floor(N_eff_float)))
    N_subst = min(N_cal_BESS, N_cycle_life)

    Custo_Total_Rede_Bruto = total_gross_demand_cost * N_DAYS_YEAR * P_grid_new
    Custo_Rede_Liquido_Anual = cost_operacional_diario_medio * N_DAYS_YEAR
    Receita_Operacional_Anual = Custo_Total_Rede_Bruto - Custo_Rede_Liquido_Anual
    OPEX_anual = CAPEX_Total * OPEX_fator

    VPL = -CAPEX_Total

    for n in range(1, N_proj + 1):
        Custo_Substituicao_BESS = 0
        if N_subst > 0 and n > 0 and n % N_subst == 0:
            # CORREÇÃO: Aplicar escalonamento do custo da BESS no ano 'n'
            Custo_Substituicao_BESS = (CAPEX_BESS_Cap + CAPEX_BESS_Pow) * capex_mult * (1 + f_cost_escalation) ** n
        FC_n = Receita_Operacional_Anual - OPEX_anual - Custo_Substituicao_BESS
        VPL += FC_n / (1 + i_new) ** n

    return VPL


# ----------------------------------------------------------------------
# FUNÇÃO AUXILIAR PARA O CÁLCULO ROBUSTO DA TIR
# ----------------------------------------------------------------------
def vpl_for_irr(taxa, fc_flux):
    """Calcula o VPL para uma dada taxa, usando o fluxo de caixa (fc_flux)."""
    vpl = 0
    for n in range(len(fc_flux)):
        vpl += fc_flux[n] / (1 + taxa) ** n
    return vpl


def calculate_robust_irr(fc_flux):
    """Calcula a TIR usando otimização Brent. Retorna -1.0 se não convergir."""

    # 1. Tentar np.irr primeiro (rápido se funcionar)
    try:
        irr_np = np.irr(fc_flux)
        if irr_np > 0 and irr_np < 10.0:  # Um intervalo razoável de taxas (0% a 1000%)
            return irr_np
    except:
        pass  # Se np.irr falhar, proceed para o método robusto

    # 2. Se np.irr falhar, usar brentq (robusto) para encontrar a raiz (VPL=0)
    try:
        # Procurar a raiz (VPL=0) no intervalo [-0.99, 10.00] (i.e., -99% a 1000%)
        # Se o VPL base for positivo, a raiz deve estar em taxa > 0
        irr_brentq = brentq(vpl_for_irr, -0.99, 10.00, args=(fc_flux,))
        return irr_brentq
    except ValueError:
        # Se brentq falhar (e.g., VPL nunca cruza zero no intervalo)
        return -1.0
    except Exception:
        return -1.0


# ----------------------------------------------------------------------
# 4. PLOT HELPERS (FIGURAS)
# ----------------------------------------------------------------------
# ... (Funções de plotagem permanecem inalteradas: plot_cash_flow, plot_dispatch_comparison, plot_cost_disaggregation, plot_tornado_sensitivity, display_dispatch) ...
def plot_cash_flow(otimos):
    N_proj_local = N_proj
    FC_flux_array = np.array(otimos['FC_flux'])
    payback_year = otimos['Payback']

    FC_acumulado = np.cumsum(FC_flux_array)

    plt.figure(figsize=(12, 6))
    years = np.arange(0, N_proj_local + 1)

    plt.plot(years, FC_acumulado, 'b-o', label='Fluxo de Caixa Acumulado', markersize=5)
    plt.bar(years, FC_flux_array, color='gray', alpha=0.3, label='Fluxo de Caixa Anual', width=0.8)
    plt.plot(payback_year, 0, 'r*', markersize=15, label=f'Payback ({payback_year:.2f} anos)')

    N_subst = otimos['N_subst_BESS']
    replacement_years = [y for y in years if y > 0 and y % N_subst == 0] if N_subst > 0 else []
    if replacement_years:
        plt.plot(replacement_years, [FC_acumulado[y] for y in replacement_years], 'kx', markersize=10,
                 label=f'Substituição BESS (a cada {N_subst} anos)', markeredgewidth=2)

    plt.axhline(0, color='r', linestyle='--', linewidth=1.5)
    plt.title(f'Figura - Fluxo de Caixa Acumulado (VPL = R$ {otimos["VPL_max"]:,.2f})', fontsize=16)
    plt.xlabel('Ano do Projeto', fontsize=12)
    plt.ylabel('Valor (R$)', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.legend(loc='best')
    plt.xticks(np.arange(0, N_proj_local + 1, 1))

    ymin = np.min(FC_acumulado)
    ymax = np.max(FC_acumulado)
    plt.ylim(ymin * 1.1, ymax * 1.1)
    plt.tight_layout()
    plt.savefig('fluxo_de_caixa_acumulado.png')
    plt.close()


def plot_dispatch_comparison(otimos):
    T = T_horizonte
    tempo = np.arange(0, T)
    scenarios = [('medio', 'Dia Médio'), ('sol', 'Dia Ensolarado'), ('nublado', 'Dia Nublado')]

    fig, axs = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
    fig.suptitle('Figura - Comparação do Despacho Ótimo de Potência (3 Dias Típicos)', fontsize=16, fontweight='bold')

    for i, (key, title) in enumerate(scenarios):
        D_t = otimos[f'D_t_{key}']
        P_PV_t = otimos[f'P_PV_t_opt_{key}']
        P_ch_t = otimos[f'P_ch_t_opt_{key}']
        P_dis_t = otimos[f'P_dis_t_opt_{key}']
        P_grid_buy_t = otimos[f'P_grid_buy_t_opt_{key}']
        P_grid_sell_t = otimos[f'P_grid_sell_t_opt_{key}']

        P_BESS = P_ch_t - P_dis_t
        P_Grid = P_grid_buy_t - P_grid_sell_t
        P_Net_Demand = D_t - P_PV_t

        ax = axs[i]
        ax.plot(tempo, P_Net_Demand, label='Déficit (-)/Excedente (+) Inicial', linestyle='--', linewidth=2)
        ax.plot(tempo, P_BESS, label='Potência BESS (Carga + / Descarga -)', linewidth=2)
        ax.plot(tempo, P_Grid, label='Potência da Rede (Compra + / Venda -)', linewidth=2)
        ax.axhline(0, color='k', linestyle='-', linewidth=0.5)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel('Potência (kW)', fontsize=10)
        ax.grid(True, linestyle='--', alpha=0.6)
        if i == 0:
            ax.legend(loc='upper right')

    axs[-1].set_xlabel('Hora do Dia (t)', fontsize=12)
    axs[-1].set_xticks(np.arange(0, T + 1, 2))
    plt.tight_layout(rect=[0, 0.03, 1, 0.98])
    plt.savefig('comparacao_despacho_3dias_novo.png')
    plt.close()


def plot_cost_disaggregation(otimos):
    CRF = (i * (1 + i) ** N_proj) / ((1 + i) ** N_proj - 1)
    CAPEX_Annualizado = otimos['CAPEX_Total'] * CRF
    OPEX_Anual = otimos['OPEX_Anual']
    Custo_Rede_Liquido = otimos['Custo_Rede_Liquido_Anual']

    costs = {
        'CAPEX Annualizado': CAPEX_Annualizado,
        'OPEX Anual': OPEX_Anual,
        'Custo Líquido da Rede': Custo_Rede_Liquido,
        'Custo de Degradação (Penalidade)': otimos['Custo_Degradacao_Anual_Ponderado']
    }

    Receita_Operacional = otimos['Receita_Operacional_Anual']

    cost_labels = list(costs.keys())
    cost_values = [v for v in costs.values()]

    all_labels = ['Receita Operacional Anual'] + cost_labels
    all_values = [Receita_Operacional] + [-v for v in cost_values]

    plt.figure(figsize=(10, 6))
    bars = plt.barh(all_labels, all_values)
    plt.title('Figura - Desagregação dos Componentes de Fluxo de Caixa Anual', fontsize=16)
    plt.xlabel('Valor (R$)', fontsize=12)
    plt.axvline(0, color='k', linestyle='-', linewidth=1.0)
    plt.grid(axis='x', linestyle='--', alpha=0.6)

    for bar in bars:
        width = bar.get_width()
        label_x_pos = width + 5000 if width > 0 else width - 5000
        ha = 'left' if width > 0 else 'right'
        plt.text(label_x_pos, bar.get_y() + bar.get_height() / 2,
                 f'R$ {abs(width):,.0f}', va='center', ha=ha, fontsize=10)

    plt.tight_layout()
    plt.savefig('desagregacao_custos_novo.png')
    plt.close()


def plot_tornado_sensitivity(results, VPL_base):
    plot_data = []
    for r in results:
        if 'CENÁRIO BASE' in r['Variação']:
            VPL_base = r['VPL']
            continue
        if VPL_base == 0:
            var_pct = 0.0
        else:
            var_pct = ((r['VPL'] - VPL_base) / VPL_base) * 100

        if 'Taxa de Desconto' in r['Variação']:
            variable = 'Taxa de Desconto'
        elif 'CAPEX Total' in r['Variação']:
            variable = 'Custo de Capital (CAPEX)'
        elif 'Tarifa de Energia' in r['Variação']:
            variable = 'Tarifa de Energia'
        else:
            continue
        plot_data.append({
            'variable': variable,
            'scenario': r['Variação'],
            'vpl': r['VPL'],
            'var_pct': var_pct,
            'i': r['i'],
            'capex': r['CAPEX'],
            'tarifa': r['Tarifa']
        })

    variables = {}
    for d in plot_data:
        if d['variable'] not in variables:
            variables[d['variable']] = []
        variables[d['variable']].append(d)

    impact_by_variable = {}
    for var, data in variables.items():
        optimistic_vpl = [d['vpl'] for d in data if 'Otimista' in d['scenario']][0]
        pessimistic_vpl = [d['vpl'] for d in data if 'Pessimista' in d['scenario']][0]
        total_impact = optimistic_vpl - pessimistic_vpl
        impact_by_variable[var] = total_impact

    sorted_unique_vars = sorted(impact_by_variable, key=impact_by_variable.get, reverse=True)
    unique_vars = sorted_unique_vars
    bar_positions = np.arange(len(unique_vars))

    plt.figure(figsize=(10, 7))
    for i, var in enumerate(unique_vars):
        data_for_var = [d for d in plot_data if d['variable'] == var]
        pes_vpl = [d['vpl'] for d in data_for_var if 'Pessimista' in d['scenario']][0]
        opt_vpl = [d['vpl'] for d in data_for_var if 'Otimista' in d['scenario']][0]
        pes_change = pes_vpl - VPL_base
        opt_change = opt_vpl - VPL_base
        plt.barh(bar_positions[i], pes_change, height=0.6, color='#e74c3c', label='Pessimista' if i == 0 else "")
        plt.barh(bar_positions[i], opt_change, height=0.6, color='#2ecc71', label='Otimista' if i == 0 else "")

    plt.axvline(0, color='gray', linestyle='--', linewidth=1)

    for i, var in enumerate(unique_vars):
        data_for_var = [d for d in plot_data if d['variable'] == var]
        pes_vpl = [d['vpl'] for d in data_for_var if 'Pessimista' in d['scenario']][0]
        opt_vpl = [d['vpl'] for d in data_for_var if 'Otimista' in d['scenario']][0]
        pes_change = pes_vpl - VPL_base
        opt_change = opt_vpl - VPL_base

        if VPL_base != 0:
            pes_pct = (pes_change / VPL_base) * 100
            opt_pct = (opt_change / VPL_base) * 100
        else:
            pes_pct = 0.0
            opt_pct = 0.0

        plt.text(pes_change, bar_positions[i], f'{pes_pct:.1f}%', va='center', ha='right', fontsize=9)
        plt.text(opt_change, bar_positions[i], f'{opt_pct:.1f}%', va='center', ha='left', fontsize=9)

    plt.yticks(bar_positions, unique_vars, fontsize=11)
    plt.title(f'Figura - Diagrama de Tornado da Sensibilidade do VPL\nVPL Base: R$ {VPL_base:,.2f}', fontsize=16,
              fontweight='bold')
    plt.xlabel('Variação do VPL (R$)', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig('analise_sensibilidade_tornado_novo.png')
    plt.close()


def display_dispatch(otimos, scenario_key, title):
    print("\n" + "=" * 80)
    print(f"               VISUALIZAÇÃO DO DESPACHO ÓTIMO ({title})")
    print("=" * 80)
    D_t = otimos[f'D_t_{scenario_key}']
    P_PV_t = otimos[f'P_PV_t_opt_{scenario_key}']
    P_ch_t = otimos[f'P_ch_t_opt_{scenario_key}']
    P_dis_t = otimos[f'P_dis_t_opt_{scenario_key}']
    SoC_t = otimos[f'SoC_t_opt_{scenario_key}']
    P_grid_buy_t = otimos[f'P_grid_buy_t_opt_{scenario_key}']
    P_grid_sell_t = otimos[f'P_grid_sell_t_opt_{scenario_key}']
    header = "{:<4} | {:<8} | {:<8} | {:<8} | {:<9} | {:<6} | {:<9} | {:<9}".format(
        "Hora", "Demanda", "PV Gen.", "PV Carga", "PV Desc.", "SoC %", "Comp.Rede", "Vend.Rede"
    )
    print(header)
    for t in range(D_t.size):
        hora = t
        demanda = D_t[t]
        pv_gen = P_PV_t[t]
        pv_ch = P_ch_t[t]
        pv_dis = P_dis_t[t]
        soc_pct = SoC_t[t] * 100
        grid_buy = P_grid_buy_t[t]
        grid_sell = P_grid_sell_t[t]
        print("{:<4} | {:<8.2f} | {:<8.2f} | {:<8.2f} | {:<9.2f} | {:<6.2f} | {:<9.2f} | {:<9.2f}".format(
            hora, demanda, pv_gen, pv_ch, pv_dis, soc_pct, grid_buy, grid_sell
        ))
    print("=" * 80)


# ----------------------------------------------------------------------
# 5. EXECUÇÃO DA OTIMIZAÇÃO E COLETA DE DADOS (run_optimization)
# ----------------------------------------------------------------------
def run_optimization():
    global N_proj, i, C_PV_kW, C_Cap_kWh, C_Pow_kW, P_grid_tarifa, OPEX_fator, N_cal_BESS, eta_ch, eta_dis
    global T_horizonte, C_Degrad_kWh, G_norm_medio, D_medio, G_norm_sol, D_sol, G_norm_nublado, D_nublado, WEIGHTS, N_DAYS_YEAR

    bounds = [
        (10, 50),  # P_PV_inst (kW)
        (30, 100),  # C_BESS (kWh)
        (5, 20),  # P_BESS_nom (kW)
        (0.10, 0.208)  # DoD_max (a.u. - limitado a 20.8%)
    ]
    print("Iniciando otimização AG-MILP Resiliente (3 Dias Típicos) - DoD RESTRICTED...")

    history_de = []

    def de_callback(xk, convergence=None):
        try:
            fval = objective_function_vpl(xk)
            vpl_pos = -fval
            history_de.append(vpl_pos)
        except Exception:
            pass
        return False

    result = differential_evolution(
        objective_function_vpl,
        bounds,
        maxiter=100,
        popsize=20,
        polish=True,
        disp=True,
        callback=de_callback
    )
    print("Otimização concluída.")

    # Geração do gráfico de convergência
    try:
        steps = np.arange(1, len(history_de) + 1)
        plt.figure(figsize=(8, 4))
        plt.plot(steps, history_de, marker='o', linewidth=1.5)
        plt.xlabel('Geração / Iteração')
        plt.ylabel('VPL (R$)')
        plt.title('Histórico de Convergência do Algoritmo AG–MILP')
        plt.grid(True)
        plt.tight_layout()
        plt.savefig('convergencia_ag_milp.png', dpi=300)
        plt.close()
    except Exception as e:
        print(f"Falha ao gerar gráfico de convergência: {e}")

    P_PV_inst_opt, C_BESS_opt, P_BESS_nom_opt, DoD_max_opt = result.x
    VPL_max = -result.fun

    P_PV_inst_opt = np.round(P_PV_inst_opt, 2)
    C_BESS_opt = np.round(C_BESS_opt, 2)
    P_BESS_nom_opt = np.round(P_BESS_nom_opt, 2)

    CAPEX_PV = P_PV_inst_opt * C_PV_kW
    CAPEX_BESS_Cap = C_BESS_opt * C_Cap_kWh
    CAPEX_BESS_Pow = P_BESS_nom_opt * C_Pow_kW
    CAPEX_Total = CAPEX_PV + CAPEX_BESS_Cap + CAPEX_BESS_Pow

    sim_medio = dispatch_milp_sim(P_PV_inst_opt, C_BESS_opt, P_BESS_nom_opt, DoD_max_opt, G_norm_medio, D_medio,
                                  P_grid_tarifa, C_Degrad_kWh)
    sim_sol = dispatch_milp_sim(P_PV_inst_opt, C_BESS_opt, P_BESS_nom_opt, DoD_max_opt, G_norm_sol, D_sol,
                                P_grid_tarifa, C_Degrad_kWh)
    sim_nublado = dispatch_milp_sim(P_PV_inst_opt, C_BESS_opt, P_BESS_nom_opt, DoD_max_opt, G_norm_nublado, D_nublado,
                                    P_grid_tarifa, C_Degrad_kWh)

    cost_operacional_diario_medio = 0.0
    total_gross_demand_cost = 0.0
    DoD_max_critico = 0.0
    Custo_Degradacao_Anual_Ponderado = 0.0

    simulations = {'medio': sim_medio, 'sol': sim_sol, 'nublado': sim_nublado}

    for scenario, result_tuple in simulations.items():
        daily_cost, dod_dia, degrad_cost_dia, _, _, _, _, _, _ = result_tuple
        cost_operacional_diario_medio += daily_cost * WEIGHTS[scenario]
        DoD_max_critico = max(DoD_max_critico, dod_dia)
        Custo_Degradacao_Anual_Ponderado += degrad_cost_dia * WEIGHTS[scenario] * N_DAYS_YEAR

        D_t_scenario = D_medio
        if scenario == 'sol': D_t_scenario = D_sol
        if scenario == 'nublado': D_t_scenario = D_nublado

        total_gross_demand_cost += np.sum(D_t_scenario) * WEIGHTS[scenario]

    DoD_clip = np.clip(DoD_max_critico, 0.10, 0.90)
    N_eff_float = 15.0 - 12.0 * ((DoD_clip - 0.1) / 0.8)
    N_cycle_life = max(3, int(np.floor(N_eff_float)))
    N_subst = min(N_cal_BESS, N_cycle_life)

    Custo_Total_Rede_Bruto = total_gross_demand_cost * N_DAYS_YEAR * P_grid_tarifa
    Custo_Rede_Liquido_Anual = cost_operacional_diario_medio * N_DAYS_YEAR
    Receita_Operacional_Anual = Custo_Total_Rede_Bruto - Custo_Rede_Liquido_Anual
    OPEX_anual = CAPEX_Total * OPEX_fator

    # Cálculo da TIR/Payback (Fluxo de Caixa)
    FC_flux = [-CAPEX_Total]
    for n in range(1, N_proj + 1):
        Custo_Substituicao_BESS = 0
        if N_subst > 0 and n > 0 and n % N_subst == 0:
            # CORREÇÃO: Aplicar escalonamento do custo da BESS no ano 'n'
            Custo_Substituicao_BESS = (CAPEX_BESS_Cap + CAPEX_BESS_Pow) * (1 + f_cost_escalation) ** n
        FC_n = Receita_Operacional_Anual - OPEX_anual - Custo_Substituicao_BESS
        FC_flux.append(FC_n)

    FC_acumulado = np.cumsum(FC_flux)
    payback_year = N_proj + 1
    for n in range(1, N_proj + 2):
        if FC_acumulado[n] >= 0:
            payback_year = n - 1 + abs(FC_acumulado[n - 1]) / FC_flux[n]
            break

    # CÁLCULO ROBUSTO DA TIR (SUBSTITUINDO np.irr)
    TIR = calculate_robust_irr(FC_flux)

    # Coleta de dados de despacho para plots
    _, _, _, SoC_t_opt_medio, P_PV_t_opt_medio, P_ch_t_opt_medio, P_dis_t_opt_medio, P_grid_buy_t_opt_medio, P_grid_sell_t_opt_medio = sim_medio
    _, _, _, SoC_t_opt_sol, P_PV_t_opt_sol, P_ch_t_opt_sol, P_dis_t_opt_sol, P_grid_buy_t_opt_sol, P_grid_sell_t_opt_sol = sim_sol
    _, _, _, SoC_t_opt_nublado, P_PV_t_opt_nublado, P_ch_t_opt_nublado, P_dis_t_opt_nublado, P_grid_buy_t_opt_nublado, P_grid_sell_t_opt_nublado = sim_nublado

    otimos = {
        'P_PV_inst_opt': P_PV_inst_opt,
        'C_BESS_opt': C_BESS_opt,
        'P_BESS_nom_opt': P_BESS_nom_opt,
        'DoD_max_opt': DoD_max_opt,
        'VPL_max': VPL_max,
        'CAPEX_Total': CAPEX_Total,
        'Receita_Operacional_Anual': Receita_Operacional_Anual,
        'OPEX_Anual': OPEX_anual,
        'Custo_Total_Rede_Bruto': Custo_Total_Rede_Bruto,
        'Custo_Rede_Liquido_Anual': Custo_Rede_Liquido_Anual,
        'Custo_Degradacao_Anual_Ponderado': Custo_Degradacao_Anual_Ponderado,
        'N_subst_BESS': N_subst,
        'FC_flux': FC_flux,
        'Payback': payback_year,
        'TIR': TIR,
        'SoC_t_opt_medio': SoC_t_opt_medio, 'P_PV_t_opt_medio': P_PV_t_opt_medio, 'P_ch_t_opt_medio': P_ch_t_opt_medio,
        'P_dis_t_opt_medio': P_dis_t_opt_medio, 'P_grid_buy_t_opt_medio': P_grid_buy_t_opt_medio,
        'P_grid_sell_t_opt_medio': P_grid_sell_t_opt_medio,
        'D_t_medio': D_medio,
        'SoC_t_opt_sol': SoC_t_opt_sol, 'P_PV_t_opt_sol': P_PV_t_opt_sol, 'P_ch_t_opt_sol': P_ch_t_opt_sol,
        'P_dis_t_opt_sol': P_dis_t_opt_sol, 'P_grid_buy_t_opt_sol': P_grid_buy_t_opt_sol,
        'P_grid_sell_t_opt_sol': P_grid_sell_t_opt_sol,
        'D_t_sol': D_sol,
        'SoC_t_opt_nublado': SoC_t_opt_nublado, 'P_PV_t_opt_nublado': P_PV_t_opt_nublado,
        'P_ch_t_opt_nublado': P_ch_t_opt_nublado, 'P_dis_t_opt_nublado': P_dis_t_opt_nublado,
        'P_grid_buy_t_opt_nublado': P_grid_buy_t_opt_nublado, 'P_grid_sell_t_opt_nublado': P_grid_sell_t_opt_nublado,
        'D_t_nublado': D_nublado,
    }

    # Gerar plot de SoC
    plot_soc_t(otimos)

    return otimos


# ----------------------------------------------------------------------
# 6. ANÁLISE DE SENSIBILIDADE (run_sensitivity_analysis)
# ----------------------------------------------------------------------
def run_sensitivity_analysis(otimos):
    x_opt = [otimos['P_PV_inst_opt'], otimos['C_BESS_opt'], otimos['P_BESS_nom_opt'], otimos['DoD_max_opt']]

    results = []

    # Usa a Taxa de Desconto (i) e a Tarifa de Energia (P_grid_tarifa) globais
    global i, P_grid_tarifa

    # CENÁRIO BASE (Taxa de Desconto: 15.0%, CAPEX: 1.0x, Tarifa: R$ 0.70/kWh)
    VPL_base = objective_function_vpl_fixed_params(x_opt, i, 1.0, P_grid_tarifa)
    results.append({
        'Variação': 'CENÁRIO BASE',
        'VPL': VPL_base,
        'i': i * 100,
        'CAPEX': '1.0x',
        'Tarifa': P_grid_tarifa
    })

    # Variações da Taxa de Desconto (+/- 20% do 15.0% = 12.0% e 18.0%)
    i_pessimista = i * 1.2
    i_otimista = i * 0.8
    results.append({
        'Variação': f'Taxa de Desconto (Pessimista: {i_pessimista * 100:.1f}%)',
        'VPL': objective_function_vpl_fixed_params(x_opt, i_pessimista, 1.0, P_grid_tarifa),
        'i': i_pessimista * 100,
        'CAPEX': '1.0x',
        'Tarifa': P_grid_tarifa
    })
    results.append({
        'Variação': f'Taxa de Desconto (Otimista: {i_otimista * 100:.1f}%)',
        'VPL': objective_function_vpl_fixed_params(x_opt, i_otimista, 1.0, P_grid_tarifa),
        'i': i_otimista * 100,
        'CAPEX': '1.0x',
        'Tarifa': P_grid_tarifa
    })

    # Variações do Custo de Capital CAPEX (+/- 15%)
    capex_pessimista = 1.15
    capex_otimista = 0.85
    results.append({
        'Variação': f'CAPEX Total (Pessimista: +15%)',
        'VPL': objective_function_vpl_fixed_params(x_opt, i, capex_pessimista, P_grid_tarifa),
        'i': i * 100,
        'CAPEX': f'{capex_pessimista}x',
        'Tarifa': P_grid_tarifa
    })
    results.append({
        'Variação': f'CAPEX Total (Otimista: -15%)',
        'VPL': objective_function_vpl_fixed_params(x_opt, i, capex_otimista, P_grid_tarifa),
        'i': i * 100,
        'CAPEX': f'{capex_otimista}x',
        'Tarifa': P_grid_tarifa
    })

    # Variações da Tarifa de Energia (+/- 15%)
    tarifa_pessimista = P_grid_tarifa * 0.85  # Tarifa mais baixa é pessimista (menor economia)
    tarifa_otimista = P_grid_tarifa * 1.15  # Tarifa mais alta é otimista (maior economia)
    results.append({
        'Variação': f'Tarifa de Energia (Pessimista: R$ {tarifa_pessimista:.2f}/kWh)',
        'VPL': objective_function_vpl_fixed_params(x_opt, i, 1.0, tarifa_pessimista),
        'i': i * 100,
        'CAPEX': '1.0x',
        'Tarifa': tarifa_pessimista
    })
    results.append({
        'Variação': f'Tarifa de Energia (Otimista: R$ {tarifa_otimista:.2f}/kWh)',
        'VPL': objective_function_vpl_fixed_params(x_opt, i, 1.0, tarifa_otimista),
        'i': i * 100,
        'CAPEX': '1.0x',
        'Tarifa': tarifa_otimista
    })

    return results


# ----------------------------------------------------------------------
# 7. PLOT SOC
# ----------------------------------------------------------------------
def plot_soc_t(otimos):
    T = T_horizonte
    tempo = np.arange(0, T)
    scenarios = [('medio', 'Dia Médio'), ('sol', 'Dia Ensolarado'), ('nublado', 'Dia Nublado')]

    plt.figure(figsize=(10, 5))
    plt.title('Figura - SoC da BESS no Despacho Ótimo (3 Dias Típicos)', fontsize=14)
    plt.xlabel('Hora do Dia (t)', fontsize=12)
    plt.ylabel('SoC (%)', fontsize=12)
    plt.ylim(80, 105)

    for key, title in scenarios:
        SoC_t = otimos[f'SoC_t_opt_{key}'] * 100
        plt.plot(tempo, SoC_t, label=title, linewidth=2)

    SoC_min_limit = (1.0 - otimos['DoD_max_opt']) * 100
    plt.axhline(100, color='gray', linestyle='--', linewidth=1)
    plt.axhline(SoC_min_limit, color='r', linestyle='--', linewidth=1, label=f'SoC Mínimo ({SoC_min_limit:.1f}%)')

    plt.legend(loc='lower left')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(np.arange(0, T + 1, 2))
    plt.tight_layout()
    plt.savefig('soc_despacho_otimo_resiliente.png')
    plt.close()


# ----------------------------------------------------------------------
# 8. MAIN (Adicionado)
# ----------------------------------------------------------------------
if __name__ == '__main__':
    otimos = run_optimization()

    print(f"\n*O gráfico de convergência foi gerado como 'convergencia_ag_milp.png'.")
    plot_cash_flow(otimos)
    print(f"*O gráfico do Fluxo de Caixa Acumulado (Figura) foi gerado como 'fluxo_de_caixa_acumulado.png'. ")
    plot_dispatch_comparison(otimos)
    print(f"*O gráfico de Comparação de Despacho (Figura) foi gerado como 'comparacao_despacho_3dias_novo.png'.")
    plot_cost_disaggregation(otimos)
    print(f"*O gráfico de Desagregação de Custos (Figura) foi gerado como 'desagregacao_custos_novo.png'.")

    sensitivity_results = run_sensitivity_analysis(otimos)
    plot_tornado_sensitivity(sensitivity_results, otimos['VPL_max'])
    print(
        f"*O gráfico da Análise de Sensibilidade (Figura - Tornado) foi gerado como 'analise_sensibilidade_tornado_novo.png'.")

    print("\n" + "=" * 80)
    print("        RESULTADOS DA OTIMIZAÇÃO HÍBRIDA AG-MILP RESILIENTE (DoD < 20.8%)")
    print("=" * 80)

    print(f"P_PV_inst_opt: {otimos['P_PV_inst_opt']:.2f} kW")
    print(f"C_BESS_opt: {otimos['C_BESS_opt']:.2f} kWh")
    print(f"P_BESS_nom_opt: {otimos['P_BESS_nom_opt']:.2f} kW")
    print(f"DoD_max_opt: {otimos['DoD_max_opt'] * 100:.2f} %")
    print(f"VPL_max: R$ {otimos['VPL_max']:,.2f}")
    # Nota: A TIR será recalculada de forma robusta aqui.
    print(f"TIR: {otimos['TIR'] * 100:.2f} %")
    print(f"Payback: {otimos['Payback']:.2f} anos")
    print(f"CAPEX_Total: R$ {otimos['CAPEX_Total']:,.2f}")

    display_dispatch(otimos, 'medio', 'Dia Médio')