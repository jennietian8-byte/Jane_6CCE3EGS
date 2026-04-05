from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linprog


ROOT = Path("/Users/xinyueqiao/workspace/egs")
DATA_DIR = ROOT / "Individual CW datasets"
OUTPUT_DIR = ROOT / "caseA_outputs"

DT_HOURS = 0.5
BATTERY = {
    "E_max": 5.0,
    "P_ch_max": 2.5,
    "P_dis_max": 2.5,
    "eta_ch": 0.95,
    "eta_dis": 0.95,
    "E_init": 2.5,
}
DEG_CASES = [0.00, 0.02, 0.05, 0.10]


@dataclass
class EVEvent:
    event_id: int
    arrival_disc: pd.Timestamp
    departure_disc: pd.Timestamp
    start_idx: int
    end_idx: int
    required_energy_kwh: float
    max_charge_power_kw: float
    feasible: bool
    max_deliverable_kwh: float


def load_home_data() -> pd.DataFrame:
    df = pd.read_csv(
        DATA_DIR / "caseA_smart_home_30min_summer.csv",
        parse_dates=["timestamp"],
    )
    df["total_load_kw"] = df["base_load_kw"]
    return df


def discretise_ev_events(home: pd.DataFrame) -> tuple[pd.DataFrame, list[EVEvent], np.ndarray]:
    ev = pd.read_csv(
        DATA_DIR / "caseA_ev_events.csv",
        parse_dates=["arrival_time", "departure_time"],
    )
    ts_to_idx = {ts: i for i, ts in enumerate(home["timestamp"])}
    horizon_end = home["timestamp"].iloc[-1] + pd.Timedelta(minutes=30)

    availability_max = np.zeros(len(home))
    events: list[EVEvent] = []

    for i, row in ev.iterrows():
        arrival_disc = row["arrival_time"].ceil("30min")
        departure_disc = row["departure_time"].floor("30min")
        arrival_disc = max(arrival_disc, home["timestamp"].iloc[0])
        departure_disc = min(departure_disc, horizon_end)

        start_idx = ts_to_idx.get(arrival_disc, len(home))
        end_idx = ts_to_idx.get(departure_disc, len(home))

        if departure_disc == horizon_end:
            end_idx = len(home)
        if start_idx == len(home) and arrival_disc != horizon_end:
            raise KeyError(f"Arrival timestamp {arrival_disc} not on 30-min grid")

        window_steps = max(0, end_idx - start_idx)
        max_deliverable_kwh = row["max_charge_power_kw"] * window_steps * DT_HOURS
        feasible = window_steps > 0 and max_deliverable_kwh + 1e-9 >= row["required_energy_kwh"]

        events.append(
            EVEvent(
                event_id=i + 1,
                arrival_disc=arrival_disc,
                departure_disc=departure_disc,
                start_idx=start_idx,
                end_idx=end_idx,
                required_energy_kwh=float(row["required_energy_kwh"]),
                max_charge_power_kw=float(row["max_charge_power_kw"]),
                feasible=feasible,
                max_deliverable_kwh=max_deliverable_kwh,
            )
        )

        if window_steps > 0:
            availability_max[start_idx:end_idx] = np.maximum(
                availability_max[start_idx:end_idx],
                float(row["max_charge_power_kw"]),
            )

    ev["arrival_disc"] = [e.arrival_disc for e in events]
    ev["departure_disc"] = [e.departure_disc for e in events]
    ev["start_idx"] = [e.start_idx for e in events]
    ev["end_idx"] = [e.end_idx for e in events]
    ev["feasible"] = [e.feasible for e in events]
    ev["max_deliverable_kwh"] = [e.max_deliverable_kwh for e in events]
    return ev, events, availability_max


def solve_rule_based(
    home: pd.DataFrame,
    ev_power_kw: np.ndarray | None = None,
) -> dict:
    n = len(home)
    pv = home["pv_kw"].to_numpy()
    load = home["base_load_kw"].to_numpy().copy()
    if ev_power_kw is not None:
        load = load + ev_power_kw

    p_ch = np.zeros(n)
    p_dis = np.zeros(n)
    g_imp = np.zeros(n)
    g_exp = np.zeros(n)
    soc = np.zeros(n + 1)
    soc[0] = BATTERY["E_init"]

    for t in range(n):
        remaining_after = n - t - 1
        future_recoverable = (
            remaining_after * BATTERY["eta_ch"] * BATTERY["P_ch_max"] * DT_HOURS
        )
        floor_after_step = max(0.0, BATTERY["E_init"] - future_recoverable)

        deficit = load[t] - pv[t]
        if deficit >= 0:
            max_discharge = min(
                BATTERY["P_dis_max"],
                max(0.0, (soc[t] - floor_after_step) * BATTERY["eta_dis"] / DT_HOURS),
            )
            p_dis[t] = min(deficit, max_discharge)
            g_imp[t] = deficit - p_dis[t]
            g_exp[t] = 0.0
        else:
            surplus = -deficit
            max_charge = min(
                BATTERY["P_ch_max"],
                max(0.0, (BATTERY["E_max"] - soc[t]) / (BATTERY["eta_ch"] * DT_HOURS)),
            )
            p_ch[t] = min(surplus, max_charge)
            g_exp[t] = surplus - p_ch[t]
            g_imp[t] = 0.0

        soc[t + 1] = (
            soc[t]
            + BATTERY["eta_ch"] * p_ch[t] * DT_HOURS
            - (p_dis[t] / BATTERY["eta_dis"]) * DT_HOURS
        )

        if soc[t + 1] + 1e-9 < floor_after_step:
            extra_power = min(
                BATTERY["P_ch_max"] - p_ch[t],
                (floor_after_step - soc[t + 1]) / (BATTERY["eta_ch"] * DT_HOURS),
            )
            extra_power = max(0.0, extra_power)
            p_ch[t] += extra_power
            g_imp[t] += extra_power
            soc[t + 1] += BATTERY["eta_ch"] * extra_power * DT_HOURS

    return {
        "p_ch_kw": p_ch,
        "p_dis_kw": p_dis,
        "g_imp_kw": g_imp,
        "g_exp_kw": g_exp,
        "p_ev_kw": np.zeros(n) if ev_power_kw is None else ev_power_kw,
        "soc_kwh": soc,
    }


def idx_range(var_idx: int, n: int) -> slice:
    return slice(var_idx * n, (var_idx + 1) * n)


def solve_optimal_dispatch(
    home: pd.DataFrame,
    events: list[EVEvent] | None = None,
    availability_max: np.ndarray | None = None,
    c_deg: float = 0.0,
) -> dict:
    n = len(home)
    num_vars = 5 * n + (n + 1)
    pch_idx, pdis_idx, gimp_idx, gexp_idx, pev_idx = range(5)
    soc_offset = 5 * n

    c = np.zeros(num_vars)
    c[idx_range(gimp_idx, n)] = home["import_tariff_gbp_per_kwh"].to_numpy() * DT_HOURS
    c[idx_range(gexp_idx, n)] = -home["export_price_gbp_per_kwh"].to_numpy() * DT_HOURS
    c[idx_range(pch_idx, n)] = c_deg * DT_HOURS
    c[idx_range(pdis_idx, n)] = c_deg * DT_HOURS

    a_eq = []
    b_eq = []

    total_load = home["base_load_kw"].to_numpy()
    for t in range(n):
        row = np.zeros(num_vars)
        row[idx_range(pdis_idx, n)][t] = 1.0
        row[idx_range(gimp_idx, n)][t] = 1.0
        row[idx_range(pch_idx, n)][t] = -1.0
        row[idx_range(gexp_idx, n)][t] = -1.0
        row[idx_range(pev_idx, n)][t] = -1.0
        a_eq.append(row)
        b_eq.append(total_load[t] - home["pv_kw"].iat[t])

    for t in range(n):
        row = np.zeros(num_vars)
        row[soc_offset + t + 1] = 1.0
        row[soc_offset + t] = -1.0
        row[idx_range(pch_idx, n)][t] = -BATTERY["eta_ch"] * DT_HOURS
        row[idx_range(pdis_idx, n)][t] = DT_HOURS / BATTERY["eta_dis"]
        a_eq.append(row)
        b_eq.append(0.0)

    row = np.zeros(num_vars)
    row[soc_offset] = 1.0
    a_eq.append(row)
    b_eq.append(BATTERY["E_init"])

    a_ub = []
    b_ub = []

    for t in range(n):
        row = np.zeros(num_vars)
        row[idx_range(gexp_idx, n)][t] = 1.0
        a_ub.append(row)
        b_ub.append(home["pv_kw"].iat[t])

    row = np.zeros(num_vars)
    row[soc_offset + n] = -1.0
    a_ub.append(row)
    b_ub.append(-BATTERY["E_init"])

    if events is not None:
        for event in events:
            row = np.zeros(num_vars)
            for t in range(event.start_idx, event.end_idx):
                row[idx_range(pev_idx, n)][t] = -DT_HOURS
            a_ub.append(row)
            b_ub.append(-event.required_energy_kwh)

    bounds: list[tuple[float, float | None]] = []
    for _ in range(n):
        bounds.append((0.0, BATTERY["P_ch_max"]))  # p_ch
    for _ in range(n):
        bounds.append((0.0, BATTERY["P_dis_max"]))  # p_dis
    for _ in range(n):
        bounds.append((0.0, None))  # g_imp
    for _ in range(n):
        bounds.append((0.0, None))  # g_exp
    if availability_max is None:
        availability_max = np.zeros(n)
    for t in range(n):
        bounds.append((0.0, float(availability_max[t])))
    for _ in range(n + 1):
        bounds.append((0.0, BATTERY["E_max"]))

    result = linprog(
        c=c,
        A_ub=np.array(a_ub),
        b_ub=np.array(b_ub),
        A_eq=np.array(a_eq),
        b_eq=np.array(b_eq),
        bounds=bounds,
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"LP failed: {result.message}")

    x = result.x
    return {
        "p_ch_kw": x[idx_range(pch_idx, n)],
        "p_dis_kw": x[idx_range(pdis_idx, n)],
        "g_imp_kw": x[idx_range(gimp_idx, n)],
        "g_exp_kw": x[idx_range(gexp_idx, n)],
        "p_ev_kw": x[idx_range(pev_idx, n)],
        "soc_kwh": x[soc_offset : soc_offset + n + 1],
        "objective_gbp": result.fun,
    }


def calculate_metrics(
    home: pd.DataFrame,
    dispatch: dict,
    c_deg: float = 0.0,
) -> dict:
    pv_total_kwh = home["pv_kw"].sum() * DT_HOURS
    pv_local_kwh = (home["pv_kw"].to_numpy() - dispatch["g_exp_kw"]).sum() * DT_HOURS
    load_total_kwh = home["base_load_kw"].sum() * DT_HOURS
    ev_total_kwh = dispatch["p_ev_kw"].sum() * DT_HOURS
    import_cost = (
        home["import_tariff_gbp_per_kwh"].to_numpy() * dispatch["g_imp_kw"] * DT_HOURS
    ).sum()
    export_revenue = (
        home["export_price_gbp_per_kwh"].to_numpy() * dispatch["g_exp_kw"] * DT_HOURS
    ).sum()
    throughput_kwh = ((dispatch["p_ch_kw"] + dispatch["p_dis_kw"]) * DT_HOURS).sum()
    degradation_cost = c_deg * throughput_kwh
    net_cost = import_cost - export_revenue + degradation_cost

    return {
        "pv_total_kwh": pv_total_kwh,
        "load_total_kwh": load_total_kwh,
        "ev_delivered_kwh": ev_total_kwh,
        "grid_import_kwh": dispatch["g_imp_kw"].sum() * DT_HOURS,
        "grid_export_kwh": dispatch["g_exp_kw"].sum() * DT_HOURS,
        "pv_local_kwh": pv_local_kwh,
        "battery_charge_kwh": dispatch["p_ch_kw"].sum() * DT_HOURS,
        "battery_discharge_kwh": dispatch["p_dis_kw"].sum() * DT_HOURS,
        "battery_throughput_kwh": throughput_kwh,
        "peak_grid_import_kw": dispatch["g_imp_kw"].max(),
        "import_cost_gbp": import_cost,
        "export_revenue_gbp": export_revenue,
        "degradation_cost_gbp": degradation_cost,
        "net_cost_gbp": net_cost,
        "self_consumption_ratio": 0.0 if pv_total_kwh == 0 else pv_local_kwh / pv_total_kwh,
        "self_sufficiency_ratio": 1.0
        - ((dispatch["g_imp_kw"].sum() * DT_HOURS) / (load_total_kwh + ev_total_kwh)),
        "final_soc_kwh": dispatch["soc_kwh"][-1],
    }


def verify_dispatch(
    home: pd.DataFrame,
    dispatch: dict,
    events: list[EVEvent] | None = None,
) -> dict:
    lhs = home["pv_kw"].to_numpy() + dispatch["p_dis_kw"] + dispatch["g_imp_kw"]
    rhs = (
        home["base_load_kw"].to_numpy()
        + dispatch["p_ch_kw"]
        + dispatch["g_exp_kw"]
        + dispatch["p_ev_kw"]
    )
    residual = lhs - rhs

    checks = {
        "max_balance_residual": float(np.max(np.abs(residual))),
        "soc_min_kwh": float(dispatch["soc_kwh"].min()),
        "soc_max_kwh": float(dispatch["soc_kwh"].max()),
        "max_charge_kw": float(dispatch["p_ch_kw"].max()),
        "max_discharge_kw": float(dispatch["p_dis_kw"].max()),
        "pv_limit_violation_kw": float(
            np.max(np.maximum(0.0, dispatch["g_exp_kw"] - home["pv_kw"].to_numpy()))
        ),
        "negative_flow_min_kw": float(
            min(
                dispatch["p_ch_kw"].min(),
                dispatch["p_dis_kw"].min(),
                dispatch["g_imp_kw"].min(),
                dispatch["g_exp_kw"].min(),
                dispatch["p_ev_kw"].min(),
            )
        ),
        "terminal_soc_gap_kwh": float(dispatch["soc_kwh"][-1] - BATTERY["E_init"]),
    }

    if events is not None:
        checks["ev_off_window_violation_kw"] = 0.0
        availability = np.zeros(len(home))
        for event in events:
            if event.end_idx > event.start_idx:
                availability[event.start_idx : event.end_idx] = np.maximum(
                    availability[event.start_idx : event.end_idx],
                    event.max_charge_power_kw,
                )
        off_window_mask = availability < 1e-9
        if off_window_mask.any():
            checks["ev_off_window_violation_kw"] = float(dispatch["p_ev_kw"][off_window_mask].max(initial=0.0))

        event_shortfalls = []
        for event in events:
            delivered = dispatch["p_ev_kw"][event.start_idx : event.end_idx].sum() * DT_HOURS
            event_shortfalls.append(delivered - event.required_energy_kwh)
        checks["min_event_energy_margin_kwh"] = float(min(event_shortfalls))

    return checks


def build_ev_summary(events: list[EVEvent], dispatch: dict) -> pd.DataFrame:
    rows = []
    for event in events:
        delivered = dispatch["p_ev_kw"][event.start_idx : event.end_idx].sum() * DT_HOURS
        rows.append(
            {
                "event_id": event.event_id,
                "arrival_disc": event.arrival_disc,
                "departure_disc": event.departure_disc,
                "required_energy_kwh": event.required_energy_kwh,
                "delivered_energy_kwh": delivered,
                "energy_margin_kwh": delivered - event.required_energy_kwh,
                "max_charge_power_kw": event.max_charge_power_kw,
                "feasible_precheck": event.feasible,
                "max_deliverable_kwh": event.max_deliverable_kwh,
            }
        )
    return pd.DataFrame(rows)


def plot_cost_comparison(summary: pd.DataFrame) -> None:
    core = summary[summary["scenario"].isin(["Base-RB", "Base-OPT", "EV-OPT", "EV-DEG-OPT"])]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(core["scenario"], core["net_cost_gbp"], color=["#d8a657", "#7daea3", "#89b482", "#ea6962"])
    ax.set_ylabel("Net cost (GBP)")
    ax.set_title("Scenario Cost Comparison")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "cost_comparison.png", dpi=200)
    plt.close(fig)


def plot_soc(home: pd.DataFrame, dispatches: dict[str, dict]) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    timestamps = home["timestamp"]
    for name in ["Base-RB", "Base-OPT", "EV-OPT", "EV-DEG-OPT"]:
        ax.plot(timestamps, dispatches[name]["soc_kwh"][:-1], label=name, linewidth=1.4)
    ax.axhline(BATTERY["E_init"], color="grey", linestyle="--", linewidth=1, label="Initial SOC")
    ax.set_ylabel("Battery SOC (kWh)")
    ax.set_title("SOC Trajectories Across Core Scenarios")
    ax.legend(ncol=5, fontsize=8, frameon=False, loc="upper center")
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "soc_comparison.png", dpi=200)
    plt.close(fig)


def plot_dispatch_window(home: pd.DataFrame, dispatch: dict, title: str, filename: str) -> None:
    window = (home["timestamp"] >= pd.Timestamp("2025-07-10 00:00:00")) & (
        home["timestamp"] < pd.Timestamp("2025-07-13 00:00:00")
    )
    ts = home.loc[window, "timestamp"]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    axes[0].plot(ts, home.loc[window, "pv_kw"], label="PV", color="#689d6a")
    axes[0].plot(ts, home.loc[window, "base_load_kw"], label="Base load", color="#458588")
    axes[0].plot(ts, dispatch["p_ev_kw"][window], label="EV charge", color="#cc241d")
    axes[0].plot(ts, dispatch["g_imp_kw"][window], label="Grid import", color="#d79921")
    axes[0].plot(ts, dispatch["g_exp_kw"][window], label="Grid export", color="#8ec07c")
    axes[0].plot(ts, dispatch["p_ch_kw"][window], label="Battery charge", color="#b16286")
    axes[0].plot(ts, dispatch["p_dis_kw"][window], label="Battery discharge", color="#076678")
    axes[0].set_ylabel("Power (kW)")
    axes[0].set_title(title)
    axes[0].grid(alpha=0.25)
    axes[0].legend(ncol=4, fontsize=8, frameon=False)

    axes[1].plot(ts, dispatch["soc_kwh"][:-1][window], color="#3c3836")
    axes[1].axhline(BATTERY["E_init"], color="grey", linestyle="--", linewidth=1)
    axes[1].set_ylabel("SOC (kWh)")
    axes[1].set_title("Battery State of Charge")
    axes[1].grid(alpha=0.25)

    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=200)
    plt.close(fig)


def plot_deg_sensitivity(summary: pd.DataFrame) -> None:
    sens = summary[summary["scenario"].str.startswith("EV-DEG-")]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(sens["degradation_cost_rate_gbp_per_kwh"], sens["battery_throughput_kwh"], marker="o", color="#458588")
    ax1.set_xlabel("Degradation penalty (GBP/kWh throughput)")
    ax1.set_ylabel("Battery throughput (kWh)", color="#458588")
    ax1.tick_params(axis="y", labelcolor="#458588")
    ax1.grid(alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(sens["degradation_cost_rate_gbp_per_kwh"], sens["net_cost_gbp"], marker="s", color="#cc241d")
    ax2.set_ylabel("Net cost (GBP)", color="#cc241d")
    ax2.tick_params(axis="y", labelcolor="#cc241d")
    ax1.set_title("Battery Degradation Sensitivity")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "degradation_sensitivity.png", dpi=200)
    plt.close(fig)


def plot_ev_delivery(ev_summary: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(ev_summary))
    ax.bar(x - 0.2, ev_summary["required_energy_kwh"], width=0.4, label="Required", color="#d79921")
    ax.bar(x + 0.2, ev_summary["delivered_energy_kwh"], width=0.4, label="Delivered", color="#689d6a")
    ax.set_xlabel("EV event")
    ax.set_ylabel("Energy (kWh)")
    ax.set_title("EV Charging Requirement vs Delivered Energy")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "ev_delivery.png", dpi=200)
    plt.close(fig)


def write_report(
    home: pd.DataFrame,
    summary: pd.DataFrame,
    verification: dict[str, dict],
    ev_df: pd.DataFrame,
) -> None:
    core = summary.set_index("scenario")
    deg = summary[summary["scenario"].str.startswith("EV-DEG-")].copy()
    best_deg = core.loc["EV-DEG-OPT"]

    report = f"""# Smart Home Energy Management with PV-Battery System: Dispatch Comparison with EV Integration and Battery Degradation

## 1. Introduction

This coursework studies a smart home energy management problem using July summer data at 30-minute resolution. The system includes household electrical demand, rooftop PV, a 5 kWh battery, and a grid connection. Two dispatch approaches are compared: a rule-based controller and a cost-optimal linear programme. The model is then extended with EV charging and a throughput-based battery degradation penalty. The rule-based controller provides a realistic and interpretable baseline, while the optimisation gives a perfect-foresight lower bound on operating cost.

## 2. Case Description And Data

- Horizon: 30 days, `T = {len(home)}` half-hourly steps, `dt = 0.5 h`
- Average PV generation: `{home["pv_kw"].sum() * DT_HOURS / 30:.2f} kWh/day`
- Average base load: `{home["base_load_kw"].sum() * DT_HOURS / 30:.2f} kWh/day`
- EV events: `{len(ev_df)}` events, average required energy `{ev_df["required_energy_kwh"].mean():.2f} kWh/event`
- Average EV energy across the month: `{ev_df["required_energy_kwh"].sum() / 30:.2f} kWh/day`

### System Topology

```mermaid
flowchart LR
    PV["PV array"] --> BUS["Electricity bus"]
    GRID["Grid"] <--> BUS
    BAT["Battery"] <--> BUS
    EV["EV charging"] <-- BUS
    LOAD["Household load"] <-- BUS
```

### Main Assumptions

- Battery usable capacity `E_max = 5 kWh`
- Charge/discharge power limits `2.5 kW`
- Charge/discharge efficiency `0.95`
- Initial SOC `2.5 kWh`
- Final SOC constraint `E_T >= E_0`
- Grid charging is allowed
- EV arrival is rounded up to the next 30-minute step
- EV departure is rounded down to the previous 30-minute step

## 3. Model Formulation

The optimisation minimises:

```text
min sum_t [(pi_imp,t * g_imp,t - pi_exp,t * g_exp,t) * dt]
    + c_deg * sum_t [(p_ch,t + p_dis,t) * dt]
```

subject to:

```text
PV_t + p_dis,t + g_imp,t = L_t + p_ch,t + g_exp,t + p_ev,t
0 <= g_exp,t <= PV_t
E_(t+1) = E_t + eta_ch * p_ch,t * dt - (1 / eta_dis) * p_dis,t * dt
0 <= E_t <= E_max
0 <= p_ch,t <= P_ch,max
0 <= p_dis,t <= P_dis,max
E_T >= E_0
```

For each EV event `j`, the model also imposes:

```text
0 <= p_ev,t <= A_t * P_ev,max,t
sum_(t in W_j) p_ev,t * dt >= R_j
```

The rule-based controller follows a causal dispatch order: PV meets demand first, PV surplus charges the battery, remaining surplus is exported, and deficits are covered by the battery before grid import. A terminal-SOC reserve is enforced so the heuristic cannot finish the horizon by emptying the battery.

## 4. Computational Pipeline And Verification

The implementation was written in Python using `pandas`, `numpy`, `matplotlib`, and `scipy.optimize.linprog` with the HiGHS solver. Shared verification checks were applied to every scenario.

### Verification Summary

| Scenario | Max balance residual | SOC min (kWh) | SOC max (kWh) | Terminal SOC gap (kWh) |
| --- | ---: | ---: | ---: | ---: |
| Base-RB | {verification["Base-RB"]["max_balance_residual"]:.2e} | {verification["Base-RB"]["soc_min_kwh"]:.3f} | {verification["Base-RB"]["soc_max_kwh"]:.3f} | {verification["Base-RB"]["terminal_soc_gap_kwh"]:.3f} |
| Base-OPT | {verification["Base-OPT"]["max_balance_residual"]:.2e} | {verification["Base-OPT"]["soc_min_kwh"]:.3f} | {verification["Base-OPT"]["soc_max_kwh"]:.3f} | {verification["Base-OPT"]["terminal_soc_gap_kwh"]:.3f} |
| EV-OPT | {verification["EV-OPT"]["max_balance_residual"]:.2e} | {verification["EV-OPT"]["soc_min_kwh"]:.3f} | {verification["EV-OPT"]["soc_max_kwh"]:.3f} | {verification["EV-OPT"]["terminal_soc_gap_kwh"]:.3f} |
| EV-DEG-OPT | {verification["EV-DEG-OPT"]["max_balance_residual"]:.2e} | {verification["EV-DEG-OPT"]["soc_min_kwh"]:.3f} | {verification["EV-DEG-OPT"]["soc_max_kwh"]:.3f} | {verification["EV-DEG-OPT"]["terminal_soc_gap_kwh"]:.3f} |

All EV pre-checks were feasible after discretisation: `{ev_df["feasible"].all()}`. The worst EV delivery margin in the main EV optimisation case was `{verification["EV-OPT"]["min_event_energy_margin_kwh"]:.4f} kWh`, which confirms that every departure target was met. Unit consistency is also correct because tariff terms use `GBP/kWh`, throughput uses `kWh`, and the resulting objective is in `GBP`.

## 5. Results And Discussion

### Core Scenario Comparison

| Scenario | Net cost (GBP) | Import (kWh) | Export (kWh) | Battery throughput (kWh) | Self-sufficiency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base-RB | {core.loc["Base-RB", "net_cost_gbp"]:.2f} | {core.loc["Base-RB", "grid_import_kwh"]:.1f} | {core.loc["Base-RB", "grid_export_kwh"]:.1f} | {core.loc["Base-RB", "battery_throughput_kwh"]:.1f} | {core.loc["Base-RB", "self_sufficiency_ratio"]:.3f} |
| Base-OPT | {core.loc["Base-OPT", "net_cost_gbp"]:.2f} | {core.loc["Base-OPT", "grid_import_kwh"]:.1f} | {core.loc["Base-OPT", "grid_export_kwh"]:.1f} | {core.loc["Base-OPT", "battery_throughput_kwh"]:.1f} | {core.loc["Base-OPT", "self_sufficiency_ratio"]:.3f} |
| EV-OPT | {core.loc["EV-OPT", "net_cost_gbp"]:.2f} | {core.loc["EV-OPT", "grid_import_kwh"]:.1f} | {core.loc["EV-OPT", "grid_export_kwh"]:.1f} | {core.loc["EV-OPT", "battery_throughput_kwh"]:.1f} | {core.loc["EV-OPT", "self_sufficiency_ratio"]:.3f} |
| EV-DEG-OPT | {core.loc["EV-DEG-OPT", "net_cost_gbp"]:.2f} | {core.loc["EV-DEG-OPT", "grid_import_kwh"]:.1f} | {core.loc["EV-DEG-OPT", "grid_export_kwh"]:.1f} | {core.loc["EV-DEG-OPT", "battery_throughput_kwh"]:.1f} | {core.loc["EV-DEG-OPT", "self_sufficiency_ratio"]:.3f} |

The optimisation materially outperforms the heuristic in the base case. Compared with `Base-RB`, the `Base-OPT` schedule reduces cost by `{core.loc["Base-RB", "net_cost_gbp"] - core.loc["Base-OPT", "net_cost_gbp"]:.2f} GBP`, mainly because the LP shifts battery usage to periods with higher tariff value instead of following a purely myopic rule.

Adding the EV increases system operating cost strongly. Relative to `Base-OPT`, the `EV-OPT` case raises net cost by `{core.loc["EV-OPT", "net_cost_gbp"] - core.loc["Base-OPT", "net_cost_gbp"]:.2f} GBP` and grid import by `{core.loc["EV-OPT", "grid_import_kwh"] - core.loc["Base-OPT", "grid_import_kwh"]:.1f} kWh`. This confirms that EV charging is a major new load and competes with the home battery for low-cost energy.

Pricing degradation changes the dispatch behaviour again. In the headline `EV-DEG-OPT` case with `c_deg = {best_deg["degradation_cost_rate_gbp_per_kwh"]:.2f} GBP/kWh`, battery throughput falls by `{core.loc["EV-OPT", "battery_throughput_kwh"] - core.loc["EV-DEG-OPT", "battery_throughput_kwh"]:.1f} kWh` relative to `EV-OPT`, while net cost increases by `{core.loc["EV-DEG-OPT", "net_cost_gbp"] - core.loc["EV-OPT", "net_cost_gbp"]:.2f} GBP`. The system therefore uses the battery more selectively and relies more on direct grid import when cycling is explicitly penalised.

### Degradation Sensitivity

| `c_deg` (GBP/kWh) | Net cost (GBP) | Throughput (kWh) | Degradation cost (GBP) |
| ---: | ---: | ---: | ---: |
| {deg.iloc[0]["degradation_cost_rate_gbp_per_kwh"]:.2f} | {deg.iloc[0]["net_cost_gbp"]:.2f} | {deg.iloc[0]["battery_throughput_kwh"]:.1f} | {deg.iloc[0]["degradation_cost_gbp"]:.2f} |
| {deg.iloc[1]["degradation_cost_rate_gbp_per_kwh"]:.2f} | {deg.iloc[1]["net_cost_gbp"]:.2f} | {deg.iloc[1]["battery_throughput_kwh"]:.1f} | {deg.iloc[1]["degradation_cost_gbp"]:.2f} |
| {deg.iloc[2]["degradation_cost_rate_gbp_per_kwh"]:.2f} | {deg.iloc[2]["net_cost_gbp"]:.2f} | {deg.iloc[2]["battery_throughput_kwh"]:.1f} | {deg.iloc[2]["degradation_cost_gbp"]:.2f} |
| {deg.iloc[3]["degradation_cost_rate_gbp_per_kwh"]:.2f} | {deg.iloc[3]["net_cost_gbp"]:.2f} | {deg.iloc[3]["battery_throughput_kwh"]:.1f} | {deg.iloc[3]["degradation_cost_gbp"]:.2f} |

Battery throughput decreases monotonically as the degradation penalty rises, which is the expected sanity-check trend. This supports the physical interpretation that battery usage should disappear first in low-value arbitrage periods and remain only where it still produces enough operating benefit.

### Figures

![Cost comparison](caseA_outputs/cost_comparison.png)

![SOC comparison](caseA_outputs/soc_comparison.png)

![Dispatch window](caseA_outputs/dispatch_ev_opt.png)

![Degradation sensitivity](caseA_outputs/degradation_sensitivity.png)

![EV delivery](caseA_outputs/ev_delivery.png)

## 6. Conclusion

Three main conclusions follow from the results. First, optimisation is clearly better than the rule-based baseline because it schedules battery use against time-varying tariffs rather than just reacting to local surplus or deficit. Second, EV charging materially increases cost and grid dependence, which makes flexible scheduling valuable. Third, once battery degradation is priced, the best dispatch becomes more conservative: cycling drops, direct import rises, and the battery is reserved for periods with stronger economic value.

The main limitation is the perfect-foresight assumption in the LP, which gives a lower bound rather than a real-time operating strategy. Future work could add forecast errors, battery charge/discharge exclusivity binaries, EV vehicle-to-home operation, or seasonal comparisons using the optional winter dataset.

## 7. AI Usage Statement

AI tools were used to support the coding, drafting, and structuring of this coursework. All modelling assumptions, equations, verification checks, implementation outputs, and final interpretations were reviewed against the coursework brief, lecture material, and generated numerical results before inclusion in the final submission.
"""

    (ROOT / "caseA_coursework_report.md").write_text(report)


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    home = load_home_data()
    ev_df, events, availability_max = discretise_ev_events(home)
    if not ev_df["feasible"].all():
        raise RuntimeError("At least one EV event is infeasible after discretisation.")

    # Greedy EV charging profile for the heuristic baseline: charge immediately on arrival.
    ev_rb = np.zeros(len(home))
    for event in events:
        remaining = event.required_energy_kwh
        for t in range(event.start_idx, event.end_idx):
            if remaining <= 1e-9:
                break
            power = min(event.max_charge_power_kw, remaining / DT_HOURS)
            ev_rb[t] += power
            remaining -= power * DT_HOURS
        if remaining > 1e-6:
            raise RuntimeError(f"Greedy EV charging failed for event {event.event_id}")

    dispatches: dict[str, dict] = {}
    verification: dict[str, dict] = {}
    rows = []

    scenarios = [
        ("Base-RB", solve_rule_based(home, None), None, 0.0),
        ("Base-OPT", solve_optimal_dispatch(home, None, None, 0.0), None, 0.0),
        ("EV-RB", solve_rule_based(home, ev_rb), events, 0.0),
        ("EV-OPT", solve_optimal_dispatch(home, events, availability_max, 0.0), events, 0.0),
    ]

    for name, dispatch, ev_events, c_deg in scenarios:
        dispatches[name] = dispatch
        verification[name] = verify_dispatch(home, dispatch, ev_events)
        metrics = calculate_metrics(home, dispatch, c_deg)
        metrics["scenario"] = name
        metrics["degradation_cost_rate_gbp_per_kwh"] = c_deg
        rows.append(metrics)

    for c_deg in DEG_CASES:
        name = f"EV-DEG-{c_deg:.2f}"
        dispatch = solve_optimal_dispatch(home, events, availability_max, c_deg)
        dispatches[name] = dispatch
        verification[name] = verify_dispatch(home, dispatch, events)
        metrics = calculate_metrics(home, dispatch, c_deg)
        metrics["scenario"] = name
        metrics["degradation_cost_rate_gbp_per_kwh"] = c_deg
        rows.append(metrics)

    dispatches["EV-DEG-OPT"] = dispatches["EV-DEG-0.05"]
    verification["EV-DEG-OPT"] = verification["EV-DEG-0.05"]
    alias_metrics = calculate_metrics(home, dispatches["EV-DEG-OPT"], 0.05)
    alias_metrics["scenario"] = "EV-DEG-OPT"
    alias_metrics["degradation_cost_rate_gbp_per_kwh"] = 0.05
    rows.append(alias_metrics)

    summary = pd.DataFrame(rows)
    ev_summary = build_ev_summary(events, dispatches["EV-OPT"])

    summary.to_csv(OUTPUT_DIR / "scenario_summary.csv", index=False)
    ev_summary.to_csv(OUTPUT_DIR / "ev_event_summary.csv", index=False)
    (OUTPUT_DIR / "verification_summary.json").write_text(json.dumps(verification, indent=2))

    plot_cost_comparison(summary)
    plot_soc(home, dispatches)
    plot_dispatch_window(home, dispatches["EV-OPT"], "EV-OPT Dispatch (10-12 July)", "dispatch_ev_opt.png")
    plot_dispatch_window(home, dispatches["EV-DEG-0.10"], "EV-DEG-0.10 Dispatch (10-12 July)", "dispatch_ev_deg_010.png")
    plot_deg_sensitivity(summary)
    plot_ev_delivery(ev_summary)
    write_report(home, summary, verification, ev_df)


if __name__ == "__main__":
    main()
