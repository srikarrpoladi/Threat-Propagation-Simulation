"""
Threat Propagation Simulation (TPS)
----------------------------------
A distinctive, portfolio-grade project for cyber analytics & visualization.

What it does
- Builds a heterogeneous enterprise graph (IT, OT, Identity) with weighted edges
- Implements a propagation-net–inspired risk update rule
- Runs a discrete-event simulation of multi-step attacks
- Compares Baseline vs Zero Trust (segmentation + stronger IAM + faster detection/containment)
- Produces clear visuals: network heatmaps, cascade curves, technique mix, layer-to-layer flows

Notes
- Self-contained; no external data required.
- Uses matplotlib only (no seaborn).
"""

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict
import heapq
import os

# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
random.seed(42)
np.random.seed(42)

CONFIG = {
    "n_nodes_total": 90,  # ~90 nodes for legible layout
    "layer_split": {"IT": 55, "OT": 20, "ID": 15},
    "p_edge_within": {"IT": 0.08, "OT": 0.10, "ID": 0.10},
    "p_edge_between": {
        ("IT", "OT"): 0.02,
        ("IT", "ID"): 0.05,
        ("OT", "ID"): 0.03
    },
    "node_value_scale": (1.0, 5.0),
    "vuln_score_scale": (0.1, 0.9),
    "techniques": [
        ("T1059", "Command & Scripting", 0.12, 0.6, 1.0),
        ("T1021", "Remote Services", 0.10, 0.5, 1.2),
        ("T1078", "Valid Accounts", 0.08, 0.4, 1.3),
        ("T1203", "Exploitation", 0.07, 0.5, 1.5),
        ("T1110", "Credential Stuffing", 0.09, 0.7, 1.1),
        ("T1569", "Service Execution", 0.06, 0.6, 1.0),
    ],
    "sim": {
        "t_max": 72.0,
        "initial_compromises": 3,
        "base_detection_rate": 0.015,
        "containment_delay_mean": 6.0,
        "containment_delay_std": 2.0,
        "propagation_cooldown": 0.5,
    },
    "zero_trust": {
        "enabled": True,
        "microsegmentation": True,
        "between_edge_multiplier": 0.35,
        "within_edge_multiplier": 0.8,
        "mfa_effect_on_valid_accounts": 0.35,
        "improved_detection_rate": 0.045,
        "detection_to_containment_ratio": 0.85,
    },
    "n_scenarios": 2,
}

OUTPUT_DIR = os.environ.get("TPS_OUT", "./tps_outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------
@dataclass
class Technique:
    tid: str
    name: str
    base_prob: float
    detectability: float
    lateral_weight: float


@dataclass
class NodeState:
    layer: str
    value: float
    vuln: float
    compromised: bool = False
    compromise_time: Optional[float] = None
    detected: bool = False
    detection_time: Optional[float] = None
    contained: bool = False
    containment_time: Optional[float] = None


@dataclass(order=True)
class Event:
    time: float
    priority: int
    event_type: str = field(compare=False)
    src: Optional[int] = field(default=None, compare=False)
    dst: Optional[int] = field(default=None, compare=False)
    technique: Optional[str] = field(default=None, compare=False)


# ---------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------
def build_hetero_graph(cfg=CONFIG) -> Tuple[nx.Graph, Dict[int, NodeState]]:
    n_total = cfg["n_nodes_total"]
    splits = cfg["layer_split"]
    layers = []
    for layer, count in splits.items():
        layers.extend([layer] * count)
    if len(layers) != n_total:
        delta = n_total - len(layers)
        last = list(splits.keys())[-1]
        layers.extend([last] * delta)

    G = nx.Graph()
    node_states: Dict[int, NodeState] = {}
    for i, layer in enumerate(layers):
        G.add_node(i, layer=layer)
        node_states[i] = NodeState(
            layer=layer,
            value=float(np.random.uniform(*cfg["node_value_scale"])),
            vuln=float(np.random.uniform(*cfg["vuln_score_scale"])),
        )

    def add_edge_with_weight(u, v, w_base):
        if u == v or G.has_edge(u, v):
            return
        w = w_base * float(np.random.uniform(0.7, 1.3))
        G.add_edge(u, v, weight=w)

    for layer, p in cfg["p_edge_within"].items():
        nodes = [n for n, d in G.nodes(data=True) if d["layer"] == layer]
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                if np.random.rand() < p:
                    add_edge_with_weight(nodes[i], nodes[j], w_base=1.0)

    for (l1, l2), p in cfg["p_edge_between"].items():
        nodes1 = [n for n, d in G.nodes(data=True) if d["layer"] == l1]
        nodes2 = [n for n, d in G.nodes(data=True) if d["layer"] == l2]
        for u in nodes1:
            for v in nodes2:
                if np.random.rand() < p:
                    add_edge_with_weight(u, v, w_base=0.8)

    return G, node_states


# ---------------------------------------------------------------------
# Propagation-net style spread & detection functions
# ---------------------------------------------------------------------
def compute_spread_probability(src_state: NodeState, dst_state: NodeState, edge_w: float,
                               tech: Technique, scenario: str, cfg=CONFIG) -> float:
    """
    Probability of compromise spread along an edge for a selected technique.
    Inspired by propagation nets: influence from neighbors + asset "attractor" factors.
    """
    base = src_state.vuln * tech.base_prob * tech.lateral_weight

    attractor = 0.5 * dst_state.vuln + 0.1 * (dst_state.value / max(1.0, cfg["node_value_scale"][1]))

    same_layer = 1.15 if src_state.layer == dst_state.layer else 1.0

    p = base * attractor * same_layer * edge_w

    if scenario == "ZeroTrust":
        if src_state.layer != dst_state.layer:
            p *= cfg["zero_trust"]["between_edge_multiplier"]
        else:
            p *= cfg["zero_trust"]["within_edge_multiplier"]
        if tech.tid == "T1078":
            p *= cfg["zero_trust"]["mfa_effect_on_valid_accounts"]

    return max(0.0, min(0.95, p))


def detection_hazard(tech: Technique, scenario: str, cfg=CONFIG) -> float:
    base = cfg["sim"]["base_detection_rate"]
    if scenario == "ZeroTrust":
        base = cfg["zero_trust"]["improved_detection_rate"]
    return base * (0.5 + tech.detectability)


def sample_containment_delay(scenario: str, cfg=CONFIG) -> float:
    mu, sigma = cfg["sim"]["containment_delay_mean"], cfg["sim"]["containment_delay_std"]
    if scenario == "ZeroTrust":
        ratio = cfg["zero_trust"]["detection_to_containment_ratio"]
        mu = max(1.0, mu * ratio)
        sigma = max(0.5, sigma * ratio)
    delay = np.random.normal(mu, sigma)
    return max(0.5, float(delay))


# ---------------------------------------------------------------------
# Discrete-event simulation
# ---------------------------------------------------------------------
def run_simulation(G: nx.Graph, node_states: Dict[int, NodeState], techniques: List[Technique],
                   scenario: str, cfg=CONFIG) -> Dict:
    tmax = cfg["sim"]["t_max"]
    cooldown = cfg["sim"]["propagation_cooldown"]

    q: List[Event] = []

    initial = random.sample(list(G.nodes()), cfg["sim"]["initial_compromises"])
    for n in initial:
        node_states[n].compromised = True
        node_states[n].compromise_time = 0.0
        heapq.heappush(q, Event(0.01, 0, "attempt_spread", src=n))

    spread_edges = []
    used_techs = []
    compromised_order = [n for n in initial]

    while q:
        ev = heapq.heappop(q)
        time = ev.time
        if time > tmax:
            break

        if ev.event_type == "attempt_spread":
            src = ev.src
            if src is None or node_states[src].contained:
                continue

            tech = random.choice(techniques)

            if node_states[src].compromised and not node_states[src].detected:
                hazard = detection_hazard(tech, scenario)
                dt = np.random.exponential(1.0 / max(1e-6, hazard))
                heapq.heappush(q, Event(time + dt, 1, "detect", src=src, technique=tech.tid))

            for dst in G.neighbors(src):
                if node_states[dst].compromised or node_states[dst].contained:
                    continue
                edge_w = G[src][dst].get("weight", 1.0)
                p = compute_spread_probability(node_states[src], node_states[dst], edge_w, tech, scenario, cfg)
                if np.random.rand() < p:
                    heapq.heappush(q, Event(time + np.random.uniform(0.1, 1.0), 0,
                                            "compromise", src=src, dst=dst, technique=tech.tid))

            if time + cooldown <= tmax:
                heapq.heappush(q, Event(time + cooldown, 2, "attempt_spread", src=src))

        elif ev.event_type == "compromise":
            dst = ev.dst
            if dst is None or node_states[dst].compromised or node_states[dst].contained:
                continue
            node_states[dst].compromised = True
            node_states[dst].compromise_time = time
            spread_edges.append((ev.src, dst, time, ev.technique))
            used_techs.append(ev.technique)
            compromised_order.append(dst)

            heapq.heappush(q, Event(time + 0.05, 0, "attempt_spread", src=dst))

            tech = random.choice(techniques)
            hazard = detection_hazard(tech, scenario)
            dt = np.random.exponential(1.0 / max(1e-6, hazard))
            heapq.heappush(q, Event(time + dt, 1, "detect", src=dst, technique=tech.tid))

        elif ev.event_type == "detect":
            src = ev.src
            if src is None:
                continue
            if node_states[src].compromised and (not node_states[src].detected):
                node_states[src].detected = True
                node_states[src].detection_time = time
                delay = sample_containment_delay(scenario, cfg)
                heapq.heappush(q, Event(time + delay, 1, "contain", src=src))

        elif ev.event_type == "contain":
            src = ev.src
            if src is None:
                continue
            if node_states[src].compromised and (not node_states[src].contained):
                node_states[src].contained = True
                node_states[src].containment_time = time

    compromised = [n for n, s in node_states.items() if s.compromised]
    detected = [n for n, s in node_states.items() if s.detected]
    contained = [n for n, s in node_states.items() if s.contained]

    times = [s.compromise_time for s in node_states.values() if s.compromise_time is not None]
    times_sorted = sorted(times)
    cascade_ts = []
    for t in np.linspace(0, tmax, 200):
        c = sum(1 for x in times_sorted if x <= t)
        cascade_ts.append((t, c))

    new_spreads = len(spread_edges)
    R_like = new_spreads / max(1, len(compromised) - CONFIG["sim"]["initial_compromises"])

    dwell = []
    for n, s in node_states.items():
        if s.compromised and s.detected:
            dwell.append((s.detection_time - s.compromise_time))
    avg_dwell = float(np.mean(dwell)) if dwell else np.nan

    impact = sum(node_states[n].value for n in compromised)

    stats = {
        "scenario": scenario,
        "n_compromised": len(compromised),
        "n_detected": len(detected),
        "n_contained": len(contained),
        "R_like": R_like,
        "avg_dwell_hours": avg_dwell,
        "business_impact": impact,
        "spread_edges": spread_edges,
        "cascade_curve": cascade_ts,
        "used_techs": used_techs,
        "compromised_order": compromised_order
    }
    return stats


# ---------------------------------------------------------------------
# Visualizations
# ---------------------------------------------------------------------
def layout_by_layer(G: nx.Graph) -> Dict[int, Tuple[float, float]]:
    """Deterministic placement: layers on parallel bands for readability."""
    pos = {}
    layers = {"IT": 0, "ID": 1, "OT": 2}
    for n, d in G.nodes(data=True):
        layer = d["layer"]
        x = np.random.uniform(0.0, 1.0)
        y = layers.get(layer, 0) + np.random.uniform(-0.12, 0.12)
        pos[n] = (x, y)
    return pos


def plot_network_heatmap(G, node_states, title, fname):
    plt.figure(figsize=(10, 6))
    pos = layout_by_layer(G)

    comp_times = []
    for n in G.nodes():
        s = node_states[n]
        ct = s.compromise_time if s.compromise_time is not None else np.nan
        comp_times.append(ct)
    times = np.array([t if t is not None else np.nan for t in comp_times])
    max_t = np.nanmax(times) if not np.isnan(times).all() else 1.0
    colors = []
    for t in times:
        if np.isnan(t):
            colors.append(0.0)
        else:
            colors.append(1.0 - (t / max_t if max_t > 0 else 0.0))

    nx.draw_networkx_edges(G, pos, alpha=0.3)
    nodes = nx.draw_networkx_nodes(G, pos, node_size=60, node_color=colors, cmap="viridis")

    for y in [0.5, 1.5]:
        plt.axhline(y=y, linestyle="--", linewidth=1)

    plt.title(title)
    cbar = plt.colorbar(nodes)
    cbar.set_label("Earlier compromise  ⟵  Color scale  ⟶  Later/Not compromised")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(fname, dpi=180)
    plt.close()


def plot_cascade_curve(stats_list, fname):
    plt.figure(figsize=(8, 5))
    for stats in stats_list:
        ts = [t for t, c in stats["cascade_curve"]]
        cs = [c for t, c in stats["cascade_curve"]]
        plt.plot(ts, cs, label=stats["scenario"])
    plt.xlabel("Time (hours)")
    plt.ylabel("Compromised nodes (cumulative)")
    plt.title("Cascade Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fname, dpi=180)
    plt.close()


def plot_sankey_from_spread(G: nx.Graph, stats: Dict, fname: str):
    """
    Simple, clear “Sankey-like” depiction of layer-to-layer spread counts using a bipartite layout.
    """
    layer_counts = defaultdict(float)
    for src, dst, t, tech in stats["spread_edges"]:
        layer_counts[(G.nodes[src]["layer"], G.nodes[dst]["layer"])] += 1.0

    left_labels = sorted(list(set([k[0] for k in layer_counts.keys()])))
    right_labels = sorted(list(set([k[1] for k in layer_counts.keys()])))

    left_positions = {lab: (0.1, 0.8 - i * 0.3) for i, lab in enumerate(left_labels)}
    right_positions = {lab: (0.9, 0.8 - i * 0.3) for i, lab in enumerate(right_labels)}

    plt.figure(figsize=(8, 5))
    for lab, (x, y) in left_positions.items():
        plt.text(x, y, lab, ha='center', va='center', bbox=dict(boxstyle="round", alpha=0.2))
    for lab, (x, y) in right_positions.items():
        plt.text(x, y, lab, ha='center', va='center', bbox=dict(boxstyle="round", alpha=0.2))
    for (ls, ld), v in layer_counts.items():
        x0, y0 = left_positions[ls]
        x1, y1 = right_positions[ld]
        lw = 0.5 + 2.0 * math.log2(1 + v)
        plt.plot([x0, x1], [y0, y1], linewidth=lw, alpha=0.5)
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        plt.text(mx, my, str(int(v)), ha='center', va='center')
    plt.title(f"Layer-to-Layer Propagation (Scenario: {stats['scenario']})")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(fname, dpi=180)
    plt.close()


def plot_technique_usage(stats_list, fname):
    techs = sorted(list({t for s in stats_list for t in s["used_techs"]}))
    counts = {s["scenario"]: {t: 0 for t in techs} for s in stats_list}
    for s in stats_list:
        for t in s["used_techs"]:
            counts[s["scenario"]][t] += 1
    scenarios = [s["scenario"] for s in stats_list]
    idx = np.arange(len(scenarios))
    bottoms = np.zeros(len(scenarios))
    plt.figure(figsize=(9, 5))
    for t in techs:
        vals = np.array([counts[sc][t] for sc in scenarios])
        plt.bar(idx, vals, bottom=bottoms, label=t)
        bottoms += vals
    plt.xticks(idx, scenarios)
    plt.ylabel("Technique uses (count)")
    plt.title("Technique Usage by Scenario")
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(fname, dpi=180)
    plt.close()


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def build_techniques(cfg=CONFIG) -> List[Technique]:
    return [Technique(*row) for row in cfg["techniques"]]


def clone_state(state: Dict[int, NodeState]) -> Dict[int, NodeState]:
    new = {}
    for k, v in state.items():
        new[k] = NodeState(**{f: getattr(v, f) for f in v.__dict__.keys()})
    return new


def save_report_and_assets(stats_results, G, baseline_states, zt_states=None, out_dir=OUTPUT_DIR):
    df_stats = pd.DataFrame([{
        "Scenario": s["scenario"],
        "Compromised": s["n_compromised"],
        "Detected": s["n_detected"],
        "Contained": s["n_contained"],
        "R_like": round(s["R_like"], 3),
        "Avg_Dwell_hrs": round(s["avg_dwell_hours"], 2) if not math.isnan(s["avg_dwell_hours"]) else None,
        "Business_Impact": round(s["business_impact"], 2)
    } for s in stats_results])

    csv_path = os.path.join(out_dir, "tps_summary.csv")
    df_stats.to_csv(csv_path, index=False)

    plot_network_heatmap(G, baseline_states, "Threat Propagation — Baseline",
                         os.path.join(out_dir, "network_baseline.png"))
    if zt_states is not None:
        plot_network_heatmap(G, zt_states, "Threat Propagation — Zero Trust",
                             os.path.join(out_dir, "network_zt.png"))

    plot_cascade_curve(stats_results, os.path.join(out_dir, "cascade.png"))
    plot_technique_usage(stats_results, os.path.join(out_dir, "technique_usage.png"))

    base_stats = [s for s in stats_results if s["scenario"] == "Baseline"][0]
    plot_sankey_from_spread(G, base_stats, os.path.join(out_dir, "sankey_baseline.png"))
    if zt_states is not None:
        zt_stats = [s for s in stats_results if s["scenario"] == "ZeroTrust"][0]
        plot_sankey_from_spread(G, zt_stats, os.path.join(out_dir, "sankey_zt.png"))

    report_md = f"""# Threat Propagation Simulation — Quick Report

**Graph size:** {CONFIG["n_nodes_total"]} nodes across layers IT/OT/ID  
**Simulation horizon:** {CONFIG["sim"]["t_max"]} hours  
**Seeds:** {CONFIG["sim"]["initial_compromises"]}

## Scenario KPIs
{df_stats.to_markdown(index=False)}

## Outputs
- Network (Baseline): {os.path.join(out_dir, "network_baseline.png")}
- Network (Zero Trust): {os.path.join(out_dir, "network_zt.png")}
- Cascade Curves: {os.path.join(out_dir, "cascade.png")}
- Technique Usage: {os.path.join(out_dir, "technique_usage.png")}
- Layer Flow (Baseline): {os.path.join(out_dir, "sankey_baseline.png")}
- Layer Flow (Zero Trust): {os.path.join(out_dir, "sankey_zt.png") if zt_states is not None else "N/A"}

## Files
- KPI CSV: {csv_path}

**Notes:**  
Risk propagation uses a propagation-net–inspired mapping driven by neighbor influence, 
vulnerability, value, layer symmetry, and edge conductance. Attack progression is simulated 
as a discrete-event process with detection and containment queues. Zero Trust scenario reduces 
cross-segment conductance, strengthens authentication for Valid Accounts, and improves 
detection/containment.
"""
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(report_md)

    return df_stats, csv_path


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
if __name__ == "__main__":
    G, base_states = build_hetero_graph(CONFIG)
    techs = build_techniques(CONFIG)

    stats_results = []

    baseline_states = clone_state(base_states)
    stats_base = run_simulation(G, baseline_states, techs, scenario="Baseline", cfg=CONFIG)
    stats_results.append(stats_base)

    zt_states = None
    if CONFIG["zero_trust"]["enabled"]:
        zt_states = clone_state(base_states)
        stats_zt = run_simulation(G, zt_states, techs, scenario="ZeroTrust", cfg=CONFIG)
        stats_results.append(stats_zt)

    df_stats, csv_path = save_report_and_assets(stats_results, G, baseline_states, zt_states, out_dir=OUTPUT_DIR)

    try:
        from tabulate import tabulate

        print(tabulate(df_stats, headers='keys', tablefmt='psql', showindex=False))
    except Exception:
        print(df_stats.to_string(index=False))

    print(f"\nArtifacts saved to: {OUTPUT_DIR}")
    print(f"Summary CSV: {csv_path}")
