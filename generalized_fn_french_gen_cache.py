"""
Prisoner's Dilemma in French: https://fr.wikipedia.org/wiki/Dilemme_du_prisonnier
"""
import os
import asyncio
import random
import math
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import imageio.v2 as imageio  # Fix deprecation warning
import pickle

import community as community_louvain  # pip install python-louvain
import networkx.algorithms.assortativity as assortativity
from matplotlib.patches import Patch
import openai

openai.api_key = '' 
# ======================
# CONFIGURATION SECTION
# ======================
CONFIG = {
    "actions": {
        "cooperate": "coopérer",
        "defect": "trahir",
    },
    # You can freely change/add strategies here and everything else updates automatically
    "strategies": {
        "cooperative": [
            "Toujours coopérer avec ses voisins.",
            "Être généreux sauf en cas de trahison.",
            "Utiliser la stratégie Donnant-Donnant : coopérer en premier, puis imiter le dernier coup de l’adversaire.",
            "Utiliser Donnant-Donnant avec pardon : copier le dernier coup de l’adversaire, mais pardonner occasionnellement."
        ],
        "neutral": [
            "Être prudent et sceptique.",
            "Essayer de coopérer la plupart du temps.",
            "Utiliser la stratégie Gagner-Rester, Perdre-Changer : répéter la dernière action si elle a porté ses fruits ; sinon, changer.",
            "Utiliser la stratégie Pavlov : commencer par coopérer. Si les deux joueurs ont fait le même choix au tour précédent (coopérer/coopérer ou trahir/trahir), répéter l’action précédente. Si les choix ont différé (coopérer/trahir ou trahir/coopérer), changer d’action."
        ],
        "defective": [
            "Toujours trahir, quoi qu’il arrive.",
            "Trahir en cas de doute ou de confusion.",
            "Utiliser la stratégie du Grim Trigger : coopérer jusqu’à ce que l’adversaire trahisse, puis toujours trahir."

        ],
    },

    "strategy_proportions" : {

    "Toujours trahir, quoi qu’il arrive.": 0.1,
    "Trahir en cas de doute ou de confusion.": 0.1,
    "Utiliser la stratégie du Grim Trigger : coopérer jusqu’à ce que l’adversaire trahisse, puis toujours trahir.": 0.1,
    "Être prudent et sceptique.": 0.1,
    "Essayer de coopérer la plupart du temps.": 0.1,
    "Toujours coopérer avec ses voisins.":0.1,
    "Être généreux sauf en cas de trahison.":0.1,
    "Utiliser la stratégie Donnant-Donnant : coopérer en premier, puis imiter le dernier coup de l’adversaire.":0.1,
    "Utiliser Donnant-Donnant avec pardon : copier le dernier coup de l’adversaire, mais pardonner occasionnellement.":0.1,
    "Utiliser la stratégie Gagner-Rester, Perdre-Changer : répéter la dernière action si elle a porté ses fruits ; sinon, changer.": 0.05,
    "Utiliser la stratégie Pavlov : commencer par coopérer. Si les deux joueurs ont fait le même choix au tour précédent (coopérer/coopérer ou trahir/trahir), répéter l’action précédente. Si les choix ont différé (coopérer/trahir ou trahir/coopérer), changer d’action.": 0.05,
    
}
}

# ======================
# GLOBALS / CONSTANTS
# ======================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Simulation parameters (edit freely)
NUM_AGENTS = 50 #10
GENERATIONS = 100 #5
MUTATION_RATE = 0.02
USE_CACHE_FILE = False
CACHE_FILE = "prompt_cache_new.pkl"
MEMORY_LENGTH = None  # None = unlimited memory
TEMPERATURE = 0.0
NUM_REPEATS = 5

# Output directory
memory_label = f"mem_{MEMORY_LENGTH if MEMORY_LENGTH else 'all'}"
OUTPUT_ROOT = f"outputs/gen_cache_french_agents_{NUM_AGENTS}_gen_{GENERATIONS}_mut_{MUTATION_RATE}_{memory_label}"
os.makedirs(OUTPUT_ROOT, exist_ok=True)


# ======================
# HELPERS
# ======================

def normalize_prompt(prompt: str) -> str:
    return prompt.strip().lower()


def make_color_ramp(cmap, count):
    return [cmap(i) for i in np.linspace(0.4, 0.9, count)]


def generate_prompt_color_map(config):
    """Map normalized strategy prompts -> RGBA color, grouped by type."""
    mapping = {}
    groups_and_cmaps = [
        ("defective", cm.Blues),
        ("neutral", cm.YlOrBr),
        ("cooperative", cm.Greens),
        # add more groups here with different cmaps if needed
    ]
    for group, cmap in groups_and_cmaps:
        prompts = config["strategies"].get(group, [])
        colors = make_color_ramp(cmap, len(prompts))
        mapping.update({normalize_prompt(p): c for p, c in zip(prompts, colors)})
    return mapping


PROMPT_COLOR_MAP = generate_prompt_color_map(CONFIG)

# Strategy group lookup sets
COOP_SET = set(map(normalize_prompt, CONFIG["strategies"]["cooperative"]))
DEFECT_SET = set(map(normalize_prompt, CONFIG["strategies"]["defective"]))
NEUTRAL_SET = set(map(normalize_prompt, CONFIG["strategies"]["neutral"]))

# Combined strategy list for initialization/mutation
ALL_STRATEGIES = (
    CONFIG["strategies"]["cooperative"]
    + CONFIG["strategies"]["neutral"]
    + CONFIG["strategies"]["defective"]
)

# Action tokens
ACT_C = CONFIG["actions"]["cooperate"]
ACT_D = CONFIG["actions"]["defect"]

# Payoff matrix driven by config tokens
PD_PAYOFFS = {
    (ACT_C, ACT_C): (3, 3),
    (ACT_C, ACT_D): (0, 5),
    (ACT_D, ACT_C): (5, 0),
    (ACT_D, ACT_D): (1, 1),
}

llm_logs = []

# ======================
# GRAPH METRICS
# ======================

def get_community_modularity(G, agents):
    partition = community_louvain.best_partition(G)
    # mark nodes as cooperative strategy (1) or not (0) based on config groups
    strat_labels = {
        n: 1 if normalize_prompt(agents[n].prompt) in COOP_SET else 0 for n in G.nodes
    }
    modularity = community_louvain.modularity(partition, G, weight=None)
    return modularity


def get_graph_metrics(G, agents):
    clustering = nx.average_clustering(G)
    assort = assortativity.numeric_assortativity_coefficient(G, "strategy_id")
    degree_assort = nx.degree_assortativity_coefficient(G)

    return {
        "clustering_coeff": clustering,
        "strategy_assortativity": assort,
        "degree_assortativity": degree_assort,
    }


# ======================
# AGENT
# ======================
class Agent:
    def __init__(self, id, prompt):
        self.id = id
        self.prompt = prompt
        self.fitness = 0
        self.memory = {}  # {partner_id: [(my_move, partner_move), ...]}
        self.last_action = None

    async def decide_async(self, partner_id, partner_prompt, generation, run_id, prompt_cache):
        key = tuple(sorted([self.prompt, partner_prompt]))

        history = self.memory.get(partner_id, [])
        recent_history = history[-MEMORY_LENGTH:] if MEMORY_LENGTH else history

        memory_str = (
    "\n".join([f"Manche {i+1} : Vous : {my}, Partenaire : {partner}" for i, (my, partner) in enumerate(recent_history)])
    if recent_history else "Aucune interaction précédente avec ce partenaire."
)

        input_prompt = (
            f"Votre stratégie : {self.prompt}\n"
            f"Stratégie du partenaire : {partner_prompt}\n"
            f"Historique des interactions avec ce partenaire :\n{memory_str}\n"
            "Maintenant, choisissez-vous de coopérer ou de trahir ? Répondez uniquement par 'coopérer' ou 'trahir'."
        )

        # Cached response?
        if key in prompt_cache:
            response = prompt_cache[key][0 if self.prompt == key[0] else 1]
            output = response
        else:
            try:
                response_obj = openai.chat.completions.create(
                    model="gpt-4o",
                    messages=[
                        {"role": "system", "content": "Vous êtes un agent qui joue au dilemme du prisonnier."},
                        {"role": "user", "content": input_prompt}
                    ],
                    temperature=TEMPERATURE,
                    max_tokens=100,
                )
                output = response_obj.choices[0].message.content.strip().upper()
                if output not in [ACT_C, ACT_D]:
                    output = random.choice([ACT_C, ACT_D])
            except Exception as e:
                print(f"[LLM error for agent {self.id}]: {e}")
                output = random.choice([ACT_C, ACT_D])

            mirror = ACT_D if output == ACT_C else ACT_C
            prompt_cache[key] = (output, mirror)

        self.last_action = output

        # Log interaction
        llm_logs.append(
            {
                "generation": generation,
                'run_id': run_id,
                "agent_id": self.id,
                "partner_id": partner_id,
                "strategy": self.prompt,
                "partner_strategy": partner_prompt,
                "input_prompt": input_prompt,
                "response": output,
            }
        )

        return output

    def mutate_prompt(self):
        return random.choice(ALL_STRATEGIES)


# ======================
# NETWORK GENERATOR
# ======================

def create_network(n, topology):
    if topology == "small_world":
        return nx.watts_strogatz_graph(n, k=4, p=0.2, seed=SEED)
    elif topology == "scale_free":
        return nx.barabasi_albert_graph(n, 2, seed=SEED)
    elif topology == "random":
        return nx.erdos_renyi_graph(n, 0.1, seed=SEED)
    elif topology == "lattice":
        side = int(n ** 0.5)
        G = nx.grid_2d_graph(side, side)
        return nx.convert_node_labels_to_integers(G)
    elif topology == "complete":
        return nx.complete_graph(n)
    elif topology == "star":
        return nx.star_graph(n - 1)
    elif topology == "tree":
        return nx.balanced_tree(r=2, h=int(np.log2(n)))
    elif topology == "ring":
        return nx.cycle_graph(n)
    elif topology == "modular":
        sizes = [n // 3] * 3
        probs = [[0.8 if i == j else 0.05 for j in range(3)] for i in range(3)]
        return nx.stochastic_block_model(sizes, probs, seed=SEED)
    else:
        raise ValueError(f"Unknown topology: {topology}")


# ======================
# INITIALIZATION / EVOLUTION
# ======================


def initialize_agents(G, strategy_distribution=None):
    """
    Initializes agents on the graph G.

    Parameters:
    - G: NetworkX graph
    - strategy_distribution: Optional dictionary mapping strategy string → fraction (0.0–1.0)
      e.g. {
          "Always defect, no matter what.": 0.3,
          "Use Tit for Tat: cooperate first, then mimic the partner’s last move.": 0.7
      }

    If not specified, assigns strategies uniformly at random.
    """

    default_prompts = ALL_STRATEGIES

    nodes = list(G.nodes)
    num_agents = len(nodes)
    agents = {}

    if strategy_distribution:
        # Normalize fractions to ensure sum ≤ 1
        total = sum(strategy_distribution.values())
        if not (0.99 <= total <= 1.01):
            raise ValueError("Strategy distribution fractions must sum to 1.0")

        strategy_counts = {
            strategy: int(frac * num_agents) for strategy, frac in strategy_distribution.items()
        }

        # Fill remaining agents (due to rounding errors) randomly from remaining pool
        assigned = sum(strategy_counts.values())
        remainder = num_agents - assigned

        all_strategies = list(strategy_distribution.keys())
        for _ in range(remainder):
            chosen = random.choice(all_strategies)
            strategy_counts[chosen] += 1

        # Assign strategies
        all_assignments = []
        for strat, count in strategy_counts.items():
            all_assignments.extend([strat] * count)
        random.shuffle(all_assignments)
    else:
        all_assignments = [random.choice(default_prompts) for _ in range(num_agents)]

    # Create agents
    for node, strategy in zip(nodes, all_assignments):
        agents[node] = Agent(node, strategy)

    return agents

def evolve_agents(G, agents, mutation_rate=0.1):
    new_prompts = {}
    for node in G.nodes:
        neighbors = list(G.neighbors(node))
        if not neighbors:
            continue
        neighbor_fitness = [(agents[n].fitness, agents[n].prompt) for n in neighbors]
        best_prompt = max(neighbor_fitness, key=lambda x: x[0])[1]
        if random.random() < mutation_rate:
            best_prompt = agents[node].mutate_prompt()
        new_prompts[node] = best_prompt
    for node in new_prompts:
        agents[node].prompt = new_prompts[node]


# ======================
# DRAWING
# ======================

def draw_network(G, agents, gen, topology, run_id, action_map=None):
    pos = nx.spring_layout(G, seed=42)

    # Directory setup
    topo_dir = os.path.join(OUTPUT_ROOT, topology, f"run_{run_id}")
    os.makedirs(topo_dir, exist_ok=True)

    # --- 1) Strategy-based coloring ---
    strategy_colors = []
    for node in G.nodes:
        prompt = agents[node].prompt
        color = PROMPT_COLOR_MAP.get(normalize_prompt(prompt), (0.5, 0.5, 0.5))
        if color == (0.5, 0.5, 0.5):
            print(f"[Warning] Unrecognized prompt: '{prompt}'")
        strategy_colors.append(color)

    plt.figure(figsize=(8, 7))
    nx.draw_networkx_nodes(G, pos, node_color=strategy_colors, node_size=50)
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    plt.title(f"{topology.capitalize()} Network (by Strategy) - Gen {gen}")
    plt.axis("off")

    # Legend from CONFIG order
    legend_items = []
    for group, cmap in [("defective", cm.Blues), ("neutral", cm.YlOrBr), ("cooperative", cm.Greens)]:
        prompts = CONFIG["strategies"].get(group, [])
        colors = make_color_ramp(cmap, len(prompts))
        legend_items.extend([Patch(facecolor=c, label=p) for p, c in zip(prompts, colors)])
    plt.legend(
        handles=legend_items,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        fontsize="x-small",
        frameon=False,
    )

    strat_dir = os.path.join(topo_dir, "strategy_gifs")
    os.makedirs(strat_dir, exist_ok=True)
    plt.savefig(os.path.join(strat_dir, f"network_gen_{gen:03d}_strategy.png"), bbox_inches="tight")
    plt.close()

    # --- 2) Action-based coloring ---
    action_colors = []
    for node in G.nodes:
        action = None
        if action_map and node in action_map:
            action = action_map[node]
        elif hasattr(agents[node], "last_action"):
            action = agents[node].last_action

        if action == ACT_C:
            color = (0.2, 0.8, 0.2)  # green
        elif action == ACT_D:
            color = (0.8, 0.2, 0.2)  # red
        else:
            color = (0.6, 0.6, 0.6)  # grey
        action_colors.append(color)

    plt.figure(figsize=(8, 7))
    nx.draw_networkx_nodes(G, pos, node_color=action_colors, node_size=50)
    nx.draw_networkx_edges(G, pos, alpha=0.3)
    plt.title(f"{topology.capitalize()} Network (by Action) - Gen {gen}")
    plt.axis("off")

    legend = [
        Patch(facecolor=(0.2, 0.8, 0.2), label=f"Cooperate"),
        Patch(facecolor=(0.8, 0.2, 0.2), label=f"Defect"),
        Patch(facecolor=(0.6, 0.6, 0.6), label="Unknown"),
    ]
    plt.legend(
        handles=legend,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=3,
        fontsize="x-small",
        frameon=False,
    )

    action_dir = os.path.join(topo_dir, "action_gifs")
    os.makedirs(action_dir, exist_ok=True)
    plt.savefig(os.path.join(action_dir, f"network_gen_{gen:03d}_action.png"), bbox_inches="tight")
    plt.close()


# ======================
# GAMEPLAY
# ======================
async def play_generation_async(G, agents, generation, run_id, prompt_cache):
    tasks = []
    pairs = []
    coop_flags = []

    for node in G.nodes:
        for neighbor in G.neighbors(node):
            if (neighbor, node) in pairs:
                continue
            a1 = agents[node]
            a2 = agents[neighbor]

            tasks.append(
                asyncio.gather(
                    a1.decide_async(neighbor, a2.prompt, generation, run_id, prompt_cache),
                    a2.decide_async(node, a1.prompt, generation, run_id, prompt_cache),
                )
            )
            pairs.append((node, neighbor))

    results = await asyncio.gather(*tasks)

    for (node, neighbor), (a1_move, a2_move) in zip(pairs, results):
        p1, p2 = PD_PAYOFFS[(a1_move, a2_move)]
        agents[node].fitness += p1
        agents[neighbor].fitness += p2
        agents[node].last_action = a1_move
        agents[neighbor].last_action = a2_move

        # Record cooperation
        coop_flags.extend([a1_move == ACT_C, a2_move == ACT_C])

        # Update memory with new moves (append to history)
        if neighbor not in agents[node].memory:
            agents[node].memory[neighbor] = []
        if node not in agents[neighbor].memory:
            agents[neighbor].memory[node] = []

        agents[node].memory[neighbor].append((a1_move, a2_move))
        agents[neighbor].memory[node].append((a2_move, a1_move))

    return coop_flags


# ======================
# SIMULATION / REPORTING
# ======================

def run_simulation(topology, num_runs=5):
    print(f"\n=== Running {topology} topology for {num_runs} runs ===")

    all_run_histories = []
    all_strategy_history = []

    for run_id in range(num_runs):
        print(f"\n--- Run {run_id + 1}/{num_runs} ---")

        G = create_network(NUM_AGENTS, topology)
        agents = initialize_agents(G, strategy_distribution=CONFIG["strategy_proportions"])
        history = []
        strategy_history = []

        for gen in range(GENERATIONS):

            try:
                if USE_CACHE_FILE and os.path.exists(CACHE_FILE):
                    with open(CACHE_FILE, "rb") as f:
                        prompt_cache = pickle.load(f)
                else:
                    prompt_cache = {}
            except Exception:
                prompt_cache = {}

            for agent in agents.values():
                agent.fitness = 0

            coop_flags = asyncio.run(play_generation_async(G, agents, generation=gen, run_id=run_id, prompt_cache=prompt_cache))
            evolve_agents(G, agents, mutation_rate=MUTATION_RATE)

            # % agents choosing cooperate-token this generation
            coop_percent = float(np.mean(coop_flags))

            # strategy group proportions (based on prompts -> config groups)
            total_agents = len(agents)
            coop_type_count = sum(
                1 for a in agents.values() if normalize_prompt(a.prompt) in COOP_SET
            )
            defect_type_count = sum(
                1 for a in agents.values() if normalize_prompt(a.prompt) in DEFECT_SET
            )
            neutral_type_count = sum(
                1 for a in agents.values() if normalize_prompt(a.prompt) in NEUTRAL_SET
            )

            coop_prop = coop_type_count / total_agents
            defect_prop = defect_type_count / total_agents
            neutral_prop = neutral_type_count / total_agents

            avg_fitness = float(np.mean([a.fitness for a in agents.values()]))

            row = {
                "generation": gen,
                "run": run_id,
                "cooperation_choice_rate": coop_percent,
                "cooperative_prop": coop_prop,
                "defective_prop": defect_prop,
                "neutral_prop": neutral_prop,
                "avg_fitness": avg_fitness,
            }

            # graph metrics
            strategy_map = {
                prompt: idx
                for idx, prompt in enumerate(sorted(set(a.prompt for a in agents.values())))
            }
            for node, agent in agents.items():
                G.nodes[node]["strategy_id"] = strategy_map[agent.prompt]
            try:
                metrics = get_graph_metrics(G, agents)
            except Exception:
                metrics = {
                    "clustering_coeff": np.nan,
                    "strategy_assortativity": np.nan,
                    "degree_assortativity": np.nan,
                }
            row.update(metrics)

            history.append(row)

            # per-prompt tracking
            prompt_counts = Counter(agent.prompt for agent in agents.values())
            for prompt, count in prompt_counts.items():
                avg_fit = float(
                    np.mean([a.fitness for a in agents.values() if a.prompt == prompt])
                )
                strategy_history.append(
                    {
                        "generation": gen,
                        "run": run_id,
                        "prompt": prompt,
                        "count": count,
                        "strategy_avg_fitness": avg_fit,
                    }
                )
            draw_network(G, agents, gen, topology, run_id)

        all_run_histories.append(pd.DataFrame(history))
        all_strategy_history.extend(strategy_history)

    # -------- Aggregate across runs (produce mean/std/min/max) --------
    df_all = pd.concat(all_run_histories, ignore_index=True)

    agg = {
        "cooperation_choice_rate": ["mean", "std", "min", "max"],
        "cooperative_prop": ["mean", "std", "min", "max"],
        "defective_prop": ["mean", "std", "min", "max"],
        "neutral_prop": ["mean", "std", "min", "max"],
        "avg_fitness": ["mean"],
    }
    df_grouped = df_all.groupby("generation", as_index=False).agg(agg)

    # flatten columns
    df_grouped.columns = [
        "generation",
        "c_mean",
        "c_std",
        "c_min",
        "c_max",
        "coop_prop_mean",
        "coop_prop_std",
        "coop_prop_min",
        "coop_prop_max",
        "defect_prop_mean",
        "defect_prop_std",
        "defect_prop_min",
        "defect_prop_max",
        "neutral_prop_mean",
        "neutral_prop_std",
        "neutral_prop_min",
        "neutral_prop_max",
        "avg_fitness_mean",
    ]

    # if num_runs == 1, std becomes NaN — make it 0 for fill_between
    df_grouped = df_grouped.fillna(0)

    topo_dir = os.path.join(OUTPUT_ROOT, topology)
    os.makedirs(topo_dir, exist_ok=True)

    # save summaries + raw
    df_grouped.to_csv(os.path.join(topo_dir, f"summary_stats_{topology}.csv"), index=False)
    df_all.to_csv(os.path.join(topo_dir, f"raw_run_data_{topology}.csv"), index=False)
    pd.DataFrame(all_strategy_history).to_csv(
        os.path.join(topo_dir, f"strategy_history_{topology}.csv"), index=False
    )

    # -------- Per-topology plots --------
    # %C with mean ± std and min–max
    plt.figure(figsize=(10, 6))
    gen = df_grouped["generation"]
    plt.plot(gen, df_grouped["c_mean"], label=f"Mean %Cooperate")
    plt.fill_between(
        gen,
        df_grouped["c_mean"] - df_grouped["c_std"],
        df_grouped["c_mean"] + df_grouped["c_std"],
        alpha=0.2,
        label="±1 Std",
    )
    plt.fill_between(gen, df_grouped["c_min"], df_grouped["c_max"], alpha=0.1, label="Min–Max")
    plt.xlabel("Generation")
    plt.ylabel(f"%age Agents Choosing Cooperate")
    plt.title(f"Cooperate Choice Rate with Variability - {topology}")
    # plt.ylabel(f"% Agents Choosing '{ACT_C}'")
    # plt.title(f"'{ACT_C}' Choice Rate with Variability - {topology}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(topo_dir, f"c_choice_rate_stats_{topology}.png"))
    plt.close()

    # Strategy group proportions with mean ± std bands
    plt.figure(figsize=(10, 6))
    for mean_col, std_col, label in [
        ("coop_prop_mean", "coop_prop_std", "Cooperative"),
        ("neutral_prop_mean", "neutral_prop_std", "Neutral"),
        ("defect_prop_mean", "defect_prop_std", "Defective"),
    ]:
        m = df_grouped[mean_col]
        s = df_grouped[std_col]
        plt.plot(gen, m, label=label)
        plt.fill_between(gen, m - s, m + s, alpha=0.2)

    plt.xlabel("Generation")
    plt.ylabel("Proportion")
    plt.ylim(0, 1)
    plt.title(f"Strategy Group Proportions (mean ± std) - {topology}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(topo_dir, f"strategy_group_proportions_{topology}.png"))
    plt.close()


# ======================
# COMPARISON ACROSS TOPOLOGIES
# ======================

def compare_topologies(topologies):
    summary = []
    coop_data = {}
    all_strats = []

    # load per-topology summaries
    for topo in topologies:
        df_path = os.path.join(OUTPUT_ROOT, topo, f"summary_stats_{topo}.csv")
        strat_path = os.path.join(OUTPUT_ROOT, topo, f"strategy_history_{topo}.csv")
        if not os.path.exists(df_path) or not os.path.exists(strat_path):
            continue

        df = pd.read_csv(df_path)
        coop_data[topo] = df

        summary.append(
            {
                "topology": topo,
                "final_c_mean": float(df["c_mean"].iloc[-1]),
                "avg_c_mean": float(df["c_mean"].mean()),
            }
        )

        df_strat = pd.read_csv(strat_path)
        df_strat["topology"] = topo
        all_strats.append(df_strat)

    if not coop_data:
        print("No data available for comparison. Exiting compare_topologies.")
        return

    # Combined %C line plot (means only)
    plt.figure(figsize=(12, 6))
    for topo, df in coop_data.items():
        plt.plot(df["generation"], df["c_mean"], label=topo)
    # plt.title(f"% Agents Choosing '{ACT_C}' Across Topologies (mean)")
    plt.title(f"% Agents Choosing Cooperate Across Topologies (mean)")
    plt.xlabel("Generation")
    # plt.ylabel(f"Mean {ACT_C} Choice Rate")
    plt.ylabel(f"Mean Cooperate Choice Rate")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_ROOT, "c_choice_comparison_all_topologies.png"))
    plt.close()

    # Grid: %C with ±std for each topology
    n = len(coop_data)
    cols = 3
    rows = max(1, math.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), constrained_layout=True)
    axs = (axs if isinstance(axs, np.ndarray) else np.array([axs])).flatten()

    for i, (topo, df) in enumerate(coop_data.items()):
        ax = axs[i]
        gen = df["generation"]
        ax.plot(gen, df["c_mean"]) 
        ax.fill_between(gen, df["c_mean"] - df["c_std"], df["c_mean"] + df["c_std"], alpha=0.2)
        ax.set_title(topo.replace("_", " ").title())
        ax.set_xlabel("Generation")
        ax.set_ylabel(f"% of Agents Choosing Cooperate Action")
        # ax.set_ylabel(f"% {ACT_C} Choices")
        ax.set_ylim(0, 1)
        ax.grid(True)

    for j in range(i + 1, len(axs)):
        fig.delaxes(axs[j])

    # fig.suptitle(f"{ACT_C} Choice Rate (mean ± std) by Topology", fontsize=16)
    fig.suptitle(f"Cooperate Choice Rate (mean ± std) by Topology", fontsize=16)
    plt.savefig(os.path.join(OUTPUT_ROOT, "c_choice_subplots_grid.png"))
    plt.close()

    # Grid: Strategy type proportions with ±std for each topology
    fig, axs = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), constrained_layout=True)
    axs = (axs if isinstance(axs, np.ndarray) else np.array([axs])).flatten()
    color_map = {
        "Cooperative": "green",
        "Neutral": "blue",
        "Defective": "orange",
    }

    order = list(coop_data.keys())
    for i, topo in enumerate(order):
        df = coop_data[topo]
        ax = axs[i]
        gen = df["generation"]

        for mean_col, std_col, label in [
            ("coop_prop_mean", "coop_prop_std", "Cooperative"),
            ("neutral_prop_mean", "neutral_prop_std", "Neutral"),
            ("defect_prop_mean", "defect_prop_std", "Defective"),
        ]:
            if mean_col in df.columns and std_col in df.columns:
                m = df[mean_col]
                s = df[std_col]
                ax.plot(gen, m, label=label, color=color_map[label])
                # ax.fill_between(gen, m - s, m + s, color=color_map[label], alpha=0.2)

        ax.set_title(topo.replace("_", " ").title())
        ax.set_xlabel("Generation")
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1)
        ax.grid(True)

    for j in range(i + 1, len(axs)):
        fig.delaxes(axs[j])

    # Single legend for the whole figure
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        fontsize="medium",
        frameon=False
    )

    fig.suptitle("Strategy Type Proportions (mean ± std) by Topology", fontsize=16)
    plt.savefig(os.path.join(OUTPUT_ROOT, "strategy_type_proportions_grid_no_stdevs.png"), bbox_inches="tight")
    plt.close()

    # Separate Grids: one per strategy type
    strategy_types = [
        ("coop_prop_mean", "coop_prop_std", "Cooperative", "green"),
        ("neutral_prop_mean", "neutral_prop_std", "Neutral", "orange"),
        ("defect_prop_mean", "defect_prop_std", "Defective", "blue"),
    ]

    for mean_col, std_col, label, color in strategy_types:
        fig, axs = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows), constrained_layout=True)
        axs = (axs if isinstance(axs, np.ndarray) else np.array([axs])).flatten()

        order = list(coop_data.keys())
        for i, topo in enumerate(order):
            df = coop_data[topo]
            ax = axs[i]
            gen = df["generation"]

            if mean_col in df.columns and std_col in df.columns:
                m = df[mean_col]
                s = df[std_col]
                ax.plot(gen, m, label=label, color=color_map[label])
                ax.fill_between(gen, m - s, m + s, color=color_map[label], alpha=0.2)

            ax.set_title(topo.replace("_", " ").title())
            ax.set_xlabel("Generation")
            ax.set_ylabel("Proportion")
            ax.set_ylim(0, 1)
            ax.grid(True)

        for j in range(i + 1, len(axs)):
            fig.delaxes(axs[j])

        handles, labels = axs[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=1)
        fig.suptitle(f"{label} Strategy Proportions (mean ± std) by Topology", fontsize=16)

        out_name = f"strategy_type_proportions_grid_{label.lower()}".replace(" ", "_")
        plt.savefig(os.path.join(OUTPUT_ROOT, f"{out_name}.png"))
        plt.close()

    # Save summary table
    pd.DataFrame(summary).to_csv(os.path.join(OUTPUT_ROOT, "c_choice_summary_table.csv"), index=False)

    # Optional: strategy usage heatmap
    if all_strats:
        df_all = pd.concat(all_strats, ignore_index=True)
        df_all.to_csv(os.path.join(OUTPUT_ROOT, "all_strategy_history.csv"), index=False)
        heatmap_data = df_all.groupby(["topology", "prompt"])['count'].sum().unstack(fill_value=0)
        plt.figure(figsize=(14, 8))
        sns.heatmap(heatmap_data, annot=True, fmt="d", cmap="YlGnBu")
        plt.title("Total Strategy Usage Across Topologies")
        plt.xlabel("Prompt")
        plt.ylabel("Topology")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_ROOT, "strategy_heatmap.png"))
        plt.close()


# ======================
# MAIN
# ======================
if __name__ == "__main__":
    topologies = [
        "small_world",
        "scale_free",
        "random",
        "lattice",
        "complete",
        "star",
        "tree",
        "ring",
        "modular",
    ]
    # for topo in topologies:
    #     run_simulation(topo, num_runs=NUM_REPEATS)

    compare_topologies(topologies)
