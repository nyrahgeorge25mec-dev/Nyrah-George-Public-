import numpy as np
import networkx as nx
import pandas as pd
import matplotlib

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt
import os


# ============================================================
# SETTINGS
# ============================================================

number_of_simulations = 3
TRACE_ALL_SIMULATIONS = True

# SET ONE RANDOM SEED FOR THE ENTIRE EXPERIMENT

seed = 42
rng = np.random.default_rng(seed)

print("Seed =", seed)
print("Number of simulations =", number_of_simulations)
print("Matplotlib backend =", matplotlib.get_backend())


# ============================================================
# FUNCTION 1: SPECTRAL HOMOPHILY
# ============================================================

def spectral_homophily(G, groups):

    print("\n===== FUNCTION 1: SPECTRAL HOMOPHILY =====")

    group_index = {"A": 0, "B": 1}

    Q = np.zeros((2, 2), dtype=float)

    for u, v in G.edges():

        i = group_index[groups[u]]
        j = group_index[groups[v]]

        Q[i, j] += 1
        Q[j, i] += 1

    print("\nObserved connection matrix Q:")
    print(Q)

    d = np.sum(Q, axis=1)

    print("\nRow sums d:")
    print(d)

    print("\nColumn form of d:")
    print(d[:, np.newaxis])

    if np.any(d == 0):

        raise ValueError(
            "Homophily is undefined when a group has no connections."
        )

    F = Q / d[:, np.newaxis]

    print("\nObserved proportion matrix F:")
    print(F)

    print("\nRow sums of F:")
    print(np.sum(F, axis=1))

    eigenvalues = np.linalg.eigvals(F)

    print("\nOriginal eigenvalues:")
    print(eigenvalues)

    eigenvalues = np.real_if_close(eigenvalues)

    print("\nEigenvalues after real_if_close:")
    print(eigenvalues)

    eigenvalues = np.real(eigenvalues)

    print("\nReal eigenvalues:")
    print(eigenvalues)

    eigenvalues = sorted(
        eigenvalues,
        key=lambda x: abs(x),
        reverse=True
    )

    print("\nSorted eigenvalues:")
    print(eigenvalues)

    H = float(eigenvalues[1])

    print("\nSpectral homophily H =", H)

    return H, F


# NUMERICAL EXAMPLE FOR FUNCTION 1

print("\n===== EXAMPLE: SPECTRAL HOMOPHILY =====")

G_example = nx.Graph()

G_example.add_edges_from([
    ("A1", "A2"),
    ("A2", "A3"),
    ("A3", "A1"),
    ("B1", "B2"),
    ("B2", "B3"),
    ("B3", "B1"),
    ("A1", "B1")
])

groups_example = {
    node: node[0]
    for node in G_example.nodes()
}

H, F = spectral_homophily(
    G_example,
    groups_example
)

print("\nReturned H =", H)
print("Returned F =")
print(F)


# ============================================================
# FUNCTION 2: CROSS-GROUP BETWEENNESS
# ============================================================

def cross_group_betweenness(G, groups, trace=True):

    print("\n===== FUNCTION 2: CROSS-GROUP BETWEENNESS =====")

    print("People =", list(G.nodes()))
    print("Connections =", list(G.edges()))
    print("Groups =", groups)

    group_A = [
        node for node in G.nodes()
        if groups[node] == "A"
    ]

    print("\nGroup A =", group_A)

    group_B = [
        node for node in G.nodes()
        if groups[node] == "B"
    ]

    print("Group B =", group_B)

    raw_score = {
        node: 0.0
        for node in G.nodes()
    }

    print("\nInitial raw scores:")
    print(raw_score)

    for k in group_A:

        for j in group_B:

            if trace:
                print("\n----------------------------")
                print("Checking pair =", k, j)

            path_exists = nx.has_path(G, k, j)

            if trace:
                print("Path exists =", path_exists)

            if not path_exists:

                if trace:
                    print("No connection. Skipping pair.")

                continue

            shortest_paths = list(
                nx.all_shortest_paths(G, k, j)
            )

            if trace:
                print("Shortest paths =", shortest_paths)

            total_paths = len(shortest_paths)

            if trace:
                print("Number of shortest paths =", total_paths)

            if total_paths == 0:
                continue

            contribution = 1.0 / total_paths

            if trace:
                print("Contribution per path =", contribution)

            for path in shortest_paths:

                if trace:
                    print("\nFull path =", path)

                intermediary_nodes = path[1:-1]

                if trace:
                    print("Intermediaries =", intermediary_nodes)

                for i in intermediary_nodes:

                    old_score = raw_score[i]

                    raw_score[i] += contribution

                    if trace:
                        print("Person =", i)
                        print("Previous score =", old_score)
                        print("Contribution =", contribution)
                        print("Updated score =", raw_score[i])

            if trace:
                print("Current raw scores =", raw_score)

    nA = len(group_A)

    print("\nNumber of Group A members =", nA)

    nB = len(group_B)

    print("Number of Group B members =", nB)

    CB = {}

    print("\nInitial CB dictionary =", CB)

    for i in G.nodes():

        print("\nPerson =", i)
        print("Group =", groups[i])

        if groups[i] == "A":

            denominator = (nA - 1) * nB

            print("Formula: (nA - 1) * nB")

        else:

            denominator = nA * (nB - 1)

            print("Formula: nA * (nB - 1)")

        print("Denominator =", denominator)
        print("Raw score =", raw_score[i])

        if denominator > 0:

            CB[i] = raw_score[i] / denominator

        else:

            CB[i] = 0.0

        print("Normalized CB =", CB[i])

    print("\nFinal raw scores:")
    print(raw_score)

    print("\nFinal cross-group betweenness scores:")
    print(CB)

    return CB


# NUMERICAL EXAMPLE FOR FUNCTION 2

print("\n===== EXAMPLE: CROSS-GROUP BETWEENNESS =====")

G = nx.Graph()

print("Empty network created.")

G.add_edges_from([
    ("A1", "A2"),
    ("A2", "B1"),
    ("B1", "B2")
])

print("Network connections =", list(G.edges()))

groups = {
    "A1": "A",
    "A2": "A",
    "B1": "B",
    "B2": "B"
}

print("Group assignments =", groups)

CB = cross_group_betweenness(G, groups)

print("\nReturned CB scores =", CB)


# ============================================================
# FUNCTION 3: PRIVATE ECONOMIC ADVANTAGE
# ============================================================

def private_advantage(
    G,
    groups,
    intermediary,
    beta=10.0,
    benchmark=5.0
):

    print("\n===== FUNCTION 3: PRIVATE ADVANTAGE =====")

    # MODEL ASSUMPTION:
    # An intermediary receives an economic advantage
    # because other people depend on that intermediary
    # for access to the other group.
    #
    # Homophily and betweenness scores are not directly
    # used in the private advantage formula.

    group_A = [
        i for i in G
        if groups[i] == "A" and i != intermediary
    ]

    group_B = [
        i for i in G
        if groups[i] == "B" and i != intermediary
    ]

    possible_pairs = len(group_A) * len(group_B)

    G_without = G.copy()

    G_without.remove_node(intermediary)

    def access(network, a, b):

        if nx.has_path(network, a, b):

            return 1.0 / nx.shortest_path_length(
                network, a, b
            )

        return 0.0

    total_access_loss = 0.0

    for a in group_A:

        for b in group_B:

            total_access_loss += (
                access(G, a, b)
                - access(G_without, a, b)
            )

    dependence = (
        total_access_loss / possible_pairs
        if possible_pairs
        else 0.0
    )

    pi_benchmark = benchmark

    bridge_benefit = beta * dependence

    pi_b = pi_benchmark + bridge_benefit

    PV_b = pi_b - pi_benchmark

    print("Intermediary =", intermediary)

    print(
        "Possible cross-group pairs excluding intermediary =",
        possible_pairs
    )

    print(
        "Total cross-group access loss =",
        total_access_loss
    )

    print("Normalized access loss =", dependence)

    print("Beta =", beta)

    print("Benchmark payoff =", pi_benchmark)

    print("Actual payoff =", pi_b)

    print("Private advantage =", PV_b)

    return PV_b, pi_b, pi_benchmark


# FORMULA FOR FUNCTION 3
# BEFORE NETWORK OUTCOMES ARE KNOWN

print("\n===== MODEL: PRIVATE ADVANTAGE =====")

print("Group A size = 20; Group B size = 20")

print(
    "Possible cross-group pairs excluding an intermediary = 19 * 20 = 380"
)

print(
    "Private advantage = beta * average loss of cross-group access"
)

print(
    "Actual payoff = benchmark + private advantage"
)

print(
    "Numerical advantage will be calculated only after network generation."
)


# ============================================================
# FUNCTION 4: RUN ONE SIMULATION
# ============================================================

def run_one_simulation(
    simulation_number,
    nA=20,
    nB=20,
    beta=10.0,
    benchmark=5.0,
    trace=True
):

    # STEP 1: INPUT VALUES

    print("\n===== FUNCTION 4: RUN ONE SIMULATION =====")

    print("\nSTEP 1: INPUT VALUES")

    print("Simulation number =", simulation_number)
    print("Group A size =", nA)
    print("Group B size =", nB)
    print("Total people =", nA + nB)
    print("Beta =", beta)
    print("Benchmark =", benchmark)

    # STEP 2: RANDOM SEED
    # Use the random generator initialized in SETTINGS.
    # Do not reset the seed inside each simulation.

    print("\nSTEP 2: RANDOM SEED")

    print("Seed =", seed)
    print("Random generator =", rng)

    # STEP 3: SAME-GROUP PROBABILITY

    p_same = rng.uniform(0.18, 0.35)

    print("\nSTEP 3: SAME-GROUP PROBABILITY")

    print("Minimum probability =", 0.18)
    print("Maximum probability =", 0.35)
    print("Selected p_same =", p_same)

    # STEP 4: CROSS-GROUP PROBABILITY

    upper_cross_probability = max(
        0.15,
        p_same - 0.01
    )

    print("\nSTEP 4: CROSS-GROUP PROBABILITY")

    print("p_same - 0.01 =", p_same - 0.01)

    print(
        "Upper cross-group probability =",
        upper_cross_probability
    )

    p_different = rng.uniform(
        0.02,
        upper_cross_probability
    )

    print("Minimum cross-group probability =", 0.02)
    print("Selected p_different =", p_different)

    # STEP 5: PROBABILITY MATRIX

    P = np.array([
        [p_same, p_different],
        [p_different, p_same]
    ])

    print("\nSTEP 5: PROBABILITY MATRIX")

    print(P)

    # STEP 6: GENERATE NETWORK
    # Use the same random generator for all simulations.

    print("\nSTEP 6: GENERATE NETWORK")

    print("Group sizes =", [nA, nB])
    print("Probability matrix as a list =", P.tolist())

    G = nx.stochastic_block_model(
        sizes=[nA, nB],
        p=P.tolist(),
        seed=rng
    )

    print("Network =", G)

    print("Number of people =", G.number_of_nodes())

    print("Number of connections =", G.number_of_edges())

    print("\nAll people:")
    print(list(G.nodes()))

    print("\nAll connections:")
    print(list(G.edges()))

    # STEP 7: ASSIGN GROUPS

    print("\nSTEP 7: ASSIGN GROUPS")

    groups = {}

    print("Initial group dictionary =", groups)

    for node in G.nodes():

        if node < nA:

            groups[node] = "A"

        else:

            groups[node] = "B"

        print("Person =", node, "Group =", groups[node])

    print("\nFinal group dictionary:")
    print(groups)

    # STEP 8: SPECTRAL HOMOPHILY
    # CALCULATED AFTER NETWORK GENERATION
    # USING OBSERVED PROPORTIONS

    print("\nSTEP 8: CALCULATE HOMOPHILY")

    H, F = spectral_homophily(G, groups)

    print("\nReturned H =", H)

    print("Returned F =")
    print(F)

    # STEP 9: CROSS-GROUP BETWEENNESS

    print("\nSTEP 9: CROSS-GROUP BETWEENNESS")

    CB = cross_group_betweenness(
        G,
        groups,
        trace=trace
    )

    print("\nBetweenness score of every person:")

    for person, score in CB.items():

        print(
            "Person =", person,
            "Group =", groups[person],
            "CB =", score
        )

    # STEP 10: STRONGEST INTERMEDIARY

    print("\nSTEP 10: STRONGEST INTERMEDIARY")

    intermediary = max(
        CB,
        key=CB.get
    )

    print("Strongest intermediary =", intermediary)

    print("Intermediary group =", groups[intermediary])

    CB_b = CB[intermediary]

    print("Highest CB score =", CB_b)

    # ========================================================
    # STEP 11: PRIVATE ADVANTAGE
    # UPDATED TO INCLUDE INTERMEDIARIES FROM BOTH GROUPS
    # ========================================================

    print("\nSTEP 11: PRIVATE ADVANTAGE")

    PV_b, pi_b, pi_benchmark = private_advantage(
        G,
        groups,
        intermediary,
        beta,
        benchmark
    )

    print("Private advantage =", PV_b)

    print("Actual payoff =", pi_b)

    print("Benchmark payoff =", pi_benchmark)

    # Calculate private advantage separately for each group.

    pva_by_group = {}

    for group in ("A", "B"):

        candidate = max(
            (node for node in CB if groups[node] == group),
            key=CB.get
        )

        if candidate == intermediary:

            pv, payoff = PV_b, pi_b

        else:

            pv, payoff, _ = private_advantage(
                G,
                groups,
                candidate,
                beta,
                benchmark
            )

        pva_by_group[f"intermediary_{group}"] = candidate

        pva_by_group[f"private_advantage_{group}"] = pv

        pva_by_group[f"actual_payoff_{group}"] = payoff

        print("Group", group, "intermediary =", candidate)

        print("Group", group, "private advantage =", pv)

    # STEP 12: STORE RESULTS

    print("\nSTEP 12: STORE RESULTS")

    results = {
        "simulation": simulation_number,
        "p_same": p_same,
        "p_different": p_different,
        "spectral_homophily": H,
        "intermediary": intermediary,
        "intermediary_group": groups[intermediary],
        "cross_group_betweenness": CB_b,
        "benchmark_payoff": pi_benchmark,
        "actual_payoff": pi_b,
        "private_advantage": PV_b
    }

    # Add private advantage results for both groups.

    results.update(pva_by_group)

    for name, value in results.items():

        print(name, "=", value)

    return results


# ============================================================
# 5. RUN MULTIPLE SIMULATIONS
# ============================================================

print("\n===== SECTION 5: RUN SIMULATIONS =====")

results = []

print("Initial results list =", results)

print("Number of simulations =", number_of_simulations)

simulation_numbers = range(
    1,
    number_of_simulations + 1
)

print("Simulation numbers =", list(simulation_numbers))

for simulation_number in simulation_numbers:

    print("\n======================================")
    print("RUNNING SIMULATION", simulation_number)
    print("======================================")

    result = run_one_simulation(
        simulation_number=simulation_number,
        nA=20,
        nB=20,
        beta=10.0,
        benchmark=5.0,
        trace=TRACE_ALL_SIMULATIONS or simulation_number == 1
    )

    print("\nCurrent simulation result:")
    print(result)

    results.append(result)

    print("\nUpdated results list:")
    print(results)

    print("Completed simulations =", len(results))

print("\nAll simulations completed.")

print("Final results list:")
print(results)


# ============================================================
# 6. RESULTS TABLE
# ============================================================

print("\n===== SECTION 6: RESULTS TABLE =====")

results_df = pd.DataFrame(results)

print("\nComplete DataFrame:")
print(results_df.to_string(index=False))

print("\nType of results =", type(results))
print("Type of results_df =", type(results_df))

print("\nTable dimensions =", results_df.shape)

print("Number of rows =", results_df.shape[0])
print("Number of columns =", results_df.shape[1])

print("\nColumn names:")
print(list(results_df.columns))

first_10 = results_df.head(10)

print("\nFIRST 10 SIMULATIONS:")
print(first_10.to_string(index=False))


# ============================================================
# 6A. SUMMARY STATISTICS
# ============================================================

print("\n===== SUMMARY STATISTICS =====")

selected_columns = results_df[
    [
        "spectral_homophily",
        "cross_group_betweenness",
        "private_advantage"
    ]
]

print("\nSelected variables:")
print(selected_columns.to_string(index=False))

summary = selected_columns.describe()

print("\nSummary statistics:")
print(summary)

count = selected_columns.count()

print("\nNumber of observations:")
print(count)

mean = selected_columns.mean()

print("\nMean:")
print(mean)

standard_deviation = selected_columns.std()

print("\nStandard deviation:")
print(standard_deviation)

minimum = selected_columns.min()

print("\nMinimum:")
print(minimum)

percentile_25 = selected_columns.quantile(0.25)

print("\n25th percentile:")
print(percentile_25)

median = selected_columns.median()

print("\nMedian:")
print(median)

percentile_75 = selected_columns.quantile(0.75)

print("\n75th percentile:")
print(percentile_75)

maximum = selected_columns.max()

print("\nMaximum:")
print(maximum)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

print("\n===== SECTION 7: SAVE RESULTS =====")

filename = "homophily_simulation_results.csv"

print("File name =", filename)

results_df.to_csv(
    filename,
    index=False
)

print("CSV file saved successfully.")

file_location = os.path.abspath(filename)

print("File location =", file_location)

saved_data = pd.read_csv(filename)

print("\nContents of saved CSV file:")
print(saved_data.to_string(index=False))


# ============================================================
# 8. GRAPH 1: HOMOPHILY VS CROSS-GROUP BETWEENNESS
# ============================================================

print("\n===== SECTION 8: GRAPH 1 =====")

x = results_df["spectral_homophily"]

print("\nX-axis: Spectral Homophily")
print(x.tolist())

y = results_df["cross_group_betweenness"]

print("\nY-axis: Cross-Group Betweenness")
print(y.tolist())

coordinates = list(zip(x, y))

print("\nCoordinates:")
print(coordinates)

for i in range(len(x)):

    print(
        "Simulation =", i + 1,
        "X =", x.iloc[i],
        "Y =", y.iloc[i]
    )

plt.figure(
    num="Graph 1",
    figsize=(7, 5)
)

print("\nGraph 1: Empty figure created.")

plt.scatter(x, y)

print("Scatter points plotted.")

plt.xlabel("Spectral Homophily")

print("X-axis label added.")

plt.ylabel("Cross-Group Betweenness")

print("Y-axis label added.")

plt.title(
    "Spectral Homophily and Cross-Group Betweenness"
)

print("Graph title added.")

plt.grid(True, alpha=0.3)

print("Grid added.")

plt.tight_layout()

print("Graph layout adjusted.")

graph1_filename = "homophily_vs_betweenness.png"

plt.savefig(
    graph1_filename,
    dpi=300
)

print("Graph 1 saved successfully.")
print("Location =", os.path.abspath(graph1_filename))


# ============================================================
# 9. GRAPH 2: HOMOPHILY VS PRIVATE ECONOMIC ADVANTAGE
# ============================================================

print("\n===== SECTION 9: GRAPH 2 =====")

x = results_df["spectral_homophily"]

print("\nX-axis: Spectral Homophily")
print(x.tolist())

y = results_df["private_advantage"]

print("\nY-axis: Private Economic Advantage")
print(y.tolist())

coordinates = list(zip(x, y))

print("\nCoordinates:")
print(coordinates)

for i in range(len(x)):

    print(
        "Simulation =", i + 1,
        "X =", x.iloc[i],
        "Y =", y.iloc[i]
    )

plt.figure(
    num="Graph 2",
    figsize=(7, 5)
)

print("\nGraph 2: Empty figure created.")

plt.scatter(x, y)

print("Scatter points plotted.")

plt.xlabel("Spectral Homophily")

print("X-axis label added.")

plt.ylabel("Private Economic Advantage")

print("Y-axis label added.")

plt.title(
    "Spectral Homophily and Private Economic Advantage"
)

print("Graph title added.")

plt.grid(True, alpha=0.3)

print("Grid added.")

plt.tight_layout()

print("Graph layout adjusted.")

graph2_filename = "homophily_vs_private_advantage.png"

plt.savefig(
    graph2_filename,
    dpi=300
)

print("Graph 2 saved successfully.")
print("Location =", os.path.abspath(graph2_filename))


# ============================================================
# 10. GRAPH 3: BETWEENNESS VS PRIVATE ADVANTAGE
# ============================================================

print("\n===== SECTION 10: GRAPH 3 =====")

x = results_df["cross_group_betweenness"]

print("\nX-axis: Cross-Group Betweenness")
print(x.tolist())

y = results_df["private_advantage"]

print("\nY-axis: Private Economic Advantage")
print(y.tolist())

coordinates = list(zip(x, y))

print("\nCoordinates:")
print(coordinates)

for i in range(len(x)):

    print(
        "Simulation =", i + 1,
        "X =", x.iloc[i],
        "Y =", y.iloc[i]
    )

plt.figure(
    num="Graph 3",
    figsize=(7, 5)
)

print("\nGraph 3: Empty figure created.")

plt.scatter(x, y)

print("Scatter points plotted.")

plt.xlabel("Cross-Group Betweenness")

print("X-axis label added.")

plt.ylabel("Private Economic Advantage")

print("Y-axis label added.")

plt.title(
    "Cross-Group Betweenness and Private Economic Advantage"
)

print("Graph title added.")

plt.grid(True, alpha=0.3)

print("Grid added.")

plt.tight_layout()

print("Graph layout adjusted.")

graph3_filename = "betweenness_vs_private_advantage.png"

plt.savefig(
    graph3_filename,
    dpi=300
)

print("Graph 3 saved successfully.")
print("Location =", os.path.abspath(graph3_filename))


# ============================================================
# 11. DISPLAY ALL THREE GRAPHS TOGETHER
# ============================================================

print("\n===== DISPLAY ALL THREE GRAPHS =====")

print("Graph 1: Homophily vs Betweenness")
print("Graph 2: Homophily vs Private Advantage")
print("Graph 3: Betweenness vs Private Advantage")

print("\nNumber of open figures =", len(plt.get_fignums()))

print("\nTotal simulations =", len(results_df))

print("\nOutput folder =", os.getcwd())

print("\nAll calculations completed.")
print("All three graphs have been saved.")
print("Displaying all three graphs now.")

# Display all graphs together.
# Requires Tkinter to be installed.
# Close all graph windows to finish the program.

plt.show(block=True)

print("\n===== PROGRAM COMPLETED =====")
