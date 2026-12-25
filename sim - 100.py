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

number_of_simulations = 100
TRACE_ALL_SIMULATIONS = False

# Group sizes

nA = 20
nB = 20

# One random seed for the entire experiment

seed = 42
rng = np.random.default_rng(seed)


# ============================================================
# ECONOMIC ASSUMPTIONS
# ============================================================

TRANSACTIONS_PER_PAIR = 1.0
TRANSACTION_VALUE = 1000.0
COMMISSION_RATE = 0.05
INTERMEDIATION_COST = 500.0
BENCHMARK_INCOME = 5000.0


print("Seed =", seed)
print("Number of simulations =", number_of_simulations)
print("Matplotlib backend =", matplotlib.get_backend())

print("\n===== ECONOMIC ASSUMPTIONS =====")

print("Transactions per pair per month =", TRANSACTIONS_PER_PAIR)
print("Transaction value in Rs =", TRANSACTION_VALUE)
print("Commission rate =", COMMISSION_RATE)
print("Intermediation cost in Rs =", INTERMEDIATION_COST)
print("Benchmark monthly income in Rs =", BENCHMARK_INCOME)


# ============================================================
# FUNCTION 1: SPECTRAL HOMOPHILY
# ============================================================

def spectral_homophily(G, groups):

    print("\n===== FUNCTION 1: SPECTRAL HOMOPHILY =====")

    group_index = {"A": 0, "B": 1}

    Q = np.zeros((2, 2), dtype=float)

    print("\nInitial connection matrix Q:")
    print(Q)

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


# ============================================================
# NUMERICAL EXAMPLE FOR FUNCTION 1
# ============================================================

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

    group_B = [
        node for node in G.nodes()
        if groups[node] == "B"
    ]

    print("\nGroup A =", group_A)
    print("\nGroup B =", group_B)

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
    nB = len(group_B)

    print("\nNumber of Group A members =", nA)
    print("Number of Group B members =", nB)

    CB = {}

    for i in G.nodes():

        if groups[i] == "A":

            denominator = (nA - 1) * nB

        else:

            denominator = nA * (nB - 1)

        if denominator > 0:

            CB[i] = raw_score[i] / denominator

        else:

            CB[i] = 0.0

        if trace:

            print("\nPerson =", i)
            print("Group =", groups[i])
            print("Denominator =", denominator)
            print("Raw score =", raw_score[i])
            print("Normalized CB =", CB[i])

    print("\nFinal raw scores:")
    print(raw_score)

    print("\nFinal cross-group betweenness scores:")
    print(CB)

    return CB


# ============================================================
# NUMERICAL EXAMPLE FOR FUNCTION 2
# ============================================================

print("\n===== EXAMPLE: CROSS-GROUP BETWEENNESS =====")

G_example = nx.Graph()

G_example.add_edges_from([
    ("A1", "A2"),
    ("A2", "B1"),
    ("B1", "B2")
])

groups_example = {
    "A1": "A",
    "A2": "A",
    "B1": "B",
    "B2": "B"
}

CB = cross_group_betweenness(
    G_example,
    groups_example
)

print("\nReturned CB scores =", CB)


# ============================================================
# FUNCTION 3: PRIVATE ECONOMIC ADVANTAGE
# ============================================================

def private_advantage(
    G,
    groups,
    intermediary,
    transactions_per_pair=TRANSACTIONS_PER_PAIR,
    transaction_value=TRANSACTION_VALUE,
    commission_rate=COMMISSION_RATE,
    intermediation_cost=INTERMEDIATION_COST,
    benchmark=BENCHMARK_INCOME,
    trace=True
):

    print("\n===== FUNCTION 3: PRIVATE ECONOMIC ADVANTAGE =====")

    # MODEL ASSUMPTIONS:
    #
    # 1. People depend on intermediaries for cross-group access.
    #
    # 2. Cross-group access creates economic opportunities.
    #
    # 3. Dependence-weighted access loss is assumed to be
    #    proportional to additional transaction opportunities.
    #
    # 4. Intermediaries earn commission on these transactions.
    #
    # 5. Additional intermediation costs are deducted.
    #
    # 6. Private advantage is measured in rupees per month.
    #
    # Homophily and betweenness are not directly included
    # in the private advantage formula.


    # --------------------------------------------------------
    # STEP 1: IDENTIFY GROUP MEMBERS
    # --------------------------------------------------------

    print("\nSTEP 1: IDENTIFY GROUP MEMBERS")

    group_A = [
        i for i in G
        if groups[i] == "A" and i != intermediary
    ]

    group_B = [
        i for i in G
        if groups[i] == "B" and i != intermediary
    ]

    print("Selected intermediary =", intermediary)
    print("Intermediary group =", groups[intermediary])

    print("Group A excluding intermediary =", group_A)
    print("Group B excluding intermediary =", group_B)

    print("Number of Group A members =", len(group_A))
    print("Number of Group B members =", len(group_B))


    # --------------------------------------------------------
    # STEP 2: TOTAL POSSIBLE CROSS-GROUP PAIRS
    # --------------------------------------------------------

    print("\nSTEP 2: TOTAL POSSIBLE CROSS-GROUP PAIRS")

    possible_pairs = len(group_A) * len(group_B)

    print(
        "Calculation =",
        len(group_A),
        "*",
        len(group_B)
    )

    print("Total possible cross-group pairs =", possible_pairs)


    # --------------------------------------------------------
    # STEP 3: REMOVE THE INTERMEDIARY
    # --------------------------------------------------------

    print("\nSTEP 3: REMOVE THE INTERMEDIARY")

    G_without = G.copy()

    print(
        "Number of people before removal =",
        G.number_of_nodes()
    )

    print(
        "Number of connections before removal =",
        G.number_of_edges()
    )

    G_without.remove_node(intermediary)

    print("Removed intermediary =", intermediary)

    print(
        "Number of people after removal =",
        G_without.number_of_nodes()
    )

    print(
        "Number of connections after removal =",
        G_without.number_of_edges()
    )


    # --------------------------------------------------------
    # STEP 4: DEFINE ACCESSIBILITY
    # --------------------------------------------------------

    print("\nSTEP 4: DEFINE ACCESSIBILITY")

    def access(network, a, b):

        if nx.has_path(network, a, b):

            shortest_distance = nx.shortest_path_length(
                network,
                a,
                b
            )

            return 1.0 / shortest_distance

        return 0.0

    print("Accessibility = 1 / shortest path length")
    print("Accessibility = 0 if no path exists")


    # --------------------------------------------------------
    # STEP 5: CALCULATE TOTAL ACCESS LOSS
    # --------------------------------------------------------

    print("\nSTEP 5: CALCULATE TOTAL ACCESS LOSS")

    total_access_loss = 0.0

    affected_pairs = 0

    for a in group_A:

        for b in group_B:

            access_before = access(G, a, b)

            access_after = access(G_without, a, b)

            access_loss = access_before - access_after

            total_access_loss += access_loss

            if access_loss > 0:

                affected_pairs += 1

            if trace:

                print("\n----------------------------")
                print("Cross-group pair =", a, b)

                print(
                    "Accessibility before removal =",
                    access_before
                )

                print(
                    "Accessibility after removal =",
                    access_after
                )

                print("Accessibility lost =", access_loss)

                print(
                    "Cumulative access loss =",
                    total_access_loss
                )

    print("\nTotal access loss =", total_access_loss)

    print("Number of affected pairs =", affected_pairs)


    # --------------------------------------------------------
    # STEP 6: CALCULATE DEPENDENCE
    # --------------------------------------------------------

    print("\nSTEP 6: CALCULATE DEPENDENCE")

    dependence = (
        total_access_loss / possible_pairs
        if possible_pairs
        else 0.0
    )

    print("Formula: D = Total access loss / Possible pairs")

    print(
        "Calculation =",
        total_access_loss,
        "/",
        possible_pairs
    )

    print("Dependence on intermediary =", dependence)


    # --------------------------------------------------------
    # STEP 7: EXPECTED ECONOMIC TRANSACTIONS
    # --------------------------------------------------------

    print("\nSTEP 7: EXPECTED ECONOMIC TRANSACTIONS")

    expected_transactions = (
        dependence
        * possible_pairs
        * transactions_per_pair
    )

    print("Dependence =", dependence)

    print("Total possible pairs =", possible_pairs)

    print(
        "Expected monthly transactions per pair =",
        transactions_per_pair
    )

    print("Formula: Expected transactions = D * N * t")

    print(
        "Calculation =",
        dependence,
        "*",
        possible_pairs,
        "*",
        transactions_per_pair
    )

    print(
        "Expected monthly transactions =",
        expected_transactions
    )


    # --------------------------------------------------------
    # STEP 8: MONETARY TRANSACTION VOLUME
    # --------------------------------------------------------

    print("\nSTEP 8: MONETARY TRANSACTION VOLUME")

    transaction_volume = (
        expected_transactions
        * transaction_value
    )

    print("Expected transactions =", expected_transactions)

    print("Average transaction value in Rs =", transaction_value)

    print("Formula: Transaction volume = D * N * t * V")

    print(
        "Calculation =",
        expected_transactions,
        "*",
        transaction_value
    )

    print(
        "Monthly transaction volume in Rs =",
        transaction_volume
    )


    # --------------------------------------------------------
    # STEP 9: GROSS COMMISSION INCOME
    # --------------------------------------------------------

    print("\nSTEP 9: GROSS COMMISSION INCOME")

    gross_commission = (
        transaction_volume
        * commission_rate
    )

    print("Transaction volume in Rs =", transaction_volume)

    print("Commission rate =", commission_rate)

    print("Commission percentage =", commission_rate * 100, "%")

    print("Formula: Gross commission = D * N * t * V * r")

    print(
        "Calculation =",
        transaction_volume,
        "*",
        commission_rate
    )

    print("Gross monthly commission in Rs =", gross_commission)


    # --------------------------------------------------------
    # STEP 10: NET PRIVATE ECONOMIC ADVANTAGE
    # --------------------------------------------------------

    print("\nSTEP 10: NET PRIVATE ECONOMIC ADVANTAGE")

    PV_b = (
        gross_commission
        - intermediation_cost
    )

    print("Gross commission in Rs =", gross_commission)

    print("Intermediation cost in Rs =", intermediation_cost)

    print("Formula: PVA = D * N * t * V * r - C")

    print(
        "Calculation =",
        gross_commission,
        "-",
        intermediation_cost
    )

    print("Net private economic advantage in Rs =", PV_b)


    # --------------------------------------------------------
    # STEP 11: BENCHMARK AND ACTUAL INCOME
    # --------------------------------------------------------

    print("\nSTEP 11: BENCHMARK AND ACTUAL INCOME")

    pi_benchmark = benchmark

    pi_b = pi_benchmark + PV_b

    print("Benchmark monthly income in Rs =", pi_benchmark)

    print("Private economic advantage in Rs =", PV_b)

    print("Formula: Actual income = Benchmark income + PVA")

    print(
        "Calculation =",
        pi_benchmark,
        "+",
        PV_b
    )

    print("Actual monthly income in Rs =", pi_b)


    # --------------------------------------------------------
    # STEP 12: FINAL ECONOMIC RESULTS
    # --------------------------------------------------------

    print("\n===== FINAL ECONOMIC RESULTS =====")

    print("Intermediary =", intermediary)
    print("Intermediary group =", groups[intermediary])
    print("Possible cross-group pairs =", possible_pairs)
    print("Affected pairs =", affected_pairs)
    print("Total access loss =", total_access_loss)
    print("Dependence =", dependence)
    print("Expected transactions =", expected_transactions)
    print("Transaction volume in Rs =", transaction_volume)
    print("Gross commission in Rs =", gross_commission)
    print("Intermediation cost in Rs =", intermediation_cost)
    print("Benchmark monthly income in Rs =", pi_benchmark)
    print("Actual monthly income in Rs =", pi_b)
    print("Private economic advantage in Rs =", PV_b)

    return {
        "possible_pairs": possible_pairs,
        "affected_pairs": affected_pairs,
        "total_access_loss": total_access_loss,
        "dependence": dependence,
        "expected_transactions": expected_transactions,
        "transaction_volume": transaction_volume,
        "gross_commission": gross_commission,
        "intermediation_cost": intermediation_cost,
        "benchmark_income": pi_benchmark,
        "actual_income": pi_b,
        "private_advantage": PV_b
    }


# ============================================================
# ECONOMIC MODEL BEFORE NETWORK GENERATION
# ============================================================

print("\n===== MODEL: PRIVATE ECONOMIC ADVANTAGE =====")

print("Group A size =", nA)

print("Group B size =", nB)

print(
    "Possible cross-group pairs excluding intermediary =",
    (nA - 1) * nB
)

print("\nDependence formula:")

print("D = Total access loss / Total possible pairs")

print("\nEconomic private advantage formula:")

print("PVA = D * N * t * V * r - C")

print("\nWhere:")

print("D = Dependence on intermediary")
print("N = Total possible cross-group pairs")
print("t = Expected monthly transactions per pair")
print("V = Average transaction value in Rs")
print("r = Commission rate")
print("C = Additional monthly intermediation costs")

print("\nActual income = Benchmark income + PVA")

print(
    "\nNumerical private economic advantage will be"
    " calculated after network generation."
)


# ============================================================
# NUMERICAL EXAMPLE FOR FUNCTION 3
# ============================================================

print("\n===== EXAMPLE: PRIVATE ECONOMIC ADVANTAGE =====")

example_dependence = 0.20

example_pairs = 380

example_transactions = (
    example_dependence
    * example_pairs
    * TRANSACTIONS_PER_PAIR
)

example_transaction_volume = (
    example_transactions
    * TRANSACTION_VALUE
)

example_gross_commission = (
    example_transaction_volume
    * COMMISSION_RATE
)

example_private_advantage = (
    example_gross_commission
    - INTERMEDIATION_COST
)

example_actual_income = (
    BENCHMARK_INCOME
    + example_private_advantage
)

print("Example dependence =", example_dependence)

print("Possible cross-group pairs =", example_pairs)

print("Expected transactions =", example_transactions)

print("Transaction volume in Rs =", example_transaction_volume)

print("Gross commission in Rs =", example_gross_commission)

print("Intermediation cost in Rs =", INTERMEDIATION_COST)

print(
    "Net private economic advantage in Rs =",
    example_private_advantage
)

print("Benchmark monthly income in Rs =", BENCHMARK_INCOME)

print("Actual monthly income in Rs =", example_actual_income)


# ============================================================
# FUNCTION 4: RUN ONE SIMULATION
# ============================================================

def run_one_simulation(
    simulation_number,
    nA=20,
    nB=20,
    trace=True
):

    print("\n===== FUNCTION 4: RUN ONE SIMULATION =====")


    # --------------------------------------------------------
    # STEP 1: INPUT VALUES
    # --------------------------------------------------------

    print("\nSTEP 1: INPUT VALUES")

    print("Simulation number =", simulation_number)

    print("Group A size =", nA)

    print("Group B size =", nB)

    print("Total people =", nA + nB)

    print("Transactions per pair =", TRANSACTIONS_PER_PAIR)

    print("Transaction value in Rs =", TRANSACTION_VALUE)

    print("Commission rate =", COMMISSION_RATE)

    print("Intermediation cost in Rs =", INTERMEDIATION_COST)

    print("Benchmark income in Rs =", BENCHMARK_INCOME)


    # --------------------------------------------------------
    # STEP 2: RANDOM SEED
    # --------------------------------------------------------

    # Use the same random generator for all 100 simulations.
    # Do not reset the seed inside the function.

    print("\nSTEP 2: RANDOM SEED")

    print("Starting seed =", seed)

    print("Random generator =", rng)


    # --------------------------------------------------------
    # STEP 3: SAME-GROUP PROBABILITY
    # --------------------------------------------------------

    p_same = rng.uniform(0.18, 0.35)

    print("\nSTEP 3: SAME-GROUP PROBABILITY")

    print("Minimum probability =", 0.18)

    print("Maximum probability =", 0.35)

    print("Selected p_same =", p_same)


    # --------------------------------------------------------
    # STEP 4: CROSS-GROUP PROBABILITY
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # STEP 5: PROBABILITY MATRIX
    # --------------------------------------------------------

    P = np.array([
        [p_same, p_different],
        [p_different, p_same]
    ])

    print("\nSTEP 5: PROBABILITY MATRIX")

    print(P)


    # --------------------------------------------------------
    # STEP 6: GENERATE NETWORK
    # --------------------------------------------------------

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

    if trace:

        print("\nAll people:")
        print(list(G.nodes()))

        print("\nAll connections:")
        print(list(G.edges()))


    # --------------------------------------------------------
    # STEP 7: ASSIGN GROUPS
    # --------------------------------------------------------

    print("\nSTEP 7: ASSIGN GROUPS")

    groups = {}

    for node in G.nodes():

        if node < nA:

            groups[node] = "A"

        else:

            groups[node] = "B"

        if trace:

            print("Person =", node, "Group =", groups[node])

    print("\nFinal group dictionary:")

    print(groups)


    # --------------------------------------------------------
    # STEP 8: CALCULATE SPECTRAL HOMOPHILY
    # --------------------------------------------------------

    # Homophily is calculated after network generation.
    # Observed proportions are used.

    print("\nSTEP 8: CALCULATE HOMOPHILY")

    H, F = spectral_homophily(G, groups)

    print("\nReturned H =", H)

    print("\nReturned F =")

    print(F)


    # --------------------------------------------------------
    # STEP 9: CROSS-GROUP BETWEENNESS
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # STEP 10: SELECT STRONGEST INTERMEDIARY
    # --------------------------------------------------------

    print("\nSTEP 10: STRONGEST INTERMEDIARY")

    intermediary = max(
        CB,
        key=CB.get
    )

    print("Strongest intermediary =", intermediary)

    print("Intermediary group =", groups[intermediary])

    CB_b = CB[intermediary]

    print("Highest CB score =", CB_b)


    # --------------------------------------------------------
    # STEP 11: PRIVATE ECONOMIC ADVANTAGE
    # --------------------------------------------------------

    print("\nSTEP 11: PRIVATE ECONOMIC ADVANTAGE")

    economic_results = private_advantage(
        G=G,
        groups=groups,
        intermediary=intermediary,
        transactions_per_pair=TRANSACTIONS_PER_PAIR,
        transaction_value=TRANSACTION_VALUE,
        commission_rate=COMMISSION_RATE,
        intermediation_cost=INTERMEDIATION_COST,
        benchmark=BENCHMARK_INCOME,
        trace=trace
    )

    print(
        "Dependence =",
        economic_results["dependence"]
    )

    print(
        "Expected transactions =",
        economic_results["expected_transactions"]
    )

    print(
        "Gross commission in Rs =",
        economic_results["gross_commission"]
    )

    print(
        "Private economic advantage in Rs =",
        economic_results["private_advantage"]
    )

    print(
        "Actual monthly income in Rs =",
        economic_results["actual_income"]
    )

    print(
        "Benchmark monthly income in Rs =",
        economic_results["benchmark_income"]
    )


    # --------------------------------------------------------
    # STEP 12: STORE RESULTS
    # --------------------------------------------------------

    print("\nSTEP 12: STORE RESULTS")

    results = {
        "simulation": simulation_number,
        "p_same": p_same,
        "p_different": p_different,
        "spectral_homophily": H,
        "intermediary": intermediary,
        "intermediary_group": groups[intermediary],
        "cross_group_betweenness": CB_b,
        "possible_pairs": economic_results["possible_pairs"],
        "affected_pairs": economic_results["affected_pairs"],
        "total_access_loss": economic_results["total_access_loss"],
        "dependence": economic_results["dependence"],
        "expected_transactions": economic_results["expected_transactions"],
        "transaction_volume": economic_results["transaction_volume"],
        "gross_commission": economic_results["gross_commission"],
        "intermediation_cost": economic_results["intermediation_cost"],
        "benchmark_income": economic_results["benchmark_income"],
        "actual_income": economic_results["actual_income"],
        "private_advantage": economic_results["private_advantage"]
    }

    for name, value in results.items():

        print(name, "=", value)

    return results


# ============================================================
# SECTION 5: RUN ALL 100 SIMULATIONS
# ============================================================

print("\n===== SECTION 5: RUN ALL 100 SIMULATIONS =====")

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

    print(
        "RUNNING SIMULATION",
        simulation_number,
        "OF",
        number_of_simulations
    )

    print("======================================")

    result = run_one_simulation(
        simulation_number=simulation_number,
        nA=nA,
        nB=nB,
        trace=TRACE_ALL_SIMULATIONS or simulation_number == 1
    )

    # Store each simulation separately.

    results.append(result)

    print("\nCurrent simulation result:")

    print(result)

    print(
        "\nCompleted simulations =",
        len(results),
        "/",
        number_of_simulations
    )

print("\nAll simulations completed.")

print("Total results stored =", len(results))


# ============================================================
# SECTION 6: RESULTS TABLE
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


# ============================================================
# VERIFY THAT ALL 100 SIMULATIONS ARE STORED
# ============================================================

print("\n===== VERIFY SIMULATION COUNT =====")

assert len(results_df) == number_of_simulations, (
    "ERROR: Not all simulations have been stored."
)

assert results_df["simulation"].tolist() == list(
    range(1, number_of_simulations + 1)
), "ERROR: Missing or duplicated simulation numbers."

print("Expected simulations =", number_of_simulations)

print("Actual simulations =", len(results_df))

print("All simulation results are present.")

print("\nALL SIMULATION RESULTS:")

print(results_df.to_string(index=False))


# ============================================================
# SECTION 6A: SUMMARY STATISTICS
# ============================================================

print("\n===== SUMMARY STATISTICS =====")

selected_columns = results_df[
    [
        "spectral_homophily",
        "cross_group_betweenness",
        "dependence",
        "expected_transactions",
        "transaction_volume",
        "gross_commission",
        "private_advantage",
        "actual_income"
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
# SECTION 6B: ECONOMIC SUMMARY
# ============================================================

print("\n===== ECONOMIC SUMMARY =====")

economic_columns = results_df[
    [
        "simulation",
        "intermediary",
        "intermediary_group",
        "dependence",
        "expected_transactions",
        "transaction_volume",
        "gross_commission",
        "intermediation_cost",
        "private_advantage",
        "benchmark_income",
        "actual_income"
    ]
]

print("\nEconomic results for all simulations:")

print(
    economic_columns.round(4).to_string(index=False)
)

average_dependence = results_df["dependence"].mean()

average_transactions = results_df["expected_transactions"].mean()

average_transaction_volume = results_df["transaction_volume"].mean()

average_gross_commission = results_df["gross_commission"].mean()

average_private_advantage = results_df["private_advantage"].mean()

average_actual_income = results_df["actual_income"].mean()

print("\nAverage dependence =", average_dependence)

print(
    "Average expected monthly transactions =",
    round(average_transactions, 2)
)

print(
    "Average monthly transaction volume in Rs =",
    round(average_transaction_volume, 2)
)

print(
    "Average monthly gross commission in Rs =",
    round(average_gross_commission, 2)
)

print(
    "Average monthly private economic advantage in Rs =",
    round(average_private_advantage, 2)
)

print(
    "Average actual monthly income in Rs =",
    round(average_actual_income, 2)
)

positive_advantage = (
    results_df["private_advantage"] > 0
).sum()

negative_advantage = (
    results_df["private_advantage"] < 0
).sum()

zero_advantage = (
    results_df["private_advantage"] == 0
).sum()

print("\nSimulations with positive PVA =", positive_advantage)

print("Simulations with negative PVA =", negative_advantage)

print("Simulations with zero PVA =", zero_advantage)


# ============================================================
# SECTION 7: SAVE ALL 100 SIMULATION RESULTS
# ============================================================

print("\n===== SECTION 7: SAVE RESULTS =====")

filename = "homophily_economic_advantage_results_100.csv"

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

print("\nNumber of rows in saved CSV =", len(saved_data))

assert len(saved_data) == number_of_simulations


# ============================================================
# SECTION 8: GRAPH 1
# HOMOPHILY VS CROSS-GROUP BETWEENNESS
# ============================================================

print("\n===== GRAPH 1: HOMOPHILY VS BETWEENNESS =====")

# Use all rows of the results DataFrame.

x = results_df["spectral_homophily"].to_numpy()

y = results_df["cross_group_betweenness"].to_numpy()

print("X-axis: Spectral Homophily")

print(x)

print("Y-axis: Cross-Group Betweenness")

print(y)

print("Number of X values =", len(x))

print("Number of Y values =", len(y))

assert len(x) == len(y) == number_of_simulations

assert np.isfinite(x).all() and np.isfinite(y).all()

coordinates = list(zip(x, y))

print("\nCoordinates of all simulation points:")

for i in range(len(x)):

    print(
        "Simulation =", i + 1,
        "X =", x[i],
        "Y =", y[i]
    )

plt.figure(
    num="Graph 1",
    figsize=(9, 6)
)

plt.scatter(
    x,
    y,
    s=35,
    alpha=0.65
)

plt.xlabel("Spectral Homophily")

plt.ylabel("Cross-Group Betweenness")

plt.title(
    "Spectral Homophily and Cross-Group Betweenness\n"
    f"({len(x)} Simulations)"
)

plt.grid(True, alpha=0.3)

plt.tight_layout()

graph1_filename = "homophily_vs_betweenness_100.png"

plt.savefig(
    graph1_filename,
    dpi=300
)

print("Graph 1 saved successfully.")

print("Number of observations plotted =", len(x))

print("Location =", os.path.abspath(graph1_filename))


# ============================================================
# SECTION 9: GRAPH 2
# HOMOPHILY VS PRIVATE ECONOMIC ADVANTAGE
# ============================================================

print("\n===== GRAPH 2: HOMOPHILY VS PRIVATE ADVANTAGE =====")

# Use all rows of the results DataFrame.

x = results_df["spectral_homophily"].to_numpy()

y = results_df["private_advantage"].to_numpy()

print("X-axis: Spectral Homophily")

print(x)

print("Y-axis: Private Economic Advantage in Rs per month")

print(y)

print("Number of X values =", len(x))

print("Number of Y values =", len(y))

assert len(x) == len(y) == number_of_simulations

assert np.isfinite(x).all() and np.isfinite(y).all()

coordinates = list(zip(x, y))

print("\nCoordinates of all simulation points:")

for i in range(len(x)):

    print(
        "Simulation =", i + 1,
        "X =", x[i],
        "Y =", y[i]
    )

plt.figure(
    num="Graph 2",
    figsize=(9, 6)
)

plt.scatter(
    x,
    y,
    s=35,
    alpha=0.65
)

# Zero line separates positive and negative economic advantage.

plt.axhline(
    y=0,
    color="gray",
    linestyle="--",
    linewidth=1,
    label="Zero economic advantage"
)

plt.xlabel("Spectral Homophily")

plt.ylabel("Private Economic Advantage (Rs/month)")

plt.title(
    "Spectral Homophily and Private Economic Advantage\n"
    f"({len(x)} Simulations)"
)

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

graph2_filename = (
    "homophily_vs_private_economic_advantage_100.png"
)

plt.savefig(
    graph2_filename,
    dpi=300
)

print("Graph 2 saved successfully.")

print("Number of observations plotted =", len(x))

print("Location =", os.path.abspath(graph2_filename))


# ============================================================
# SECTION 10: GRAPH 3
# BETWEENNESS VS PRIVATE ECONOMIC ADVANTAGE
# ============================================================

print("\n===== GRAPH 3: BETWEENNESS VS PRIVATE ADVANTAGE =====")

# Use all rows of the results DataFrame.

x = results_df["cross_group_betweenness"].to_numpy()

y = results_df["private_advantage"].to_numpy()

print("X-axis: Cross-Group Betweenness")

print(x)

print("Y-axis: Private Economic Advantage in Rs per month")

print(y)

print("Number of X values =", len(x))

print("Number of Y values =", len(y))

assert len(x) == len(y) == number_of_simulations

assert np.isfinite(x).all() and np.isfinite(y).all()

coordinates = list(zip(x, y))

print("\nCoordinates of all simulation points:")

for i in range(len(x)):

    print(
        "Simulation =", i + 1,
        "X =", x[i],
        "Y =", y[i]
    )

plt.figure(
    num="Graph 3",
    figsize=(9, 6)
)

plt.scatter(
    x,
    y,
    s=35,
    alpha=0.65
)

plt.axhline(
    y=0,
    color="gray",
    linestyle="--",
    linewidth=1,
    label="Zero economic advantage"
)

plt.xlabel("Cross-Group Betweenness")

plt.ylabel("Private Economic Advantage (Rs/month)")

plt.title(
    "Cross-Group Betweenness and Private Economic Advantage\n"
    f"({len(x)} Simulations)"
)

plt.legend()

plt.grid(True, alpha=0.3)

plt.tight_layout()

graph3_filename = (
    "betweenness_vs_private_economic_advantage_100.png"
)

plt.savefig(
    graph3_filename,
    dpi=300
)

print("Graph 3 saved successfully.")

print("Number of observations plotted =", len(x))

print("Location =", os.path.abspath(graph3_filename))


# ============================================================
# SECTION 11: FINAL VERIFICATION
# ============================================================

print("\n===== FINAL VERIFICATION =====")

print("Random seed =", seed)

print("Requested simulations =", number_of_simulations)

print("Completed simulations =", len(results))

print("Rows in results DataFrame =", len(results_df))

print("Rows in saved CSV file =", len(saved_data))

print("Graph 1 observations =", len(results_df))

print("Graph 2 observations =", len(results_df))

print("Graph 3 observations =", len(results_df))

print("Number of open figures =", len(plt.get_fignums()))

print("Output folder =", os.getcwd())

print("\nAll calculations completed.")

print("All simulation results have been saved.")

print("All three graphs have been saved.")


# ============================================================
# SECTION 12: DISPLAY ALL THREE GRAPHS
# ============================================================

print("\n===== DISPLAY ALL THREE GRAPHS =====")

print("Graph 1: Homophily vs Betweenness")

print("Graph 2: Homophily vs Private Economic Advantage")

print("Graph 3: Betweenness vs Private Economic Advantage")

print("\nDisplaying all three graphs now.")

plt.show(block=True)

print("\n===== PROGRAM COMPLETED =====")
