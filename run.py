import itertools
import os
import random
import warnings
import numpy as np
import pandas as pd
from deap import base, creator, tools
from joblib import Parallel, delayed
from tqdm import tqdm

import FaissIndex as faissIndex
import utils as u

warnings.filterwarnings("ignore")

random.seed(0)
np.random.seed(0)
os.environ["TOKENIZERS_PARALLELISM"] = "false"

DATASETS = ["trec-dl-2019", "trec-dl-2020", "robust04"]
MODELS = ["contriever", "tasb", "dragon"]
EMBEDDING_DIM = 768
HALF_DIM = EMBEDDING_DIM // 2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def build_importance_dataframe(query_ids: list) -> pd.DataFrame:
    """Build a placeholder importance DataFrame with uniform dimension weights."""
    n = len(query_ids)
    dims = list(range(EMBEDDING_DIM))
    return pd.DataFrame({
        "query_id":  np.repeat(query_ids, EMBEDDING_DIM),
        "dimension": dims * n,
        "importance": dims * n,
    })


def build_interaction_matrices(
    qembs: np.ndarray,
    docs_encoder,
    doc_ids: list,
    n_queries: int,
) -> np.ndarray:
    """Compute per-query Hadamard (element-wise) interaction matrices."""
    dembs = docs_encoder.get_encoding(doc_ids).reshape((n_queries, -1, EMBEDDING_DIM))
    return np.multiply(qembs[:, np.newaxis, :], dembs)


def score_run_from_dimensions(
    split_run: list,
    interaction_matrices: np.ndarray,
    query_idx: int,
    dimensions: list,
    qrels: pd.DataFrame,
    compute_measure,
) -> dict:
    """Score a single query run using a subset of embedding dimensions."""
    matrix = interaction_matrices[query_idx].take(dimensions, axis=1)
    run = pd.DataFrame({
        "query_id": split_run[query_idx].query_id.tolist(),
        "doc_id":   split_run[query_idx].doc_id.tolist(),
        "score":    np.sum(matrix, axis=1).flatten(),
    })
    return compute_measure(run, qrels, ["nDCG@10", "AP"])


# ---------------------------------------------------------------------------
# Full evaluation
# ---------------------------------------------------------------------------

def evaluate_full(
    run: pd.DataFrame,
    qrels: pd.DataFrame,
    best_dimensions: list,
    split_run: list,
    interaction_matrices: np.ndarray,
    compute_measure,
    num_jobs: int = -1,
) -> pd.DataFrame:
    """Compare per-query optimised dimensions against the full-dimension baseline."""
    print("Computing genetic scores")
    genetic_scores = Parallel(n_jobs=num_jobs, backend="multiprocessing")(
        delayed(score_run_from_dimensions)(
            split_run, interaction_matrices, i, dims, qrels, compute_measure
        )
        for i, dims in tqdm(enumerate(best_dimensions), total=len(split_run))
    )

    def extract_measure(scores, name):
        return [s[s["measure"] == name].iloc[0].value for s in scores]

    print("Computing full-dimension scores")
    full_scores = compute_measure(run, qrels, ["nDCG@10", "AP", "Rprec"])

    def full_value(name):
        return full_scores[full_scores["measure"] == name].value.tolist()

    return pd.DataFrame({
        "Genetic_nDCG@10": extract_measure(genetic_scores, "nDCG@10"),
        "Genetic_AP":      extract_measure(genetic_scores, "AP"),
        "Genetic_Rprec":   extract_measure(genetic_scores, "Rprec"),
        "Full_nDCG@10":    full_value("nDCG@10"),
        "Full_AP":         full_value("AP"),
        "Full_Rprec":      full_value("Rprec"),
    })


# ---------------------------------------------------------------------------
# Genetic algorithm
# ---------------------------------------------------------------------------

def _generate_population(population_size: int) -> np.ndarray:
    """Random binary population where each individual has exactly HALF_DIM ones."""
    population = []
    for _ in range(population_size):
        row = np.zeros(EMBEDDING_DIM, dtype=int)
        row[:HALF_DIM] = 1
        np.random.shuffle(row)
        population.append(row)
    return np.array(population)


def deap_genetic(
    index: int,
    matrix: np.ndarray,
    fake_run: pd.DataFrame,
    qrels: pd.DataFrame,
    compute_measure,
    mutation_proba: float = 0.2,
    population_size: int = 100,
    generations: int = 500,
    convergence: int = 50,
    description: str = "",
) -> list:
    """
    Run a DEAP genetic algorithm to find the best subset of embedding dimensions
    for a single query.

    Returns a list of selected dimension indices.
    """
    # DEAP type registration (idempotent across calls)
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", np.ndarray, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    def evaluate(individual):
        selected = [i for i, v in enumerate(individual) if v > 0.5]
        scores = np.sum(matrix[:, selected], axis=1).flatten()
        run = pd.DataFrame({
            "query_id": fake_run.query_id.tolist(),
            "doc_id":   fake_run.doc_id.tolist(),
            "score":    scores,
        })
        measures = compute_measure(run, qrels, ["AP", "nDCG@10"])
        first_qid = fake_run.query_id.iloc[0]
        fitness_values = measures.loc[measures["query_id"] == first_qid, "value"].tolist()
        return (sum(fitness_values) / 2,)

    toolbox.register("evaluate", evaluate)
    toolbox.register("mate",   tools.cxUniform,      indpb=0.5)
    toolbox.register("mutate", tools.mutFlipBit,      indpb=2 / EMBEDDING_DIM)
    toolbox.register("select", tools.selTournament,   tournsize=3)

    pop = list(map(creator.Individual, _generate_population(population_size)))

    # Evaluate initial population
    fitnesses = Parallel(n_jobs=-1)(delayed(toolbox.evaluate)(ind) for ind in pop)
    for ind, fit in zip(pop, fitnesses):
        ind.fitness.values = fit

    best_energy = max(fit[0] for fit in fitnesses)
    best_individual = pop[np.argmax([fit[0] for fit in fitnesses])]
    best_prev_energy = best_energy
    not_changed = 0

    with tqdm(total=generations, position=index) as pbar:
        for _ in range(generations):
            offspring = list(map(toolbox.clone, toolbox.select(pop, len(pop))))

            # Crossover
            for child1, child2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < 0.5:
                    toolbox.mate(child1, child2)
                    del child1.fitness.values
                    del child2.fitness.values

            # Mutation
            for mutant in offspring:
                if random.random() < mutation_proba:
                    toolbox.mutate(mutant)
                    del mutant.fitness.values

            # Re-evaluate invalid individuals
            invalid = [ind for ind in offspring if not ind.fitness.valid]
            new_fits = Parallel(n_jobs=-1)(delayed(toolbox.evaluate)(ind) for ind in invalid)
            for ind, fit in zip(invalid, new_fits):
                ind.fitness.values = fit

            fitness_values = np.array([ind.fitness.values[0] for ind in offspring])
            best_idx = int(np.argmax(fitness_values))

            if fitness_values[best_idx] - best_prev_energy > 0.005:
                best_prev_energy = fitness_values[best_idx]
                not_changed = 0
            else:
                not_changed += 1

            if fitness_values[best_idx] > best_energy:
                best_energy = fitness_values[best_idx]
                best_individual = offspring[best_idx]

            pop[:] = offspring

            pbar.set_description(
                f"{description} -> Fitness: {best_energy:.4f}, ToConverge: {not_changed}/{convergence}"
            )
            pbar.update(1)

            if best_energy >= 0.99 or not_changed >= convergence:
                break

    return [i for i, v in enumerate(best_individual) if v > 0.5]


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

for dataset, model in itertools.product(DATASETS, MODELS):

    compute_measure, qrels, _, queries, encoder, docs_encoder = u.get_collection_data(
        dataset, model
    )

    queries_text = queries.text.tolist()
    queries_ids  = queries.query_id.tolist()

    qembs = encoder.encode_queries(queries_text)
    queries["representation"] = list(qembs)

    index_wrapper = faissIndex.FaissIndex(
        data=docs_encoder.get_data(),
        mapper=docs_encoder.get_ids(),
    )

    importance = build_importance_dataframe(queries_ids)

    run = u.alpha_retrieve([importance, queries, 1], index_wrapper)
    run = pd.merge(run, qrels, on=["query_id", "doc_id"], how="left")[
        ["query_id", "doc_id", "score", "relevance"]
    ]
    run["relevance"] = run["relevance"].fillna(0).astype(int)

    n_queries = len(queries)
    interaction_matrices = build_interaction_matrices(
        qembs, docs_encoder, run.doc_id.tolist(), n_queries
    )

    split_run = u.split_dataframe(run, interaction_matrices.shape[1])

    hadamard_per_query, genetic_runs = u.build_runs_for_genetic(
        interaction_matrices, split_run, 100_000
    )

    best_dimensions = Parallel(n_jobs=-1)(
        delayed(deap_genetic)(
            i, h, f, qrels, compute_measure,
            population_size=100,
            generations=500,
            description=f"{dataset} {model} {i}",
        )
        for i, (h, f) in enumerate(zip(hadamard_per_query, genetic_runs))
    )

    scores = evaluate_full(
        run, qrels, best_dimensions, split_run, interaction_matrices, compute_measure
    )

    print(best_dimensions)
    print(scores)
