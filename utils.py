from joblib import Parallel, delayed
import pandas as pd
import faiss
import numpy as np
from tqdm import tqdm
import ir_datasets
from memmap_interface import MemmapCorpusEncoding
from multiprocessing import Pool
from evaluate import compute_measure
import importlib


def split_dataframe(df, chunk_size):
    return [df.iloc[i:i+chunk_size].reset_index() for i in range(0, len(df), chunk_size)]


def alpha_retrieve(parallel_args, indexWrapper):
    importance, queries, alpha = parallel_args
    masked_qembs, q2r = get_masked_encoding(queries, importance, alpha)
    run = retrieve_faiss(masked_qembs, q2r, indexWrapper)
    run["alpha"] = alpha
    return run


def retrieve_faiss(qembs, q2r, indexWrapper, k=100000):
    ip, idx = indexWrapper.index.search(qembs, k)

    run = pd.DataFrame({"row": np.arange(len(q2r)), "doc_id": list(idx), "score": list(
        ip)}).merge(q2r).drop("row", axis=1).explode(["doc_id", "score"])
    run.doc_id = run.doc_id.map(lambda x: indexWrapper.mapper[x])
    run.score = run.score.astype(float)
    return run[["query_id", "doc_id", "score"]]


def get_masked_encoding(queries: pd.DataFrame, importance: pd.DataFrame, alpha: float) -> np.array:
    """
    This function takes the queries and constructs a masked representation based on the importance with a cutoff alpha
    :param queries:
    :param importance:
    :param alpha:
    :return:
    """
    qembs = np.array(queries.representation.to_list())
    q2r = pd.DataFrame(enumerate(queries.query_id.to_list()),
                       columns=["row", "query_id"])

    rep_size = len(queries.representation.values[0])
    n_dims = int(np.round(alpha * rep_size))

    importance["drank"] = importance.groupby("query_id")["importance"].rank(
        method="first", ascending=False).astype(int)
    selected_dims = importance.loc[importance["drank"]
                                   <= n_dims][["query_id", "dimension"]]

    tmp = selected_dims.merge(q2r)
    rows = np.array(tmp["row"])
    cols = np.array(tmp["dimension"])

    mask = np.zeros_like(qembs)
    mask[rows, cols] = 1
    enc_queries = np.where(mask, qembs, 0)

    return enc_queries, q2r


def sample_negative_clustering(matrix, n_samples=1000, iterations=50):
    kmeans = faiss.Kmeans(
        matrix.shape[1], n_samples, niter=iterations, verbose=True)
    kmeans.train(matrix)
    centroids = kmeans.centroids
    return centroids


def sample_negative(matrix, n_samples=10000):
    return matrix[:n_samples]


def extract_not_relevant(matrix, run):
    indices = run[run['relevance'] == 0].index.tolist()
    return matrix[indices]


def extract_relevant(matrix, run):
    indices = run[run['relevance'] != 0].index.tolist()
    relevances = run[run['relevance'] != 0].relevance.tolist()
    return matrix[indices], relevances


def build_runs_for_genetic(interaction_matrices, split_run, top_k=100_000):
    hadamard_per_query = []
    fake_runs = []

    for i, (matrix, run) in enumerate(zip(interaction_matrices, split_run)):
        scores = np.sum(matrix, axis=1)
        top_k_idx = np.argsort(scores)[::-1][:top_k]

        top_matrix = matrix[top_k_idx]
        top_relevance = run.relevance.iloc[top_k_idx].tolist()

        hadamard_per_query.append(top_matrix)

        doc_ids = [f"doc_{i}_{k}" for k in range(len(top_k_idx))]
        query_ids = [f"query_{i}" for _ in range(len(top_k_idx))]

        fake_runs.append(pd.DataFrame({
            "query_id": query_ids,
            "doc_id": doc_ids,
            "score": scores[top_k_idx],
            "relevance": top_relevance,
        }))

    return hadamard_per_query, fake_runs


def get_collection_data(collection, encoder):

    args = {"collection": collection,
            "encoder": encoder}

    # read the queries from ir_datasets
    if args.get('collection') == "robust04":
        dset_id = "disks45/nocr/trec-robust-2004"
    else:
        dset_id = f"msmarco-passage/{args.get('collection')}"

    irdset = ir_datasets.load(dset_id)
    qrels = pd.DataFrame(irdset.qrels_iter())
    if args.get('collection') == "robust04":
        queries = pd.DataFrame(irdset.queries_iter()).rename(
            {"title": "text"}, axis=1)[["query_id", "text"]]
    else:
        queries = pd.DataFrame(irdset.queries_iter())
    queries = queries.loc[queries.query_id.isin(
        qrels.query_id.unique())].sort_values("query_id")

    # import the run
    run = pd.read_csv(f"PATH/{args.get('encoder')}_{args.get('collection')}.csv", sep="\t", names=["query_id", "_", "doc_id", "rank", "score", "run_id"],
                      dtype={"query_id": str, "doc_id": str})

    run = run.loc[run.query_id.isin(queries.query_id)].sort_values(
        by=['query_id', 'rank'])

    # load a precomputed structure with the encoded corpus
    if args.get('collection') == "robust04":
        corpora_memmapsdir = f"PATH/{args.get('encoder')}"
    else:
        corpora_memmapsdir = f"PATH/{args.get('encoder')}"

    docs_encoder = MemmapCorpusEncoding(
        f"{corpora_memmapsdir}/{args.get('encoder')}.dat", f"{corpora_memmapsdir}/{args.get('encoder')}_map.csv")

    encoder = getattr(importlib.import_module("dense"),
                      args.get('encoder').capitalize())()

    return compute_measure, qrels, run, queries, encoder, docs_encoder
