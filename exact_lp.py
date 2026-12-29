"""Exact verification objectives for complete, fixed-branching draft trees.

Each p[d] and q[d] array has shape (branch**d, branch), in lexicographic
prefix order. Draft rows sum to one. Target rows may sum to less than one
when the tree retains only a subset of the full target vocabulary.
Every objective includes the additional correction token.

The finite-tree transport LP enumerates unordered K-tuples of draft leaves,
so it is intended for small trees. The full-vocabulary L=1 oracle uses the
sorted-prefix i.i.d. solution from Hu et al., arXiv:2502.18779, Section 4.2.
"""

from itertools import combinations_with_replacement, product
from math import factorial

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def joint_draft(q):
    mass = np.ones(1)
    for level in q:
        mass = (mass[:, None] * level).ravel()
    return mass


def block_efficiency(p, leaf_mass):
    """Include one correction token and sum accepted mass at every depth."""
    leaf_mass = np.atleast_2d(leaf_mass)
    batch, leaves = leaf_mass.shape
    accepted = np.ones((batch, 1))
    value = np.ones(batch)
    for level in p:
        prefixes = level.size
        marginal = leaf_mass.reshape(batch, prefixes, leaves // prefixes).sum(axis=-1)
        accepted = np.minimum(marginal, (accepted[:, :, None] * level).reshape(batch, prefixes))
        value += accepted.sum(axis=1)
    return value


def ranked_distribution(q_leaf, orders, K):
    orders = np.atleast_2d(orders)
    ordered_q = q_leaf[orders].astype(np.longdouble)
    before = np.cumsum(ordered_q, axis=1) - ordered_q
    # Evaluate the polynomial difference without cancellation for tiny leaves.
    mass = sum(factorial(K) / (factorial(j) * factorial(K - j))
               * before ** (K - j) * ordered_q ** j for j in range(1, K + 1))
    result = np.empty(orders.shape, dtype=np.float64)
    np.put_along_axis(result, orders, np.asarray(mass, dtype=np.float64), axis=1)
    return result


def ratio_order(p, q, token_ids=None):
    """Rank paths by p/q, using original token IDs to break ties when supplied."""
    branch = q[0].shape[1]
    depth = len(q)
    keys = []
    for leaf in product(range(branch), repeat=depth):
        prefix = 0
        key = []
        for level, token in enumerate(leaf):
            denominator = q[level][prefix, token]
            score = p[level][prefix, token] / denominator if denominator else np.inf
            tie_break = token if token_ids is None else int(token_ids[level][prefix, token])
            key.append((score, tie_break))
            prefix = prefix * branch + token
        keys.append(tuple(key))
    return np.array(sorted(range(len(keys)), key=keys.__getitem__))


def greedy_efficiency(p, q, K, token_ids=None):
    leaf = joint_draft(q)
    order = ratio_order(p, q, token_ids)
    return float(block_efficiency(p, ranked_distribution(leaf, order, K))[0])


def full_vocabulary_optimum(p, q, K):
    """Hu et al. Section 4.2, sorted-prefix solution for i.i.d. drafts."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    order = np.argsort(-np.divide(q, p, out=np.full_like(q, np.inf), where=p > 0), kind='stable')
    p_sum = np.r_[0.0, np.cumsum(p[order])]
    q_sum = np.r_[0.0, np.cumsum(q[order])]
    return float(2.0 + np.min(p_sum - q_sum ** K))


def exact_efficiency(p, q, K):
    """Optimize selection transport and all prefix acceptance masses jointly.

    Each unordered draft multiset supplies its multinomial probability mass.
    Transport sends that mass to a leaf in the multiset. Prefix acceptance is
    bounded by selected draft mass and by its parent's accepted target mass.
    """
    q_leaf = joint_draft(q)
    leaves = len(q_leaf)
    branch = q[0].shape[1]
    sizes = [level.size for level in p]
    offsets = np.cumsum([0] + sizes)
    nodes = int(offsets[-1])
    tuples = list(combinations_with_replacement(range(leaves), K))
    supplies = []
    choices = []
    for draft_tuple in tuples:
        unique, counts = np.unique(draft_tuple, return_counts=True)
        mass = factorial(K) * np.prod(q_leaf[unique] ** counts)
        for count in counts:
            mass /= factorial(int(count))
        supplies.append(mass)
        choices.append(unique)
    supplies = np.asarray(supplies)
    row_eq, col_eq, data_eq = [], [], []
    row_ub, col_ub, data_ub = [], [], []
    next_col = nodes
    for t, candidates in enumerate(choices):
        for leaf in candidates:
            row_eq.append(t)
            col_eq.append(next_col)
            data_eq.append(1.0)
            for level, size in enumerate(sizes):
                prefix = leaf // (leaves // size)
                row_ub.append(int(offsets[level] + prefix))
                col_ub.append(next_col)
                data_ub.append(-1.0)
            next_col += 1
    for node in range(nodes):
        row_ub.append(node)
        col_ub.append(node)
        data_ub.append(1.0)
    rhs = np.zeros(2 * nodes)
    for level, conditional in enumerate(p):
        for index, probability in enumerate(conditional.ravel()):
            node = int(offsets[level] + index)
            row_ub.append(nodes + node)
            col_ub.append(node)
            data_ub.append(1.0)
            if level == 0:
                rhs[nodes + node] = probability
            else:
                row_ub.append(nodes + node)
                col_ub.append(int(offsets[level - 1] + index // branch))
                data_ub.append(-probability)
    equality = coo_matrix((data_eq, (row_eq, col_eq)), shape=(len(tuples), next_col)).tocsr()
    inequality = coo_matrix((data_ub, (row_ub, col_ub)), shape=(2 * nodes, next_col)).tocsr()
    objective = np.r_[-np.ones(nodes), np.zeros(next_col - nodes)]
    result = linprog(objective, A_ub=inequality, b_ub=rhs,
                     A_eq=equality, b_eq=supplies, bounds=(0, None), method='highs',
                     options={'dual_feasibility_tolerance': 1e-9,
                              'primal_feasibility_tolerance': 1e-9})
    if not result.success:
        raise RuntimeError(result.message)
    dual_objective = float(supplies @ result.eqlin.marginals + rhs @ result.ineqlin.marginals)
    residual = max(float(np.max(np.abs(equality @ result.x - supplies))),
                   float(np.max(inequality @ result.x - rhs)),
                   -float(np.min(result.x)), abs(float(result.fun) - dual_objective), 0.0)
    if residual > 1e-7:
        raise RuntimeError(f'LP feasibility residual {residual}')
    return 1.0 - float(result.fun), residual
