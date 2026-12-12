from itertools import combinations
from typing import Callable, Dict, Iterator

import networkx as nx


def _get_next_node_id(G: nx.Graph, count: int = 1) -> list[int]:
    """Return integer node identifiers that are not already used in G."""
    int_nodes = [node for node in G.nodes if isinstance(node, int)]
    base = max(int_nodes, default=-1) + 1
    return [base + index for index in range(count)]


def _first_node(G: nx.Graph):
    return next(iter(G.nodes), None)


def _first_edge(G: nx.Graph):
    return next(iter(G.edges), None)


def mutation_add_edge(G: nx.Graph, edge=None) -> nx.Graph:
    """Add the selected missing edge, defaulting to the first available pair."""
    H = G.copy()
    if edge is None:
        edge = next(
            ((u, v) for u, v in combinations(H.nodes, 2) if not H.has_edge(u, v)),
            None,
        )
    if edge is not None and not H.has_edge(*edge):
        H.add_edge(*edge)
    return H


def _iter_add_edge(G: nx.Graph) -> Iterator[nx.Graph]:
    for edge in combinations(G.nodes, 2):
        if not G.has_edge(*edge):
            yield mutation_add_edge(G, edge)


def mutation_remove_edge(G: nx.Graph, edge=None) -> nx.Graph:
    """Remove the selected edge, defaulting to the first existing edge."""
    H = G.copy()
    edge = edge if edge is not None else _first_edge(H)
    if edge is not None and H.has_edge(*edge):
        H.remove_edge(*edge)
    return H


def _iter_remove_edge(G: nx.Graph) -> Iterator[nx.Graph]:
    for edge in G.edges:
        yield mutation_remove_edge(G, edge)


def mutation_add_vertex(G: nx.Graph, attach_to=None) -> nx.Graph:
    """Add one vertex, attaching it to the selected vertex when G is nonempty."""
    H = G.copy()
    new_node = _get_next_node_id(H)[0]
    H.add_node(new_node)
    if attach_to is None:
        attach_to = _first_node(G)
    if attach_to is not None:
        H.add_edge(new_node, attach_to)
    return H


def _iter_add_vertex(G: nx.Graph) -> Iterator[nx.Graph]:
    nodes = list(G.nodes)
    if not nodes:
        yield mutation_add_vertex(G)
        return
    for node in nodes:
        yield mutation_add_vertex(G, node)


def mutation_remove_vertex(G: nx.Graph, node=None) -> nx.Graph:
    """Remove the selected vertex, defaulting to the first vertex."""
    H = G.copy()
    node = node if node is not None else _first_node(H)
    if node is not None and node in H:
        H.remove_node(node)
    return H


def _iter_remove_vertex(G: nx.Graph) -> Iterator[nx.Graph]:
    for node in G.nodes:
        yield mutation_remove_vertex(G, node)


def mutation_subdivision(G: nx.Graph, edge=None) -> nx.Graph:
    """Subdivide the selected edge, defaulting to the first existing edge."""
    H = G.copy()
    edge = edge if edge is not None else _first_edge(H)
    if edge is not None and H.has_edge(*edge):
        u, v = edge
        new_node = _get_next_node_id(H)[0]
        H.remove_edge(u, v)
        H.add_edge(u, new_node)
        H.add_edge(new_node, v)
    return H


def _iter_subdivision(G: nx.Graph) -> Iterator[nx.Graph]:
    for edge in G.edges:
        yield mutation_subdivision(G, edge)


def mutation_contraction(G: nx.Graph, edge=None) -> nx.Graph:
    """Contract the selected edge, defaulting to the first existing edge."""
    H = G.copy()
    edge = edge if edge is not None else _first_edge(H)
    if edge is not None and H.has_edge(*edge):
        u, v = edge
        H = nx.contracted_nodes(H, u, v, self_loops=False)
    return H


def _iter_contraction(G: nx.Graph) -> Iterator[nx.Graph]:
    for edge in G.edges:
        yield mutation_contraction(G, edge)


def mutation_replace_vertex_by_path(G: nx.Graph, node=None) -> nx.Graph:
    """Replace the selected vertex by a path joined to its former neighbors."""
    H = G.copy()
    node = node if node is not None else _first_node(H)
    if node is None:
        return H

    neighbors = list(H.neighbors(node))
    if not neighbors:
        return H

    new_nodes = _get_next_node_id(H, len(neighbors))
    H.remove_node(node)
    for index in range(len(new_nodes) - 1):
        H.add_edge(new_nodes[index], new_nodes[index + 1])
    for new_node, neighbor in zip(new_nodes, neighbors):
        H.add_edge(new_node, neighbor)
    return H


def _iter_replace_vertex_by_path(G: nx.Graph) -> Iterator[nx.Graph]:
    for node in G.nodes:
        if G.degree(node) > 0:
            yield mutation_replace_vertex_by_path(G, node)


def mutation_replace_vertex_by_star(G: nx.Graph, node=None) -> nx.Graph:
    """Replace the selected vertex by a star joined to its former neighbors."""
    H = G.copy()
    node = node if node is not None else _first_node(H)
    if node is None:
        return H

    neighbors = list(H.neighbors(node))
    if not neighbors:
        return H

    center, *leaves = _get_next_node_id(H, len(neighbors) + 1)
    H.remove_node(node)
    for leaf, neighbor in zip(leaves, neighbors):
        H.add_edge(center, leaf)
        H.add_edge(leaf, neighbor)
    return H


def _iter_replace_vertex_by_star(G: nx.Graph) -> Iterator[nx.Graph]:
    for node in G.nodes:
        if G.degree(node) > 0:
            yield mutation_replace_vertex_by_star(G, node)


def mutation_replace_vertex_by_clique(G: nx.Graph, node=None) -> nx.Graph:
    """Replace the selected vertex by a clique joined to its former neighbors."""
    H = G.copy()
    node = node if node is not None else _first_node(H)
    if node is None:
        return H

    neighbors = list(H.neighbors(node))
    if not neighbors:
        return H

    new_nodes = _get_next_node_id(H, len(neighbors))
    H.remove_node(node)
    H.add_edges_from(combinations(new_nodes, 2))
    H.add_edges_from(zip(new_nodes, neighbors))
    return H


def _iter_replace_vertex_by_clique(G: nx.Graph) -> Iterator[nx.Graph]:
    for node in G.nodes:
        if G.degree(node) > 0:
            yield mutation_replace_vertex_by_clique(G, node)


def mutation_replace_vertex_by_polyhedral(G: nx.Graph, node=None) -> nx.Graph:
    """Replace the selected vertex by a K4 joined cyclically to its neighbors."""
    H = G.copy()
    node = node if node is not None else _first_node(H)
    if node is None:
        return H

    neighbors = list(H.neighbors(node))
    new_nodes = _get_next_node_id(H, 4)
    H.remove_node(node)
    H.add_edges_from(combinations(new_nodes, 2))
    for index, neighbor in enumerate(neighbors):
        H.add_edge(new_nodes[index % 4], neighbor)
    return H


def _iter_replace_vertex_by_polyhedral(G: nx.Graph) -> Iterator[nx.Graph]:
    for node in G.nodes:
        yield mutation_replace_vertex_by_polyhedral(G, node)


def mutation_bipartition_neighborhood(G: nx.Graph, node=None) -> nx.Graph:
    """Split the selected vertex into two, distributing neighbors alternately."""
    H = G.copy()
    node = node if node is not None else _first_node(H)
    if node is None:
        return H

    neighbors = list(H.neighbors(node))
    v1, v2 = _get_next_node_id(H, 2)
    H.remove_node(node)
    H.add_edge(v1, v2)
    for index, neighbor in enumerate(neighbors):
        H.add_edge(v1 if index % 2 == 0 else v2, neighbor)
    return H


def _iter_bipartition_neighborhood(G: nx.Graph) -> Iterator[nx.Graph]:
    for node in G.nodes:
        yield mutation_bipartition_neighborhood(G, node)


MutationFunction = Callable[[nx.Graph], nx.Graph]
MutationVariants = Callable[[nx.Graph], Iterator[nx.Graph]]

# Keep the single-result registry for callers that use the original API.
MUTATION_REGISTRY: Dict[str, MutationFunction] = {
    "add_edge": mutation_add_edge,
    "remove_edge": mutation_remove_edge,
    "add_vertex": mutation_add_vertex,
    "remove_vertex": mutation_remove_vertex,
    "subdivision": mutation_subdivision,
    "contraction": mutation_contraction,
    "replace_vertex_by_path": mutation_replace_vertex_by_path,
    "replace_vertex_by_star": mutation_replace_vertex_by_star,
    "replace_vertex_by_clique": mutation_replace_vertex_by_clique,
    "replace_vertex_by_polyhedral": mutation_replace_vertex_by_polyhedral,
    "bipartition_neighborhood": mutation_bipartition_neighborhood,
}

# The search uses these iterators to try every applicable vertex/edge choice.
MUTATION_VARIANT_REGISTRY: Dict[str, MutationVariants] = {
    "add_edge": _iter_add_edge,
    "remove_edge": _iter_remove_edge,
    "add_vertex": _iter_add_vertex,
    "remove_vertex": _iter_remove_vertex,
    "subdivision": _iter_subdivision,
    "contraction": _iter_contraction,
    "replace_vertex_by_path": _iter_replace_vertex_by_path,
    "replace_vertex_by_star": _iter_replace_vertex_by_star,
    "replace_vertex_by_clique": _iter_replace_vertex_by_clique,
    "replace_vertex_by_polyhedral": _iter_replace_vertex_by_polyhedral,
    "bipartition_neighborhood": _iter_bipartition_neighborhood,
}
