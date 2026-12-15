#!/usr/bin/env python3

import math
from collections import deque


SCREEN_CENTER_X = 320.0
TREND_CONSISTENCY_THRESHOLD = 40.0
SHARED_TREND_HISTORY_SIZE = 5

_shared_trend_history = deque()


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union_sets(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i == root_j:
            return False
        self.parent[root_i] = root_j
        return True


def _point(point):
    return (int(point[0]), int(point[1]))


def _new_result():
    return {
        "shared_path": [],
        "selected_path": [],
        "alternative_path": [],
        "arrow_start_pt": (320, 480),
        "fork_point": (0, 0),
        "has_alternative_path": False,
        "has_fork_point": False,
        "has_shared_path": False,
        "used_history_selection": False,
        "used_manual_selection": False,
        "main_path": "normal",
        "selected_path_role": "normal",
        "normal_path": [],
        "loop_path": [],
        "normal_edges": [],
        "loop_edges": [],
        "normal_branch_idx": -1,
        "loop_branch_idx": -1,
        "shared_trend": 0.0,
        "reference_trend": 0.0,
        "branch_trends": [],
        "branch_deltas": [],
        "branch_is_inconsistent": [],
        "suggested_branch_idx": -1,
        "selected_branch_idx": -1,
        "manual_branch_idx": -1,
        "selected_edges": [],
        "alternative_edges": [],
    }


def _sort_indices_bottom_to_top(indices, centers):
    return sorted(indices, key=lambda idx: (-centers[idx][1], centers[idx][0]))


def _unique_sorted_indices(indices, centers):
    ordered = _sort_indices_bottom_to_top(indices, centers)
    unique = []
    for idx in ordered:
        if not unique or unique[-1] != idx:
            unique.append(idx)
    return unique


def _indices_to_points(indices, centers):
    return [centers[idx] for idx in indices]


def _average_x(indices, centers):
    if not indices:
        return 0.0
    return sum(float(centers[idx][0]) for idx in indices) / float(len(indices))


def _compute_weighted_trend(indices, centers):
    if not indices:
        return 0.0

    ordered = _sort_indices_bottom_to_top(indices, centers)
    weighted_sum = 0.0
    weight_total = 0.0

    for i, idx in enumerate(ordered):
        weight = float(i + 1)
        weighted_sum += (centers[idx][0] - SCREEN_CENTER_X) * weight
        weight_total += weight

    return weighted_sum / weight_total if weight_total > 0.0 else 0.0


def _collect_subtree_nodes(start, children, out_indices):
    out_indices.append(start)
    for child in children[start]:
        _collect_subtree_nodes(child, children, out_indices)


def _collect_subtree_edges(start, attach_parent, children, out_edges):
    out_edges.append((attach_parent, start))
    for child in children[start]:
        _collect_subtree_edges(child, start, children, out_edges)


def _collect_descendant_edges(start, children, out_edges):
    for child in children[start]:
        out_edges.append((start, child))
        _collect_descendant_edges(child, children, out_edges)


def _subtree_average_x(start, children, centers):
    nodes = []
    _collect_subtree_nodes(start, children, nodes)
    return _average_x(nodes, centers)


def _collect_rightmost_path(start, children, centers):
    nodes = [start]
    edges = []
    current = start

    while children[current]:
        next_idx = max(
            children[current],
            key=lambda idx: (_subtree_average_x(idx, children, centers), centers[idx][0]),
        )
        edges.append((current, next_idx))
        nodes.append(next_idx)
        current = next_idx

    return nodes, edges


def _average_history():
    if not _shared_trend_history:
        return 0.0
    return sum(_shared_trend_history) / float(len(_shared_trend_history))


def analyze_track_topology(
    centers,
    frame_width=640,
    frame_height=480,
    enable_debug=False,
    preferred_branch_idx=-1,
    main_path="normal",
):
    del frame_width
    del frame_height

    centers = [_point(point) for point in centers]
    result = _new_result()
    main_path = str(main_path or "normal").lower()
    if main_path not in ("normal", "loop", "auto"):
        main_path = "normal"
    result["main_path"] = main_path

    if not centers:
        return result

    n = len(centers)
    if n < 2:
        result["selected_path"] = list(centers)
        result["normal_path"] = list(centers)
        return result

    all_edges = []
    for i in range(n):
        for j in range(i + 1, n):
            dist = math.hypot(
                centers[i][0] - centers[j][0],
                centers[i][1] - centers[j][1],
            )
            all_edges.append((dist, i, j))
    all_edges.sort(key=lambda edge: edge[0])

    uf = UnionFind(n)
    mst_edges = []
    for _, u, v in all_edges:
        if uf.union_sets(u, v):
            mst_edges.append((u, v))
            if len(mst_edges) == n - 1:
                break

    adjacency = [[] for _ in range(n)]
    for u, v in mst_edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    root = max(range(n), key=lambda idx: centers[idx][1])

    parent = [-1] * n
    full_children = [[] for _ in range(n)]
    stack = [root]
    parent[root] = root

    while stack:
        node = stack.pop()
        neighbors = sorted(
            adjacency[node],
            key=lambda idx: (-centers[idx][1], centers[idx][0]),
        )
        for next_idx in neighbors:
            if parent[next_idx] != -1:
                continue
            parent[next_idx] = node
            full_children[node].append(next_idx)
            stack.append(next_idx)

    children = [[] for _ in range(n)]
    path_top_y = [None] * n
    stack = [root]
    path_top_y[root] = centers[root][1]
    while stack:
        node = stack.pop()
        for next_idx in full_children[node]:
            if centers[next_idx][1] >= path_top_y[node]:
                continue
            children[node].append(next_idx)
            path_top_y[next_idx] = centers[next_idx][1]
            stack.append(next_idx)

    valid_tree_edges = []
    _collect_descendant_edges(root, children, valid_tree_edges)

    def add_downward_loop_candidates(attach_idx):
        upward_children = set(children[attach_idx])
        for branch_root in full_children[attach_idx]:
            if branch_root in upward_children:
                continue
            branch_nodes, branch_edges = _collect_rightmost_path(
                branch_root,
                full_children,
                centers,
            )
            if _average_x(branch_nodes, centers) <= SCREEN_CENTER_X:
                continue
            candidate_nodes.append(_sort_indices_bottom_to_top(branch_nodes, centers))
            candidate_edges.append([(attach_idx, branch_root)] + branch_edges)
            candidate_nodes_full.append(
                _sort_indices_bottom_to_top(branch_nodes, centers)
            )
            candidate_edges_full.append([(attach_idx, branch_root)] + branch_edges)

    shared_indices = [root]
    shared_top_idx = root
    while len(children[shared_top_idx]) == 1:
        shared_top_idx = children[shared_top_idx][0]
        shared_indices.append(shared_top_idx)

    if len(children[shared_top_idx]) >= 2 and len(shared_indices) >= 2:
        result["has_shared_path"] = True
        result["has_fork_point"] = True
        result["fork_point"] = centers[shared_top_idx]

    candidate_nodes = []
    candidate_edges = []
    candidate_nodes_full = []
    candidate_edges_full = []

    if result["has_shared_path"]:
        result["shared_trend"] = _compute_weighted_trend(shared_indices, centers)
        result["reference_trend"] = result["shared_trend"]
        _shared_trend_history.append(result["shared_trend"])
        while len(_shared_trend_history) > SHARED_TREND_HISTORY_SIZE:
            _shared_trend_history.popleft()

        for branch_root in children[shared_top_idx]:
            branch_nodes = []
            _collect_subtree_nodes(branch_root, children, branch_nodes)
            candidate_nodes.append(_sort_indices_bottom_to_top(branch_nodes, centers))

            branch_edges = []
            _collect_subtree_edges(
                branch_root,
                shared_top_idx,
                children,
                branch_edges,
            )
            candidate_edges.append(branch_edges)

            branch_nodes_full = []
            _collect_subtree_nodes(branch_root, full_children, branch_nodes_full)
            candidate_nodes_full.append(
                _sort_indices_bottom_to_top(branch_nodes_full, centers)
            )

            branch_edges_full = []
            _collect_subtree_edges(
                branch_root,
                shared_top_idx,
                full_children,
                branch_edges_full,
            )
            candidate_edges_full.append(branch_edges_full)

        add_downward_loop_candidates(shared_top_idx)
    else:
        if _shared_trend_history:
            result["used_history_selection"] = True
            result["reference_trend"] = _average_history()

        if not children[root]:
            candidate_nodes.append([root])
            candidate_edges.append([])
            candidate_nodes_full.append([root])
            candidate_edges_full.append([])
        elif len(children[root]) == 1:
            single_path = []
            _collect_subtree_nodes(root, children, single_path)
            candidate_nodes.append(_sort_indices_bottom_to_top(single_path, centers))
            candidate_edges.append(list(valid_tree_edges))

            single_path_full = []
            _collect_subtree_nodes(root, full_children, single_path_full)
            candidate_nodes_full.append(
                _sort_indices_bottom_to_top(single_path_full, centers)
            )
            full_tree_edges = []
            _collect_descendant_edges(root, full_children, full_tree_edges)
            candidate_edges_full.append(full_tree_edges)
            add_downward_loop_candidates(shared_top_idx)
        else:
            for branch_root in children[root]:
                branch_nodes = []
                _collect_subtree_nodes(branch_root, children, branch_nodes)
                candidate_nodes.append(_sort_indices_bottom_to_top(branch_nodes, centers))

                branch_edges = []
                _collect_subtree_edges(branch_root, root, children, branch_edges)
                candidate_edges.append(branch_edges)

                branch_nodes_full = []
                _collect_subtree_nodes(branch_root, full_children, branch_nodes_full)
                candidate_nodes_full.append(
                    _sort_indices_bottom_to_top(branch_nodes_full, centers)
                )

                branch_edges_full = []
                _collect_subtree_edges(
                    branch_root,
                    root,
                    full_children,
                    branch_edges_full,
                )
                candidate_edges_full.append(branch_edges_full)

            add_downward_loop_candidates(root)

    result["shared_path"] = _indices_to_points(
        _unique_sorted_indices(shared_indices, centers),
        centers,
    )

    deltas = []
    best_branch_idx = -1
    best_delta = float("inf")

    for i, nodes in enumerate(candidate_nodes):
        trend = _compute_weighted_trend(nodes, centers)
        result["branch_trends"].append(trend)
        reference = (
            result["shared_trend"]
            if result["has_shared_path"]
            else result["reference_trend"]
        )
        delta = abs(trend - reference)
        deltas.append(delta)
        if delta < best_delta:
            best_delta = delta
            best_branch_idx = i

    result["suggested_branch_idx"] = best_branch_idx
    result["selected_branch_idx"] = best_branch_idx

    if 0 <= preferred_branch_idx < len(candidate_nodes):
        result["selected_branch_idx"] = preferred_branch_idx
        result["manual_branch_idx"] = preferred_branch_idx
        result["used_manual_selection"] = True

    result["branch_deltas"] = deltas
    result["branch_is_inconsistent"] = [
        1 if delta > TREND_CONSISTENCY_THRESHOLD else 0 for delta in deltas
    ]

    if candidate_nodes:
        branch_order = sorted(
            range(len(candidate_nodes)),
            key=lambda idx: (_average_x(candidate_nodes[idx], centers), idx),
        )
        result["normal_branch_idx"] = branch_order[0]
        if len(branch_order) >= 2:
            result["loop_branch_idx"] = branch_order[-1]

    normal_branch_idx = result["normal_branch_idx"]
    loop_branch_idx = result["loop_branch_idx"]

    if main_path == "normal" and normal_branch_idx >= 0:
        result["selected_branch_idx"] = normal_branch_idx
    elif main_path == "loop" and loop_branch_idx >= 0:
        result["selected_branch_idx"] = loop_branch_idx
    elif main_path == "auto":
        result["selected_branch_idx"] = best_branch_idx

    if 0 <= preferred_branch_idx < len(candidate_nodes):
        result["selected_branch_idx"] = preferred_branch_idx
        result["manual_branch_idx"] = preferred_branch_idx
        result["used_manual_selection"] = True

    selected_branch_idx = result["selected_branch_idx"]
    if selected_branch_idx == normal_branch_idx:
        result["selected_path_role"] = "normal"
    elif selected_branch_idx == loop_branch_idx:
        result["selected_path_role"] = "loop"
    elif result["used_manual_selection"]:
        result["selected_path_role"] = "manual"
    else:
        result["selected_path_role"] = "auto"

    if 0 <= normal_branch_idx < len(candidate_nodes):
        normal_indices = list(shared_indices) + candidate_nodes[normal_branch_idx]
        result["normal_path"] = _indices_to_points(
            _unique_sorted_indices(normal_indices, centers),
            centers,
        )
        result["normal_edges"] = list(candidate_edges[normal_branch_idx])

    if 0 <= loop_branch_idx < len(candidate_nodes_full):
        loop_indices = list(shared_indices) + candidate_nodes_full[loop_branch_idx]
        result["loop_path"] = _indices_to_points(
            _unique_sorted_indices(loop_indices, centers),
            centers,
        )
        result["loop_edges"] = list(candidate_edges_full[loop_branch_idx])

    selected_indices = list(shared_indices)
    if 0 <= selected_branch_idx < len(candidate_nodes):
        if selected_branch_idx == loop_branch_idx:
            selected_indices.extend(candidate_nodes_full[selected_branch_idx])
        else:
            selected_indices.extend(candidate_nodes[selected_branch_idx])

    alternative_indices = []
    if candidate_nodes:
        for i, nodes in enumerate(candidate_nodes):
            if i == selected_branch_idx:
                continue
            if i == loop_branch_idx:
                alternative_indices.extend(candidate_nodes_full[i])
            else:
                alternative_indices.extend(nodes)
        if alternative_indices:
            alternative_indices = list(shared_indices) + alternative_indices

    result["selected_path"] = _indices_to_points(
        _unique_sorted_indices(selected_indices, centers),
        centers,
    )
    result["alternative_path"] = _indices_to_points(
        _unique_sorted_indices(alternative_indices, centers),
        centers,
    )

    if result["has_shared_path"] and len(shared_indices) >= 2:
        for i in range(1, len(shared_indices)):
            result["selected_edges"].append((shared_indices[i - 1], shared_indices[i]))

    for i, edges in enumerate(candidate_edges):
        if i == selected_branch_idx:
            if i == loop_branch_idx:
                result["selected_edges"].extend(candidate_edges_full[i])
            else:
                result["selected_edges"].extend(edges)
        else:
            if i == loop_branch_idx:
                result["alternative_edges"].extend(candidate_edges_full[i])
            else:
                result["alternative_edges"].extend(edges)

    if not result["selected_edges"] and not result["alternative_edges"]:
        result["selected_edges"] = list(valid_tree_edges)

    if not result["selected_path"]:
        result["selected_path"] = list(centers)

    result["has_alternative_path"] = bool(
        result["alternative_edges"] or result["alternative_path"]
    )

    if enable_debug:
        print(
            "[MST] points={} shared_path={} selected_branch={}".format(
                len(centers),
                "yes" if result["has_shared_path"] else "no",
                result["selected_branch_idx"],
            )
        )

    return result

