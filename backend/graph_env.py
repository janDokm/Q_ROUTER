"""
OSMnx-based road graph environment for the DQN agent.
Nodes = intersections, edges = roads, weights = travel time.
"""

import math
import os
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx
import numpy as np
import osmnx as ox

MAX_ACTIONS = 8  # max neighbors any intersection can have in the fixed action space


class GraphEnvironment:
    STATE_DIM = 9  # size of the encoded state vector

    def __init__(self, place_name: str = "Berkeley, California, USA"):
        self.place_name = place_name
        self.G: nx.MultiDiGraph
        self.node_list: List[int]
        self.node_count: int
        self._load_graph()

    # ------------------------------------------------------------------
    # Graph loading
    # ------------------------------------------------------------------

    def _load_graph(self) -> None:
        safe_name = self.place_name.replace(",", "").replace(" ", "_")
        cache_path = os.path.join(os.path.dirname(__file__), f"graph_{safe_name}.graphml")

        if os.path.exists(cache_path):
            print(f"Loading cached graph from {cache_path}")
            self.G = ox.load_graphml(filepath=cache_path)
        else:
            print(f"Downloading OSM graph for '{self.place_name}'…")
            self.G = ox.graph_from_place(self.place_name, network_type="drive")
            ox.save_graphml(self.G, filepath=cache_path)
            print(f"Graph saved to {cache_path}")

        self._add_travel_times()

        self.node_list = list(self.G.nodes())
        self.node_count = len(self.node_list)
        print(f"Graph ready: {self.node_count} nodes, {self.G.number_of_edges()} edges")

    def _add_travel_times(self) -> None:
        try:
            self.G = ox.add_edge_speeds(self.G)
            self.G = ox.add_edge_travel_times(self.G)
        except AttributeError:
            # osmnx >= 2.x moved these under ox.routing
            self.G = ox.routing.add_edge_speeds(self.G)
            self.G = ox.routing.add_edge_travel_times(self.G)

    # ------------------------------------------------------------------
    # Node utilities
    # ------------------------------------------------------------------

    def get_node_coords(self, node_id: int) -> Tuple[float, float]:
        data = self.G.nodes[node_id]
        return float(data["y"]), float(data["x"])  # (lat, lng)

    def get_nearest_node(self, lat: float, lng: float) -> int:
        try:
            return int(ox.nearest_nodes(self.G, lng, lat))
        except AttributeError:
            return int(ox.distance.nearest_nodes(self.G, lng, lat))

    def get_neighbors(self, node_id: int) -> List[int]:
        return list(self.G.neighbors(node_id))

    def get_edge_weight(self, from_node: int, to_node: int) -> float:
        try:
            edge = self.G[from_node][to_node][0]
            return float(edge.get("travel_time", edge.get("length", 100.0)))
        except (KeyError, IndexError):
            return float("inf")

    # ------------------------------------------------------------------
    # State encoding
    # ------------------------------------------------------------------

    def encode_state(self, current_node: int, destination_node: int) -> np.ndarray:
        curr_lat, curr_lng = self.get_node_coords(current_node)
        dest_lat, dest_lng = self.get_node_coords(destination_node)

        delta_lat = dest_lat - curr_lat
        delta_lng = dest_lng - curr_lng
        dist = math.sqrt(delta_lat ** 2 + delta_lng ** 2)
        angle = math.atan2(delta_lng, delta_lat)

        return np.array(
            [
                curr_lat / 90.0,
                curr_lng / 180.0,
                dest_lat / 90.0,
                dest_lng / 180.0,
                delta_lat,
                delta_lng,
                dist,
                math.sin(angle),
                math.cos(angle),
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Action masking
    # ------------------------------------------------------------------

    def get_action_mask(self, node_id: int) -> Tuple[np.ndarray, List[int]]:
        """Returns (bool mask of shape [MAX_ACTIONS], capped neighbor list)."""
        neighbors = self.get_neighbors(node_id)[:MAX_ACTIONS]
        mask = np.zeros(MAX_ACTIONS, dtype=bool)
        mask[: len(neighbors)] = True
        return mask, neighbors

    # ------------------------------------------------------------------
    # Path utilities
    # ------------------------------------------------------------------

    def dijkstra_path(self, origin_node: int, dest_node: int) -> List[int]:
        try:
            return list(
                nx.shortest_path(self.G, origin_node, dest_node, weight="travel_time")
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def path_to_coords(self, path: List[int]) -> List[Dict[str, float]]:
        coords = []
        for node in path:
            lat, lng = self.get_node_coords(node)
            coords.append({"lat": lat, "lng": lng})
        return coords

    # ------------------------------------------------------------------
    # RL episode interface
    # ------------------------------------------------------------------

    def reset(
        self,
        start_node: Optional[int] = None,
        end_node: Optional[int] = None,
    ) -> Tuple[int, int, np.ndarray]:
        if start_node is None:
            start_node = self.node_list[np.random.randint(self.node_count)]
        if end_node is None:
            end_node = self.node_list[np.random.randint(self.node_count)]
            while end_node == start_node:
                end_node = self.node_list[np.random.randint(self.node_count)]
        return start_node, end_node, self.encode_state(start_node, end_node)

    def _haversine_m(self, node_a: int, node_b: int) -> float:
        """Straight-line distance in metres between two nodes."""
        lat1, lng1 = self.get_node_coords(node_a)
        lat2, lng2 = self.get_node_coords(node_b)
        R = 6_371_000.0
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlam = math.radians(lng2 - lng1)
        a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    def step(
        self,
        current_node: int,
        destination_node: int,
        action_idx: int,
        neighbors: List[int],
        visited: Set[int],
    ) -> Tuple[int, float, bool, np.ndarray]:
        if action_idx >= len(neighbors):
            return (
                current_node,
                -100.0,
                True,
                self.encode_state(current_node, destination_node),
            )

        next_node = neighbors[action_idx]
        travel_time = self.get_edge_weight(current_node, next_node)

        if next_node == destination_node:
            reward = 1000.0 - travel_time
            done = True
        elif next_node in visited:
            reward = -50.0
            done = False
        else:
            # Distance shaping: reward moving closer to the goal
            prev_dist = self._haversine_m(current_node, destination_node)
            next_dist = self._haversine_m(next_node, destination_node)
            shaping = (prev_dist - next_dist) * 0.1   # ~10 pts per 100 m progress
            reward = -travel_time + shaping
            done = False

        return next_node, reward, done, self.encode_state(next_node, destination_node)
