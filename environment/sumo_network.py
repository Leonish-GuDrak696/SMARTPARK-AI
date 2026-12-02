"""Import and query directed SUMO road networks for SMARTPARK."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import networkx as nx


Point = tuple[float, float]


def _parse_shape(value: str | None) -> tuple[Point, ...]:
    if not value:
        return ()
    points = []
    for token in value.split():
        parts = token.split(",")
        if len(parts) >= 2:
            points.append((float(parts[0]), float(parts[1])))
    return tuple(points)


@dataclass(frozen=True)
class SUMONode:
    node_id: str
    position: Point
    node_type: str
    shape: tuple[Point, ...]


@dataclass(frozen=True)
class SUMOLane:
    lane_id: str
    index: int
    length: float
    speed: float
    width: float | None
    shape: tuple[Point, ...]


@dataclass(frozen=True)
class SUMORoad:
    edge_id: str
    from_node: str
    to_node: str
    lanes: tuple[SUMOLane, ...]
    priority: int
    road_type: str
    name: str
    length: float

    @property
    def lane_count(self) -> int:
        return len(self.lanes)

    @property
    def shape(self) -> tuple[Point, ...]:
        return self.lanes[0].shape if self.lanes else ()


@dataclass(frozen=True)
class SUMOConnection:
    from_edge: str
    to_edge: str
    from_lane: int
    to_lane: int
    direction: str
    state: str
    via: str | None
    via_shape: tuple[Point, ...] = ()


class SUMORoadNetwork:
    """A directed, lane-aware representation of a SUMO .net.xml file.

    Routing operates on directed road edges and SUMO's explicit junction
    connections, rather than assuming every pair of adjacent nodes can turn.
    """

    def __init__(
        self,
        nodes: dict[str, SUMONode],
        roads: dict[str, SUMORoad],
        connections: tuple[SUMOConnection, ...],
        source: str = "",
    ):
        self.nodes = nodes
        self.roads = roads
        self.connections = connections
        self.source = source

        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(nodes)

        for road in roads.values():
            self.graph.add_edge(
                road.from_node,
                road.to_node,
                edge_id=road.edge_id,
                length=road.length,
            )

        self.edge_graph = nx.DiGraph()
        self.edge_graph.add_nodes_from(roads)

        for connection in connections:
            if (
                connection.from_edge in roads
                and connection.to_edge in roads
            ):
                self.edge_graph.add_edge(
                    connection.from_edge,
                    connection.to_edge,
                    direction=connection.direction,
                    state=connection.state,
                    via=connection.via,
                    weight=float(roads[connection.to_edge].length),
                )

        self._add_fallback_connections_if_missing()

    def _add_fallback_connections_if_missing(self) -> None:
        """Fallback only for files without explicit junction connections."""
        if self.connections:
            return

        outgoing: dict[str, list[str]] = {}
        incoming: dict[str, list[str]] = {}

        for road in self.roads.values():
            outgoing.setdefault(road.from_node, []).append(road.edge_id)
            incoming.setdefault(road.to_node, []).append(road.edge_id)

        for node in self.nodes:
            for first in incoming.get(node, []):
                for second in outgoing.get(node, []):
                    self.edge_graph.add_edge(
                        first,
                        second,
                        weight=float(self.roads[second].length),
                    )

    @classmethod
    def from_file(cls, path: str | Path) -> "SUMORoadNetwork":
        path = Path(path)
        root = ET.parse(path).getroot()

        nodes: dict[str, SUMONode] = {}
        for item in root.findall("junction"):
            node_id = item.attrib["id"]
            if node_id.startswith(":"):
                continue

            x = float(item.attrib["x"])
            y = float(item.attrib["y"])
            nodes[node_id] = SUMONode(
                node_id=node_id,
                position=(x, y),
                node_type=item.attrib.get("type", "unknown"),
                shape=_parse_shape(item.attrib.get("shape")),
            )

        roads: dict[str, SUMORoad] = {}
        for item in root.findall("edge"):
            if item.attrib.get("function") == "internal":
                continue

            edge_id = item.attrib["id"]
            start = item.attrib.get("from")
            end = item.attrib.get("to")

            if start not in nodes or end not in nodes:
                continue

            lanes = []
            for lane in item.findall("lane"):
                lane_shape = _parse_shape(lane.attrib.get("shape"))
                lanes.append(
                    SUMOLane(
                        lane_id=lane.attrib["id"],
                        index=int(lane.attrib.get("index", len(lanes))),
                        length=float(lane.attrib.get("length", 0.0)),
                        speed=float(lane.attrib.get("speed", 0.0)),
                        width=(
                            float(lane.attrib["width"])
                            if "width" in lane.attrib else None
                        ),
                        shape=lane_shape,
                    )
                )

            if not lanes:
                continue

            length = sum(lane.length for lane in lanes) / len(lanes)

            roads[edge_id] = SUMORoad(
                edge_id=edge_id,
                from_node=start,
                to_node=end,
                lanes=tuple(lanes),
                priority=int(item.attrib.get("priority", 0)),
                road_type=item.attrib.get("type", ""),
                name=item.attrib.get("name", ""),
                length=length,
            )

        # Retain internal lane geometry and the internal-to-internal
        # connection chain. A single external movement can span several
        # internal edges, each referenced by the next connection's `via`.
        internal_lane_shapes = {}
        internal_lane_edges = {}
        internal_edge_ids = set()
        internal_connections = {}
        internal_lanes_by_edge_index = {}

        for edge in root.findall("edge"):
            if edge.attrib.get("function") != "internal":
                continue

            edge_id = edge.attrib["id"]
            internal_edge_ids.add(edge_id)

            for lane in edge.findall("lane"):
                lane_id = lane.attrib["id"]
                lane_index = int(lane.attrib.get("index", 0))
                shape = _parse_shape(lane.attrib.get("shape"))

                internal_lane_shapes[lane_id] = shape
                internal_lane_edges[lane_id] = (edge_id, lane_index)
                internal_lanes_by_edge_index[(edge_id, lane_index)] = lane_id

        for item in root.findall("connection"):
            first = item.attrib.get("from", "")
            if first not in internal_edge_ids:
                continue

            key = (first, int(item.attrib.get("fromLane", 0)))
            internal_connections.setdefault(key, []).append(item)

        def merge_shapes(first, second):
            result = list(first)
            for point in second:
                if not result or (
                    (point[0] - result[-1][0]) ** 2
                    + (point[1] - result[-1][1]) ** 2
                ) > 1e-12:
                    result.append(point)
            return tuple(result)

        def resolve_internal_chain(lane_id, target_edge, visited=None):
            if visited is None:
                visited = frozenset()

            if lane_id in visited:
                return None

            lane_info = internal_lane_edges.get(lane_id)
            if lane_info is None:
                return None

            edge_id, lane_index = lane_info
            current_shape = internal_lane_shapes.get(lane_id, ())
            if not current_shape:
                return None

            next_visited = visited | {lane_id}
            candidates = internal_connections.get((edge_id, lane_index), ())

            for item in sorted(
                candidates,
                key=lambda candidate: (
                    candidate.attrib.get("to") != target_edge,
                    candidate.attrib.get("via") or "",
                    candidate.attrib.get("to", ""),
                ),
            ):
                next_via = item.attrib.get("via")
                next_edge = item.attrib.get("to", "")

                if next_via:
                    tail = resolve_internal_chain(
                        next_via, target_edge, next_visited
                    )
                    if tail is not None:
                        return merge_shapes(current_shape, tail)

                elif next_edge == target_edge:
                    return current_shape

                elif next_edge in internal_edge_ids:
                    next_index = int(item.attrib.get("toLane", 0))
                    next_lane = internal_lanes_by_edge_index.get(
                        (next_edge, next_index)
                    )
                    if next_lane:
                        tail = resolve_internal_chain(
                            next_lane, target_edge, next_visited
                        )
                        if tail is not None:
                            return merge_shapes(current_shape, tail)

            return None

        connections = []
        for item in root.findall("connection"):
            first = item.attrib.get("from")
            second = item.attrib.get("to")

            if first not in roads or second not in roads:
                continue

            via = item.attrib.get("via")
            via_shape = (
                resolve_internal_chain(via, second)
                if via else ()
            )

            # Preserve the original first segment if the XML does not
            # expose a complete chain; diagnostics can then detect the gap.
            if via and not via_shape:
                via_shape = internal_lane_shapes.get(via, ())

            connections.append(
                SUMOConnection(
                    from_edge=first,
                    to_edge=second,
                    from_lane=int(item.attrib.get("fromLane", 0)),
                    to_lane=int(item.attrib.get("toLane", 0)),
                    direction=item.attrib.get("dir", ""),
                    state=item.attrib.get("state", ""),
                    via=via,
                    via_shape=via_shape,
                )
            )

        if not nodes or not roads:
            raise ValueError(f"No usable road network found in {path}")

        return cls(nodes, roads, tuple(connections), str(path))

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def road_count(self) -> int:
        return len(self.roads)

    @property
    def connection_count(self) -> int:
        return len(self.connections)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        xs = [node.position[0] for node in self.nodes.values()]
        ys = [node.position[1] for node in self.nodes.values()]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def strongly_connected_components(self) -> list[set[str]]:
        return list(nx.strongly_connected_components(self.graph))

    @property
    def is_strongly_connected(self) -> bool:
        return (
            bool(self.nodes)
            and nx.is_strongly_connected(self.graph)
        )

    def boundary_nodes(self) -> list[str]:
        """Return nodes near the outer bounds as candidate entry/exit gates."""
        min_x, min_y, max_x, max_y = self.bounds
        tolerance = max(
            1.0,
            max(max_x - min_x, max_y - min_y) * 0.015,
        )

        result = []
        for node_id, node in self.nodes.items():
            x, y = node.position
            on_boundary = (
                abs(x - min_x) <= tolerance
                or abs(x - max_x) <= tolerance
                or abs(y - min_y) <= tolerance
                or abs(y - max_y) <= tolerance
            )
            if on_boundary and (
                self.graph.in_degree(node_id)
                or self.graph.out_degree(node_id)
            ):
                result.append(node_id)

        return sorted(result)

    def route_edges(
        self,
        origin: str,
        destination: str,
    ) -> list[str]:
        """Find a legal directed route as SUMO edge IDs.

        Uses explicit SUMO connections to prevent illegal turns.
        """
        if origin not in self.nodes:
            raise KeyError(f"Unknown origin node: {origin}")
        if destination not in self.nodes:
            raise KeyError(f"Unknown destination node: {destination}")
        if origin == destination:
            return []

        sources = [
            road.edge_id for road in self.roads.values()
            if road.from_node == origin
        ]
        targets = {
            road.edge_id for road in self.roads.values()
            if road.to_node == destination
        }

        if not sources or not targets:
            return []

        start, finish = "__SMARTPARK_START__", "__SMARTPARK_FINISH__"
        routing_graph = self.edge_graph.copy()
        routing_graph.add_node(start)
        routing_graph.add_node(finish)

        for edge_id in sources:
            routing_graph.add_edge(
                start, edge_id, weight=self.roads[edge_id].length
            )

        for edge_id in targets:
            routing_graph.add_edge(edge_id, finish, weight=0.0)

        try:
            path = nx.shortest_path(
                routing_graph, start, finish, weight="weight"
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

        return [
            edge_id for edge_id in path
            if edge_id in self.roads
        ]

    def validate(self) -> dict:
        """Return structural diagnostics; does not claim traffic safety."""
        components = self.strongly_connected_components
        lane_shapes = sum(
            bool(lane.shape)
            for road in self.roads.values()
            for lane in road.lanes
        )
        lane_total = sum(
            road.lane_count for road in self.roads.values()
        )

        return {
            "nodes": self.node_count,
            "roads": self.road_count,
            "connections": self.connection_count,
            "lanes": lane_total,
            "lanes_with_geometry": lane_shapes,
            "strong_components": len(components),
            "largest_strong_component": max(
                (len(component) for component in components),
                default=0,
            ),
            "boundary_candidates": len(self.boundary_nodes()),
            "bounds": self.bounds,
            "strongly_connected": self.is_strongly_connected,
        }
