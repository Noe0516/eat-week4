"""Uniform Cost Search (UCS) pathfinding for the warehouse grid."""
from __future__ import annotations
from dataclasses import dataclass
from heapq import heappop, heappush
from typing import Dict, Iterable, List, Optional, Tuple, Union
import time

Position = Tuple[int, int]

@dataclass(frozen=True)
class SearchResult:
    """Results from a pathfinding search."""
    path: List[Position]
    cost: Union[int, float]
    nodes_expanded: int
    frontier_max: int
    time_sec: float

def _neighbors(grid: List[str], pos: Position) -> Iterable[Position]:
    """Get valid neighboring positions (not walls, in bounds)."""
    r, c = pos
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if nr < 0 or nc < 0 or nr >= len(grid) or nc >= len(grid[0]):
            continue
        if grid[nr][nc] != "#":
            yield (nr, nc)

def _reconstruct(came_from: Dict[Position, Optional[Position]], 
                 goal: Position) -> List[Position]:
    """Reconstruct path from came_from dictionary."""
    path = [goal]
    current = goal
    while came_from[current] is not None:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path

def ucs_path(
    grid: List[str],
    start: Position,
    goal: Position,
) -> SearchResult:
    """
    Compute the lowest-cost path using UCS (Dijkstra).
    
    Args:
        grid: List of strings representing the grid ('#' = wall)
        start: Starting position (row, col)
        goal: Goal position (row, col)
    
    Returns:
        SearchResult with path and statistics
    """
    start_time = time.perf_counter()
    
    # Priority queue: (path_cost, tie_breaker, position)
    frontier: List[Tuple[int, int, Position]] = []
    heappush(frontier, (0, 0, start))
    
    # Track where we came from to reconstruct path
    came_from: Dict[Position, Optional[Position]] = {start: None}
    
    # Track best known cost to each position
    cost_so_far: Dict[Position, int] = {start: 0}
    
    # Statistics
    nodes_expanded = 0
    frontier_max = 1
    tie = 0  # Tie-breaker for heap stability
    
    while frontier:
        # Track max frontier size
        frontier_max = max(frontier_max, len(frontier))
        
        # Always expand the cheapest path so far
        cost, _, current = heappop(frontier)
        nodes_expanded += 1
        
        # CRITICAL: Goal test immediately after popping
        if current == goal:
            path = _reconstruct(came_from, goal)
            return SearchResult(
                path=path,
                cost=cost,
                nodes_expanded=nodes_expanded,
                frontier_max=frontier_max,
                time_sec=time.perf_counter() - start_time,
            )
        
        # IMPORTANT: Skip if we already found a better path to current
        # (This replaces the need for an explored set)
        if cost > cost_so_far.get(current, float('inf')):
            continue
        
        # Explore neighbors
        for nxt in _neighbors(grid, current):
            new_cost = cost + 1  # Each move costs 1
            
            # Only add to frontier if this is a better path
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                came_from[nxt] = current
                tie += 1
                heappush(frontier, (new_cost, tie, nxt))
    
    # No path found
    return SearchResult(
        path=[],
        cost=float("inf"),
        nodes_expanded=nodes_expanded,
        frontier_max=frontier_max,
        time_sec=time.perf_counter() - start_time,
    )