#!/usr/bin/env python3
"""
ResQoUnity POC v0 - Real-time collaboration simulation
Goal: Validate coordination between 1 drone + 2 dog robots on a 10x10 grid
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
import argparse
import time
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass, field


@dataclass
class Event:
    """Event data structure for logging agent actions"""
    type: str  # "Traversal", "Searched"
    agent: str
    pos: Tuple[int, int]
    tick: int


class GlobalMap:
    """Shared global state for the n×n grid"""
    
    def __init__(self, size: int = 10):
        self.size = size
        # Grid metadata - each cell has attributes
        self.grid = {}
        for x in range(self.size):
            for y in range(self.size):
                self.grid[(x, y)] = {
                    'searched': False,
                    'visited_by': set(),
                    'occupied_by': None  # Track which robot is currently in this cell
                }
        
        # Global flags
        self.perimeter_surveyed = False
        self.grid_determined = False
        self.initial_map_completed = False
        
        # Event logging
        self.event_log: List[Event] = []
        self.tick = 0
        
        # Robot positions for collision avoidance
        self.robot_positions = {}
        
        # Track search order and which agent searched each cell
        self.search_order = {}  # pos -> (order_number, agent_id)
        self.search_counters = {}  # agent_id -> counter
    
    
    def is_valid_pos(self, pos: Tuple[int, int]) -> bool:
        """Check if position is within grid bounds"""
        x, y = pos
        return 0 <= x < self.size and 0 <= y < self.size
    
    def mark_traversal(self, agent_id: str, pos: Tuple[int, int]):
        """Mark cell as visited by agent and log event"""
        if self.is_valid_pos(pos):
            self.grid[pos]['visited_by'].add(agent_id)
            event = Event("Traversal", agent_id, pos, self.tick)
            self.event_log.append(event)
            
            # Clear previous position
            if agent_id in self.robot_positions:
                old_pos = self.robot_positions[agent_id]
                if self.is_valid_pos(old_pos):
                    self.grid[old_pos]['occupied_by'] = None
            
            # Update robot position tracking
            self.robot_positions[agent_id] = pos
            self.grid[pos]['occupied_by'] = agent_id
    
    def mark_searched(self, agent_id: str, pos: Tuple[int, int]):
        """Mark cell as searched by agent"""
        if self.is_valid_pos(pos):
            self.grid[pos]['searched'] = True
            event = Event("Searched", agent_id, pos, self.tick)
            self.event_log.append(event)
            
            # Track search order per agent for visualization
            if pos not in self.search_order:
                # Initialize counter for this agent if not exists
                if agent_id not in self.search_counters:
                    self.search_counters[agent_id] = 0
                
                # Increment counter for this specific agent
                self.search_counters[agent_id] += 1
                self.search_order[pos] = (self.search_counters[agent_id], agent_id)
    
    def get_unsearched_cells(self) -> Set[Tuple[int, int]]:
        """Get cells that haven't been searched yet"""
        unsearched = set()
        for x in range(self.size):
            for y in range(self.size):
                pos = (x, y)
                if not self.grid[pos]['searched']:
                    unsearched.add(pos)
        return unsearched
    
    def get_coverage_percent(self) -> float:
        """Calculate percentage of cells that have been searched"""
        searched_count = 0
        for pos in self.grid:
            if self.grid[pos]['searched']:
                searched_count += 1
        return (searched_count / (self.size * self.size)) * 100
    
    def is_position_occupied(self, pos: Tuple[int, int], exclude_agent: str = None) -> bool:
        """Check if a position is currently occupied by another robot"""
        if not self.is_valid_pos(pos):
            return True  # Out of bounds positions are considered occupied
        
        occupied_by = self.grid[pos]['occupied_by']
        return occupied_by is not None and occupied_by != exclude_agent
    
    def get_adjacent_cells(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Get valid adjacent cells (4-directional)"""
        x, y = pos
        adjacent = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            new_pos = (x + dx, y + dy)
            if self.is_valid_pos(new_pos):
                adjacent.append(new_pos)
        return adjacent


class Agent:
    """Base agent class"""
    
    def __init__(self, agent_id: str, start_pos: Tuple[int, int]):
        self.id = agent_id
        self.pos = start_pos
        self.trail: List[Tuple[int, int]] = [start_pos]
        self.active = True
    
    def move_to(self, new_pos: Tuple[int, int], global_map: GlobalMap):
        """Move agent to new position and update trail"""
        self.pos = new_pos
        self.trail.append(new_pos)
        global_map.mark_traversal(self.id, new_pos)


class Drone(Agent):
    """Drone agent with perimeter survey and intelligent mapping"""
    
    def __init__(self, grid_size: int):
        super().__init__("drone_1", (0, 0))
        self.grid_size = grid_size
        self.phase = "perimeter_survey"  # "perimeter_survey", "grid_mapping"
        self.perimeter_path = self._generate_perimeter_path()
        self.lawnmower_path = []
        self.path_index = 0
    
    def _generate_perimeter_path(self) -> List[Tuple[int, int]]:
        """Generate perimeter survey path to determine area boundaries"""
        path = []
        size = self.grid_size
        
        # Start at (0,0) and trace the perimeter clockwise
        # Bottom edge: left to right
        for x in range(size):
            path.append((x, 0))
        
        # Right edge: bottom to top (excluding corner)
        for y in range(1, size):
            path.append((size - 1, y))
        
        # Top edge: right to left (excluding corner)
        for x in range(size - 2, -1, -1):
            path.append((x, size - 1))
        
        # Left edge: top to bottom (excluding corners)
        for y in range(size - 2, 0, -1):
            path.append((0, y))
        
        return path
    
    def _generate_lawnmower_path(self) -> List[Tuple[int, int]]:
        """Generate lawnmower pattern after determining grid size"""
        path = []
        for y in range(self.grid_size):
            if y % 2 == 0:  # Even row: left to right
                for x in range(self.grid_size):
                    path.append((x, y))
            else:  # Odd row: right to left
                for x in range(self.grid_size - 1, -1, -1):
                    path.append((x, y))
        return path
    
    def step(self, global_map: GlobalMap) -> bool:
        """Execute drone behavior based on current phase"""
        if self.phase == "perimeter_survey":
            return self._step_perimeter_survey(global_map)
        elif self.phase == "grid_mapping":
            return self._step_grid_mapping(global_map)
        else:
            return False
    
    def _step_perimeter_survey(self, global_map: GlobalMap) -> bool:
        """Survey the perimeter to determine area boundaries"""
        if self.path_index >= len(self.perimeter_path):
            # Completed perimeter survey
            global_map.perimeter_surveyed = True
            print(f"Tick {global_map.tick}: Drone completed perimeter survey!")
            print(f"Tick {global_map.tick}: Area determined to be {self.grid_size}×{self.grid_size} grid")
            
            # Transition to grid mapping phase
            self.phase = "grid_mapping"
            self.lawnmower_path = self._generate_lawnmower_path()
            self.path_index = 0
            global_map.grid_determined = True
            print(f"Tick {global_map.tick}: Starting systematic grid mapping...")
            return True
        
        # Move to next perimeter position
        next_pos = self.perimeter_path[self.path_index]
        self.move_to(next_pos, global_map)
        self.path_index += 1
        
        return True
    
    def _step_grid_mapping(self, global_map: GlobalMap) -> bool:
        """Execute systematic grid mapping (lawnmower pattern)"""
        if self.path_index >= len(self.lawnmower_path):
            # Completed grid mapping
            if not global_map.initial_map_completed:
                global_map.initial_map_completed = True
                print(f"Tick {global_map.tick}: Drone completed systematic grid mapping!")
                
                # Clear drone's position so dogs can search all cells
                if self.id in global_map.robot_positions:
                    drone_pos = global_map.robot_positions[self.id]
                    if global_map.is_valid_pos(drone_pos):
                        global_map.grid[drone_pos]['occupied_by'] = None
                    # Remove drone from position tracking since it's no longer moving
                    del global_map.robot_positions[self.id]
                    print(f"Tick {global_map.tick}: Drone cleared position {drone_pos} for dog search")
            return False
        
        # Move to next position in lawnmower path
        next_pos = self.lawnmower_path[self.path_index]
        self.move_to(next_pos, global_map)
        self.path_index += 1
        
        return True


class Dog(Agent):
    """Dog robot agent with collaborative search capabilities"""
    
    def __init__(self, agent_id: str, start_pos: Tuple[int, int]):
        super().__init__(agent_id, start_pos)
        self.current_target: Optional[Tuple[int, int]] = None
        self.path_to_target: List[Tuple[int, int]] = []
        self.path_index = 0
        self.search_strategy = "nearest_first"  # Strategy for selecting next cell to search
        self.failed_targets = set()  # Track targets we couldn't reach to avoid infinite loops
        self.wait_counter = 0  # Counter for waiting when blocked
    
    def manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def find_next_search_target(self, global_map: GlobalMap) -> Optional[Tuple[int, int]]:
        """Find next unsearched cell to target, avoiding other robots and failed targets"""
        unsearched = global_map.get_unsearched_cells()
        if not unsearched:
            return None
        
        # Filter out cells that are currently occupied by other robots or previously failed
        available_cells = []
        for pos in unsearched:
            if (not global_map.is_position_occupied(pos, exclude_agent=self.id) and 
                pos not in self.failed_targets):
                available_cells.append(pos)
        
        if not available_cells:
            # If no available cells, clear failed targets and try again
            if self.failed_targets:
                print(f"Tick {global_map.tick}: {self.id} clearing failed targets to retry")
                self.failed_targets.clear()
                return self.find_next_search_target(global_map)
            return None
        
        # Use nearest-first strategy
        if self.search_strategy == "nearest_first":
            nearest = min(available_cells, key=lambda pos: self.manhattan_distance(self.pos, pos))
            return nearest
        
        return available_cells[0]  # Fallback
    
    def generate_safe_path_to_target(self, target: Tuple[int, int], global_map: GlobalMap) -> List[Tuple[int, int]]:
        """Generate path to target avoiding collision with other robots"""
        # If target is occupied, return empty path
        if global_map.is_position_occupied(target, exclude_agent=self.id):
            return []
        
        # Try direct horizontal-then-vertical path first
        path = self._try_horizontal_vertical_path(target, global_map)
        if path and path[-1] == target:
            return path
        
        # If direct path fails, try vertical-then-horizontal
        path = self._try_vertical_horizontal_path(target, global_map)
        if path and path[-1] == target:
            return path
        
        # If both fail, try to get as close as possible with one step
        adjacent_cells = global_map.get_adjacent_cells(self.pos)
        for next_pos in adjacent_cells:
            if not global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                # Move one step closer to target
                if (abs(next_pos[0] - target[0]) + abs(next_pos[1] - target[1]) < 
                    abs(self.pos[0] - target[0]) + abs(self.pos[1] - target[1])):
                    return [next_pos]
        
        # If completely blocked, return empty path
        return []
    
    def _try_horizontal_vertical_path(self, target: Tuple[int, int], global_map: GlobalMap) -> List[Tuple[int, int]]:
        """Try horizontal-first then vertical path"""
        path = []
        current_x, current_y = self.pos
        target_x, target_y = target
        
        # Move horizontally first
        if current_x < target_x:
            for x in range(current_x + 1, target_x + 1):
                next_pos = (x, current_y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        elif current_x > target_x:
            for x in range(current_x - 1, target_x - 1, -1):
                next_pos = (x, current_y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        
        # Move vertically from current horizontal position
        current_x = target_x  # We've moved horizontally
        if current_y < target_y:
            for y in range(current_y + 1, target_y + 1):
                next_pos = (current_x, y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        elif current_y > target_y:
            for y in range(current_y - 1, target_y - 1, -1):
                next_pos = (current_x, y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        
        return path
    
    def _try_vertical_horizontal_path(self, target: Tuple[int, int], global_map: GlobalMap) -> List[Tuple[int, int]]:
        """Try vertical-first then horizontal path"""
        path = []
        current_x, current_y = self.pos
        target_x, target_y = target
        
        # Move vertically first
        if current_y < target_y:
            for y in range(current_y + 1, target_y + 1):
                next_pos = (current_x, y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        elif current_y > target_y:
            for y in range(current_y - 1, target_y - 1, -1):
                next_pos = (current_x, y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        
        # Move horizontally from current vertical position
        current_y = target_y  # We've moved vertically
        if current_x < target_x:
            for x in range(current_x + 1, target_x + 1):
                next_pos = (x, current_y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        elif current_x > target_x:
            for x in range(current_x - 1, target_x - 1, -1):
                next_pos = (x, current_y)
                if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                    return path  # Return partial path if blocked
                path.append(next_pos)
        
        return path
    
    def step(self, global_map: GlobalMap) -> bool:
        """Execute one step of collaborative search behavior. Returns True if still active."""
        # Don't move until drone completes initial mapping
        if not global_map.initial_map_completed:
            return True
        
        # Check if current cell needs to be searched
        if not global_map.grid[self.pos]['searched']:
            global_map.mark_searched(self.id, self.pos)
            print(f"Tick {global_map.tick}: {self.id} searched cell {self.pos}")
        
        # If we're waiting due to blocking, decrement wait counter
        if self.wait_counter > 0:
            self.wait_counter -= 1
            print(f"Tick {global_map.tick}: {self.id} waiting... ({self.wait_counter} ticks remaining)")
            return True
        
        # If no current target or path is blocked/completed, find new target
        if (self.current_target is None or 
            self.path_index >= len(self.path_to_target) or
            global_map.grid[self.current_target]['searched']):
            
            self.current_target = self.find_next_search_target(global_map)
            if self.current_target is None:
                # No more unsearched cells - robot is done
                print(f"Tick {global_map.tick}: {self.id} completed search - no more targets")
                return False
            
            # Generate safe path to new target
            self.path_to_target = self.generate_safe_path_to_target(self.current_target, global_map)
            self.path_index = 0
            
            if not self.path_to_target:
                # Can't reach target - mark as failed and wait
                print(f"Tick {global_map.tick}: {self.id} cannot reach target {self.current_target}, marking as failed")
                self.failed_targets.add(self.current_target)
                self.current_target = None
                self.wait_counter = 3  # Wait 3 ticks before trying again
                return True
        
        # Move one step along path if possible
        if self.path_index < len(self.path_to_target):
            next_pos = self.path_to_target[self.path_index]
            
            # Double-check that next position is not occupied (real-time collision avoidance)
            if global_map.is_position_occupied(next_pos, exclude_agent=self.id):
                # Path is blocked, wait a bit then replan
                print(f"Tick {global_map.tick}: {self.id} path blocked at {next_pos}, waiting...")
                self.wait_counter = 2  # Wait 2 ticks
                self.current_target = None  # Force replanning
                return True
            
            # Move to next position
            self.move_to(next_pos, global_map)
            self.path_index += 1
            
            # Check if reached target
            if next_pos == self.current_target:
                global_map.mark_searched(self.id, self.current_target)
                print(f"Tick {global_map.tick}: {self.id} searched target cell {self.current_target}")
                self.current_target = None
        
        return True
    


class ResQoUnitySimulation:
    """Main simulation controller with animation"""
    
    def __init__(self, grid_size: int = 10, fps: int = 10, speed: int = 1, headless: bool = False):
        self.grid_size = grid_size
        self.fps = fps
        self.speed = speed  # Steps per frame
        self.headless = headless
        
        # Initialize components
        self.global_map = GlobalMap(grid_size)
        self.drone = Drone(grid_size)
        
        # Dogs will be placed randomly after drone completes mapping
        self.dog1 = None
        self.dog2 = None
        self.agents = [self.drone]
        
        # Track if dogs have been deployed
        self.dogs_deployed = False
        
        # Store start positions for visualization
        self.dog_start_positions = {}
        
        # Animation setup
        if not headless:
            self.fig, self.ax = plt.subplots(figsize=(12, 10))
            self.setup_plot()
    
    def _deploy_dogs_randomly(self):
        """Deploy dogs to random positions after drone completes mapping"""
        import random
        
        # Get all valid positions
        all_positions = [(x, y) for x in range(self.grid_size) for y in range(self.grid_size)]
        
        # Remove drone's current position
        if self.drone.pos in all_positions:
            all_positions.remove(self.drone.pos)
        
        # Randomly select 2 different positions for the dogs
        if len(all_positions) >= 2:
            selected_positions = random.sample(all_positions, 2)
            
            # Create and deploy dogs
            self.dog1 = Dog("dog_1", selected_positions[0])
            self.dog2 = Dog("dog_2", selected_positions[1])
            
            # Store start positions for visualization
            self.dog_start_positions["dog_1"] = selected_positions[0]
            self.dog_start_positions["dog_2"] = selected_positions[1]
            
            # Add to agents list
            self.agents = [self.drone, self.dog1, self.dog2]
            
            print(f"Tick {self.global_map.tick}: Dog-1 deployed to {selected_positions[0]}")
            print(f"Tick {self.global_map.tick}: Dog-2 deployed to {selected_positions[1]}")
            
            # Mark initial positions in global map
            self.global_map.mark_traversal(self.dog1.id, self.dog1.pos)
            self.global_map.mark_traversal(self.dog2.id, self.dog2.pos)
            
            self.dogs_deployed = True
        else:
            print(f"Error: Not enough space to deploy dogs!")
    
    def setup_plot(self):
        """Initialize matplotlib plot elements"""
        self.ax.set_xlim(-0.5, self.grid_size - 0.5)
        self.ax.set_ylim(-0.5, self.grid_size - 0.5)
        self.ax.set_aspect('equal')
        
        # Set up proper grid lines at cell boundaries
        self.ax.set_xticks(range(self.grid_size))
        self.ax.set_yticks(range(self.grid_size))
        self.ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        
        # Add minor grid lines at cell boundaries
        minor_ticks = [i - 0.5 for i in range(self.grid_size + 1)]
        self.ax.set_xticks(minor_ticks, minor=True)
        self.ax.set_yticks(minor_ticks, minor=True)
        self.ax.grid(True, which='minor', alpha=0.5, linestyle='-', linewidth=1)
        
        self.ax.set_xlabel('X Coordinate')
        self.ax.set_ylabel('Y Coordinate')
        
        # Initialize plot elements (will be updated in animation)
        self.drone_trail_plot, = self.ax.plot([], [], 'b-', alpha=0.3, linewidth=1, label='Drone trail')
        self.dog1_trail_plot, = self.ax.plot([], [], color='red', alpha=0.7, linewidth=3, label='Dog-1 trail')
        self.dog2_trail_plot, = self.ax.plot([], [], color='purple', alpha=0.7, linewidth=3, label='Dog-2 trail')
        
        self.drone_pos_plot, = self.ax.plot([], [], 'bs', markersize=8, label='Drone')
        self.dog1_pos_plot, = self.ax.plot([], [], 'rs', markersize=10, label='Dog-1')
        self.dog2_pos_plot, = self.ax.plot([], [], 'o', color='purple', markersize=10, markeredgecolor='black', markeredgewidth=1, label='Dog-2')
        
        # Start position markers (will be updated after deployment)
        self.start_markers_plot, = self.ax.plot([], [], 'k^', markersize=12, label='Start positions')
        
        # End position markers (will be updated when simulation completes)
        self.end_markers_plot, = self.ax.plot([], [], 'kv', markersize=12, label='End positions')
        
        # Searched markers (green dots) - will be updated
        self.searched_plot, = self.ax.plot([], [], 'go', markersize=6, alpha=0.7, label='Searched')
        
        # Text annotations for search order - will be updated
        self.search_order_texts = []
        
        # Legend
        self.ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
    
    def _update_search_order_annotations(self):
        """Update text annotations showing search order"""
        # Clear existing text annotations
        for text in self.search_order_texts:
            text.remove()
        self.search_order_texts.clear()
        
        # Add new text annotations for searched cells
        if self.global_map.search_order:
            for pos, (order_num, agent_id) in self.global_map.search_order.items():
                x, y = pos
                
                # Choose color based on which agent searched the cell
                if agent_id == 'dog_1':
                    color = 'red'
                elif agent_id == 'dog_2':
                    color = 'purple'
                else:
                    color = 'blue'  # fallback for drone (shouldn't happen)
                
                # Add text annotation slightly offset from the cell center
                text = self.ax.text(x + 0.25, y + 0.25, str(order_num), 
                                   fontsize=10, fontweight='bold', 
                                   color=color, ha='center', va='center',
                                   bbox=dict(boxstyle='round,pad=0.3', 
                                           facecolor='white', alpha=0.9, edgecolor=color, linewidth=2))
                self.search_order_texts.append(text)
    
    def get_phase_label(self) -> str:
        """Get current phase label"""
        if not self.global_map.perimeter_surveyed:
            return "Phase 1a: Perimeter survey..."
        elif not self.global_map.initial_map_completed:
            return "Phase 1b: Grid mapping..."
        elif not self.dogs_deployed:
            return "Phase 2a: Deploying search robots..."
        elif self.is_simulation_complete():
            return "✅ COMPLETE: All cells searched!"
        else:
            return "Phase 2b: Collaborative search..."
    
    def get_metrics_text(self) -> str:
        """Get current metrics for display"""
        search_coverage = self.global_map.get_coverage_percent()
        unsearched_remaining = len(self.global_map.get_unsearched_cells())
        searched_count = sum(1 for event in self.global_map.event_log if event.type == "Searched")
        
        return f"Grid: {self.grid_size}×{self.grid_size} | Search Coverage: {search_coverage:.1f}% | Unsearched: {unsearched_remaining} | Searched: {searched_count}"
    
    def update_animation(self, frame):
        """Animation update function called by matplotlib"""
        # Check if simulation is complete before stepping
        simulation_complete = self.is_simulation_complete()
        if simulation_complete and not hasattr(self, '_final_frame_rendered'):
            # Mark that we've rendered the final frame to keep it visible
            self._final_frame_rendered = True
            print("Simulation complete! Final visualization will remain visible.")
            print("Close the window to exit.")
        
        if simulation_complete and hasattr(self, '_final_frame_rendered'):
            # Keep showing the final state, don't execute more steps
            pass
        elif not simulation_complete:
            # Execute simulation steps
            for _ in range(self.speed):
                still_running = self.step_simulation()
                if not still_running:
                    break
        
        if self.headless:
            return []
        
        # Update plot elements
        # Drone trail and position
        if self.drone.trail:
            drone_x = [pos[0] for pos in self.drone.trail]
            drone_y = [pos[1] for pos in self.drone.trail]
            self.drone_trail_plot.set_data(drone_x, drone_y)
            self.drone_pos_plot.set_data([self.drone.pos[0]], [self.drone.pos[1]])
        
        # Dog trails and positions - only show after dogs are deployed
        if self.dogs_deployed and self.dog1 and self.dog2:
            if self.dog1.trail:
                dog1_x = [pos[0] for pos in self.dog1.trail]
                dog1_y = [pos[1] for pos in self.dog1.trail]
                self.dog1_trail_plot.set_data(dog1_x, dog1_y)
                self.dog1_pos_plot.set_data([self.dog1.pos[0]], [self.dog1.pos[1]])
            else:
                # Show dog position even if no trail yet (just deployed)
                self.dog1_pos_plot.set_data([self.dog1.pos[0]], [self.dog1.pos[1]])
            
            if self.dog2.trail:
                dog2_x = [pos[0] for pos in self.dog2.trail]
                dog2_y = [pos[1] for pos in self.dog2.trail]
                self.dog2_trail_plot.set_data(dog2_x, dog2_y)
                self.dog2_pos_plot.set_data([self.dog2.pos[0]], [self.dog2.pos[1]])
            else:
                # Show dog position even if no trail yet (just deployed)
                self.dog2_pos_plot.set_data([self.dog2.pos[0]], [self.dog2.pos[1]])
        else:
            # Hide dogs until they are deployed
            self.dog1_pos_plot.set_data([], [])
            self.dog2_pos_plot.set_data([], [])
            self.dog1_trail_plot.set_data([], [])
            self.dog2_trail_plot.set_data([], [])
        
        # Searched markers
        searched_positions = []
        for pos in self.global_map.grid:
            if self.global_map.grid[pos]['searched']:
                searched_positions.append(pos)
        
        if searched_positions:
            searched_x = [pos[0] for pos in searched_positions]
            searched_y = [pos[1] for pos in searched_positions]
            self.searched_plot.set_data(searched_x, searched_y)
        
        # Update search order text annotations
        self._update_search_order_annotations()
        
        # Start position markers
        if self.dog_start_positions:
            start_x = [pos[0] for pos in self.dog_start_positions.values()]
            start_y = [pos[1] for pos in self.dog_start_positions.values()]
            self.start_markers_plot.set_data(start_x, start_y)
        
        # End position markers (show when simulation is complete)
        if simulation_complete and self.dogs_deployed and self.dog1 and self.dog2:
            end_positions = [self.dog1.pos, self.dog2.pos]
            end_x = [pos[0] for pos in end_positions]
            end_y = [pos[1] for pos in end_positions]
            self.end_markers_plot.set_data(end_x, end_y)
        
        # Update title and subtitle
        phase_label = self.get_phase_label()
        metrics_text = self.get_metrics_text()
        self.ax.set_title(f"{phase_label}\n{metrics_text}", fontsize=12)
        
        # Since we're not using blitting, we don't need to return specific elements
        return []
    
    def step_simulation(self):
        """Execute one simulation step"""
        self.global_map.tick += 1
        
        # Deploy dogs randomly after initial mapping completes
        if self.global_map.initial_map_completed and not self.dogs_deployed:
            print(f"Tick {self.global_map.tick}: Initial mapping complete! Deploying search robots...")
            self._deploy_dogs_randomly()
            if self.dogs_deployed:
                print(f"Tick {self.global_map.tick}: Search robots starting collaborative search...")
        
        # Step all active agents
        for agent in self.agents:
            if agent.active:
                still_active = agent.step(self.global_map)
                if not still_active:
                    agent.active = False
        
        # Check if simulation is complete
        if self.is_simulation_complete():
            self.print_final_summary()
            return False
        
        return True
    
    def is_simulation_complete(self) -> bool:
        """Check if all objectives are complete"""
        return (self.global_map.initial_map_completed and 
                self.dogs_deployed and
                len(self.global_map.get_unsearched_cells()) == 0)
    
    def print_final_summary(self):
        """Print final simulation results"""
        print("\n" + "="*50)
        print("SIMULATION COMPLETE")
        print("="*50)
        
        # Calculate final metrics
        search_coverage_pct = self.global_map.get_coverage_percent()
        searched_count = sum(1 for event in self.global_map.event_log if event.type == "Searched")
        total_traversal_events = sum(1 for event in self.global_map.event_log if event.type == "Traversal")
        total_cells = self.grid_size * self.grid_size
        
        print(f"Search Coverage: {search_coverage_pct:.1f}% ({searched_count}/{total_cells} cells searched)")
        print(f"Total traversal events: {total_traversal_events}")
        print(f"Total ticks: {self.global_map.tick}")
        print(f"Total events logged: {len(self.global_map.event_log)}")
        
        # Validation checks
        print("\nValidation:")
        print(f"✓ Drone completed initial mapping: {self.global_map.initial_map_completed}")
        print(f"✓ Dogs deployed successfully: {self.dogs_deployed}")
        print(f"✓ All cells searched: {len(self.global_map.get_unsearched_cells()) == 0}")
        print(f"✓ Complete coverage achieved: {search_coverage_pct == 100.0}")
        print(f"✓ Expected searched cells ({total_cells}): {searched_count == total_cells}")
        
        # Print robot trails summary
        if self.dog1 and self.dog2:
            print(f"\nRobot Trail Summary:")
            print(f"Drone trail length: {len(self.drone.trail)}")
            print(f"Dog-1 trail length: {len(self.dog1.trail)}")
            print(f"Dog-2 trail length: {len(self.dog2.trail)}")
            print(f"Dog-1 start: {self.dog_start_positions.get('dog_1', 'Unknown')}, end: {self.dog1.pos}")
            print(f"Dog-2 start: {self.dog_start_positions.get('dog_2', 'Unknown')}, end: {self.dog2.pos}")
    
    def run(self):
        """Run the simulation"""
        if self.headless:
            # Headless mode - just run simulation steps
            print("Running headless simulation...")
            while not self.is_simulation_complete():
                self.step_simulation()
        else:
            # GUI mode with animation
            print("Starting animated simulation...")
            print("Close the window to exit.")
            
            # Mark initial positions as traversed (only drone initially)
            self.global_map.mark_traversal(self.drone.id, self.drone.pos)
            
            # Dogs will be deployed randomly after mapping completes
            print(f"Drone starting position: {self.drone.pos}")
            print(f"Dogs will be deployed to random positions after mapping completes")
            
            # Start animation (disable blitting for text annotations to work)
            self.anim = animation.FuncAnimation(
                self.fig, self.update_animation, 
                interval=1000//self.fps, blit=False, cache_frame_data=False,
                repeat=False
            )
            
            try:
                plt.show()
            except KeyboardInterrupt:
                print("\nSimulation interrupted by user.")
            finally:
                if hasattr(self, 'anim') and self.anim.event_source:
                    try:
                        self.anim.event_source.stop()
                    except:
                        pass
                plt.close('all')


def main():
    """Main entry point with CLI argument parsing"""
    parser = argparse.ArgumentParser(description="ResQoUnity POC v0 - Rescue simulation")
    parser.add_argument("-n", "--grid-size", type=int, default=10, help="Grid size (n×n, default: 10)")
    parser.add_argument("--fps", type=int, default=10, help="Animation FPS (default: 10)")
    parser.add_argument("--speed", type=int, default=1, help="Steps per frame (default: 1)")
    parser.add_argument("--no-gui", action="store_true", help="Run headless (no GUI)")
    
    args = parser.parse_args()
    
    # Validate grid size
    if args.grid_size < 3:
        print("Error: Grid size must be at least 3×3")
        return
    
    # Create and run simulation
    simulation = ResQoUnitySimulation(
        grid_size=args.grid_size,
        fps=args.fps,
        speed=args.speed, 
        headless=args.no_gui
    )
    
    simulation.run()


if __name__ == "__main__":
    main()

