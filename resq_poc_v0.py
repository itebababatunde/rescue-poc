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
    type: str  # "Traversal", "LifeFound", "Cleared"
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
                    'collapsed': False,
                    'visited_by': set(),
                    'life_found': False,
                    'cleared': False
                }
        
        # Seeded map content (scaled to grid size)
        self.collapsed_cells = self._generate_collapsed_cells()
        self.victims = self._generate_victims()
        
        # Mark collapsed cells in grid
        for pos in self.collapsed_cells:
            self.grid[pos]['collapsed'] = True
        
        # Global flags
        self.perimeter_surveyed = False
        self.grid_determined = False
        self.initial_map_completed = False
        
        # Event logging
        self.event_log: List[Event] = []
        self.tick = 0
    
    def _generate_collapsed_cells(self) -> set:
        """Generate collapsed cells based on grid size"""
        # Scale the number of collapsed cells based on grid size
        # For 10x10: 4 cells, scale proportionally
        num_collapsed = max(2, (self.size * self.size) // 25)  # ~4 for 10x10
        
        collapsed = set()
        import random
        random.seed(42)  # Deterministic for testing
        
        # Generate random collapsed cells
        while len(collapsed) < num_collapsed:
            x = random.randint(1, self.size - 2)  # Avoid edges
            y = random.randint(1, self.size - 2)
            collapsed.add((x, y))
        
        return collapsed
    
    def _generate_victims(self) -> set:
        """Generate victims as subset of collapsed cells"""
        # About half of collapsed cells have victims
        collapsed_list = list(self.collapsed_cells)
        import random
        random.seed(42)
        num_victims = max(1, len(collapsed_list) // 2)
        return set(random.sample(collapsed_list, num_victims))
    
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
    
    def mark_life_found(self, agent_id: str, pos: Tuple[int, int]):
        """Mark victim found at position"""
        if self.is_valid_pos(pos):
            self.grid[pos]['life_found'] = True
            event = Event("LifeFound", agent_id, pos, self.tick)
            self.event_log.append(event)
    
    def mark_cleared(self, agent_id: str, pos: Tuple[int, int]):
        """Mark collapsed cell as cleared (no victim)"""
        if self.is_valid_pos(pos):
            self.grid[pos]['cleared'] = True
            event = Event("Cleared", agent_id, pos, self.tick)
            self.event_log.append(event)
    
    def get_unresolved_collapsed_cells(self) -> Set[Tuple[int, int]]:
        """Get collapsed cells that haven't been searched yet"""
        unresolved = set()
        for pos in self.collapsed_cells:
            if not (self.grid[pos]['life_found'] or self.grid[pos]['cleared']):
                unresolved.add(pos)
        return unresolved
    
    def get_coverage_percent(self) -> float:
        """Calculate percentage of unique cells visited by any agent"""
        visited_count = 0
        for pos in self.grid:
            if len(self.grid[pos]['visited_by']) > 0:
                visited_count += 1
        return (visited_count / (self.size * self.size)) * 100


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
            return False
        
        # Move to next position in lawnmower path
        next_pos = self.lawnmower_path[self.path_index]
        self.move_to(next_pos, global_map)
        self.path_index += 1
        
        return True


class Dog(Agent):
    """Dog robot agent with search and rescue capabilities"""
    
    def __init__(self, agent_id: str, start_pos: Tuple[int, int], preference_region: str):
        super().__init__(agent_id, start_pos)
        self.preference_region = preference_region  # "upper_left" or "lower_right"
        self.current_target: Optional[Tuple[int, int]] = None
        self.target_path: List[Tuple[int, int]] = []
        self.path_index = 0
    
    def manhattan_distance(self, pos1: Tuple[int, int], pos2: Tuple[int, int]) -> int:
        """Calculate Manhattan distance between two positions"""
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def find_nearest_target(self, global_map: GlobalMap) -> Optional[Tuple[int, int]]:
        """Find nearest unresolved collapsed cell based on preference"""
        unresolved = global_map.get_unresolved_collapsed_cells()
        if not unresolved:
            return None
        
        # Apply preference filter
        if self.preference_region == "upper_left":
            # Prefer upper-left half (higher y values, lower x values)
            preferred = [pos for pos in unresolved if pos[1] >= 5 or pos[0] <= 4]
            if preferred:
                unresolved = preferred
        elif self.preference_region == "lower_right":
            # Prefer lower-right half (lower y values, higher x values)
            preferred = [pos for pos in unresolved if pos[1] <= 4 or pos[0] >= 5]
            if preferred:
                unresolved = preferred
        
        # Find nearest by Manhattan distance
        nearest = min(unresolved, key=lambda pos: self.manhattan_distance(self.pos, pos))
        return nearest
    
    def generate_path_to_target(self, target: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Generate Manhattan path to target (horizontal first, then vertical)"""
        path = []
        current_x, current_y = self.pos
        target_x, target_y = target
        
        # Move horizontally first
        if current_x < target_x:
            for x in range(current_x + 1, target_x + 1):
                path.append((x, current_y))
        elif current_x > target_x:
            for x in range(current_x - 1, target_x - 1, -1):
                path.append((x, current_y))
        
        # Then move vertically
        current_y = path[-1][1] if path else current_y
        if current_y < target_y:
            for y in range(current_y + 1, target_y + 1):
                path.append((target_x, y))
        elif current_y > target_y:
            for y in range(current_y - 1, target_y - 1, -1):
                path.append((target_x, y))
        
        return path
    
    def step(self, global_map: GlobalMap) -> bool:
        """Execute one step of dog search behavior. Returns True if still active."""
        # Don't move until drone completes both perimeter survey and grid mapping
        if not global_map.initial_map_completed:
            return True
        
        # If no current target or target completed, find new target
        if self.current_target is None or self.path_index >= len(self.target_path):
            self.current_target = self.find_nearest_target(global_map)
            if self.current_target is None:
                # No more targets - dog is done
                return False
            
            # Generate path to new target
            self.target_path = self.generate_path_to_target(self.current_target)
            self.path_index = 0
            
            if not self.target_path:
                # Already at target
                self._handle_target_arrival(global_map)
                self.current_target = None
                return True
        
        # Move one step along path
        if self.path_index < len(self.target_path):
            next_pos = self.target_path[self.path_index]
            self.move_to(next_pos, global_map)
            self.path_index += 1
            
            # Check if reached target
            if next_pos == self.current_target:
                self._handle_target_arrival(global_map)
                self.current_target = None
        
        return True
    
    def _handle_target_arrival(self, global_map: GlobalMap):
        """Handle arrival at target collapsed cell"""
        # Check if cell was already processed by another dog
        if global_map.grid[self.current_target]['life_found'] or global_map.grid[self.current_target]['cleared']:
            print(f"Tick {global_map.tick}: {self.id} arrived at {self.current_target} but it was already processed")
            return
            
        if self.current_target in global_map.victims:
            global_map.mark_life_found(self.id, self.current_target)
            print(f"Tick {global_map.tick}: {self.id} found life at {self.current_target}!")
        else:
            global_map.mark_cleared(self.id, self.current_target)
            print(f"Tick {global_map.tick}: {self.id} cleared {self.current_target}")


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
        self.dog1 = Dog("dog_1", (0, grid_size - 1), "upper_left")
        self.dog2 = Dog("dog_2", (grid_size - 1, 0), "lower_right")
        self.agents = [self.drone, self.dog1, self.dog2]
        
        # Track if dogs have started moving
        self.dogs_started = False
        
        # Animation setup
        if not headless:
            self.fig, self.ax = plt.subplots(figsize=(12, 10))
            self.setup_plot()
    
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
        self.dog1_trail_plot, = self.ax.plot([], [], 'r-', alpha=0.3, linewidth=1, label='Dog-1 trail')
        self.dog2_trail_plot, = self.ax.plot([], [], 'orange', alpha=0.3, linewidth=1, label='Dog-2 trail')
        
        self.drone_pos_plot, = self.ax.plot([], [], 'bs', markersize=8, label='Drone')
        self.dog1_pos_plot, = self.ax.plot([], [], 'rs', markersize=10, label='Dog-1')
        self.dog2_pos_plot, = self.ax.plot([], [], 'o', color='orange', markersize=10, markeredgecolor='black', markeredgewidth=1, label='Dog-2')
        
        # Collapsed cells (purple hollow squares)
        collapsed_x = [pos[0] for pos in self.global_map.collapsed_cells]
        collapsed_y = [pos[1] for pos in self.global_map.collapsed_cells]
        self.collapsed_plot, = self.ax.plot(collapsed_x, collapsed_y, 'ms', 
                                          markersize=12, fillstyle='none', 
                                          markeredgewidth=2, label='Collapsed cells')
        
        # Life found markers (green stars) - will be updated
        self.life_found_plot, = self.ax.plot([], [], 'g*', markersize=15, label='Life found')
        
        # Cleared markers (gray dots) - will be updated
        self.cleared_plot, = self.ax.plot([], [], 'ko', markersize=8, alpha=0.5, label='Cleared')
        
        # Legend
        self.ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
    
    def get_phase_label(self) -> str:
        """Get current phase label"""
        if not self.global_map.perimeter_surveyed:
            return "Phase 1a: Perimeter survey..."
        elif not self.global_map.initial_map_completed:
            return "Phase 1b: Grid mapping..."
        else:
            return "Phase 2: Ground search..."
    
    def get_metrics_text(self) -> str:
        """Get current metrics for display"""
        coverage = self.global_map.get_coverage_percent()
        collapsed_remaining = len(self.global_map.get_unresolved_collapsed_cells())
        life_found = sum(1 for event in self.global_map.event_log if event.type == "LifeFound")
        
        return f"Grid: {self.grid_size}×{self.grid_size} | Coverage: {coverage:.1f}% | Collapsed remaining: {collapsed_remaining} | Life found: {life_found}"
    
    def update_animation(self, frame):
        """Animation update function called by matplotlib"""
        # Check if simulation is complete before stepping
        if self.is_simulation_complete():
            if hasattr(self, 'anim') and self.anim.event_source:
                self.anim.event_source.stop()
            return []
        
        # Execute simulation steps
        for _ in range(self.speed):
            still_running = self.step_simulation()
            if not still_running:
                if hasattr(self, 'anim') and self.anim.event_source:
                    self.anim.event_source.stop()
                return []
        
        if self.headless:
            return []
        
        # Update plot elements
        # Drone trail and position
        if self.drone.trail:
            drone_x = [pos[0] for pos in self.drone.trail]
            drone_y = [pos[1] for pos in self.drone.trail]
            self.drone_trail_plot.set_data(drone_x, drone_y)
            self.drone_pos_plot.set_data([self.drone.pos[0]], [self.drone.pos[1]])
        
        # Dog trails and positions - only show after initial mapping is complete
        if self.global_map.initial_map_completed:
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
            # Hide dogs until mapping is complete
            self.dog1_pos_plot.set_data([], [])
            self.dog2_pos_plot.set_data([], [])
            self.dog1_trail_plot.set_data([], [])
            self.dog2_trail_plot.set_data([], [])
        
        # Life found markers
        life_found_positions = []
        for pos in self.global_map.collapsed_cells:
            if self.global_map.grid[pos]['life_found']:
                life_found_positions.append(pos)
        
        if life_found_positions:
            life_x = [pos[0] for pos in life_found_positions]
            life_y = [pos[1] for pos in life_found_positions]
            self.life_found_plot.set_data(life_x, life_y)
        
        # Cleared markers
        cleared_positions = []
        for pos in self.global_map.collapsed_cells:
            if self.global_map.grid[pos]['cleared']:
                cleared_positions.append(pos)
        
        if cleared_positions:
            cleared_x = [pos[0] for pos in cleared_positions]
            cleared_y = [pos[1] for pos in cleared_positions]
            self.cleared_plot.set_data(cleared_x, cleared_y)
        
        # Update title and subtitle
        phase_label = self.get_phase_label()
        metrics_text = self.get_metrics_text()
        self.ax.set_title(f"{phase_label}\n{metrics_text}", fontsize=12)
        
        return [self.drone_trail_plot, self.dog1_trail_plot, self.dog2_trail_plot,
                self.drone_pos_plot, self.dog1_pos_plot, self.dog2_pos_plot,
                self.life_found_plot, self.cleared_plot]
    
    def step_simulation(self):
        """Execute one simulation step"""
        self.global_map.tick += 1
        
        # Check if dogs should start moving (first time initial mapping completes)
        if self.global_map.initial_map_completed and not self.dogs_started:
            self.dogs_started = True
            print(f"Tick {self.global_map.tick}: Initial mapping complete! Deploying dogs to starting positions...")
            print(f"Tick {self.global_map.tick}: Dog-1 deployed to {self.dog1.pos}")
            print(f"Tick {self.global_map.tick}: Dog-2 deployed to {self.dog2.pos}")
            print(f"Tick {self.global_map.tick}: Dogs starting ground search...")
            
            # Mark dog starting positions as traversed when they are deployed
            self.global_map.mark_traversal(self.dog1.id, self.dog1.pos)
            self.global_map.mark_traversal(self.dog2.id, self.dog2.pos)
        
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
                len(self.global_map.get_unresolved_collapsed_cells()) == 0)
    
    def print_final_summary(self):
        """Print final simulation results"""
        print("\n" + "="*50)
        print("SIMULATION COMPLETE")
        print("="*50)
        
        # Calculate final metrics
        coverage_pct = self.global_map.get_coverage_percent()
        life_found_count = sum(1 for event in self.global_map.event_log if event.type == "LifeFound")
        cleared_count = sum(1 for event in self.global_map.event_log if event.type == "Cleared")
        total_traversal_events = sum(1 for event in self.global_map.event_log if event.type == "Traversal")
        
        print(f"Coverage: {coverage_pct:.1f}% ({int(coverage_pct)} unique cells visited)")
        print(f"Life found: {life_found_count}")
        print(f"Cleared: {cleared_count}")
        print(f"Total traversal events: {total_traversal_events}")
        print(f"Total ticks: {self.global_map.tick}")
        print(f"Total events logged: {len(self.global_map.event_log)}")
        
        # Validation checks
        print("\nValidation:")
        print(f"✓ Drone completed lawnmower sweep: {self.global_map.initial_map_completed}")
        print(f"✓ All collapsed cells resolved: {len(self.global_map.get_unresolved_collapsed_cells()) == 0}")
        print(f"✓ Expected life found (2): {life_found_count == 2}")
        print(f"✓ Expected cleared (2): {cleared_count == 2}")
        print(f"✓ Minimum traversal events (≥100): {total_traversal_events >= 100}")
    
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
            
            # Dogs will only be marked and become visible after mapping completes
            print(f"Drone starting position: {self.drone.pos}")
            print(f"Dog-1 will deploy to: {self.dog1.pos}")
            print(f"Dog-2 will deploy to: {self.dog2.pos}")
            
            # Start animation
            self.anim = animation.FuncAnimation(
                self.fig, self.update_animation, 
                interval=1000//self.fps, blit=True, cache_frame_data=False,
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
