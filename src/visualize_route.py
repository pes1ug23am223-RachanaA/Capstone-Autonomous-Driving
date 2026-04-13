"""
Visualize route planning in CARLA
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import carla
import time
import random
from environment.route_planner import RoutePlanner
from utils import load_config


def visualize_route(duration: int = 60):
    """
    Visualize a planned route in CARLA.
    
    Args:
        duration: How long to display the route (seconds)
    """
    print("Connecting to CARLA...")
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    
    world = client.get_world()
    carla_map = world.get_map()
    
    print(f"Map: {carla_map.name}")
    
    # Get spawn points
    spawn_points = carla_map.get_spawn_points()
    print(f"Available spawn points: {len(spawn_points)}")
    
    if len(spawn_points) < 2:
        print("Not enough spawn points for route planning")
        return
    
    # Select random start and end
    start_idx = random.randint(0, len(spawn_points) - 1)
    end_idx = random.randint(0, len(spawn_points) - 1)
    
    # Ensure different points
    while end_idx == start_idx:
        end_idx = random.randint(0, len(spawn_points) - 1)
    
    start_location = spawn_points[start_idx].location
    end_location = spawn_points[end_idx].location
    
    print(f"\nPlanning route:")
    print(f"  Start: {start_idx} -> ({start_location.x:.1f}, {start_location.y:.1f})")
    print(f"  End:   {end_idx} -> ({end_location.x:.1f}, {end_location.y:.1f})")
    
    # Create route planner
    print("\nBuilding route...")
    route_planner = RoutePlanner(carla_map, sampling_resolution=2.0)
    
    # Plan route
    success = route_planner.plan_route(start_location, end_location)
    
    if not success:
        print("Route planning failed!")
        return
    
    print(f"✓ Route planned successfully")
    print(f"  Waypoints: {len(route_planner.route_waypoints)}")
    print(f"  Total length: {route_planner.total_length:.1f} m")
    
    # Visualize route
    print(f"\nVisualizing route for {duration} seconds...")
    debug = world.debug
    
    # Draw start and end
    debug.draw_point(
        start_location + carla.Location(z=1.0),
        size=0.3,
        color=carla.Color(0, 255, 0),  # Green
        life_time=duration
    )
    
    debug.draw_point(
        end_location + carla.Location(z=1.0),
        size=0.3,
        color=carla.Color(255, 0, 0),  # Red
        life_time=duration
    )
    
    # Draw route waypoints
    for i, wp in enumerate(route_planner.route_waypoints):
        loc = wp.transform.location + carla.Location(z=0.5)
        
        # Color gradient along route (blue -> yellow)
        progress = i / len(route_planner.route_waypoints)
        color = carla.Color(
            int(255 * progress),    # R
            int(255 * progress),    # G
            int(255 * (1-progress)) # B
        )
        
        debug.draw_point(loc, size=0.1, color=color, life_time=duration)
        
        # Draw arrows showing direction
        if i < len(route_planner.route_waypoints) - 1:
            next_loc = route_planner.route_waypoints[i+1].transform.location + carla.Location(z=0.5)
            debug.draw_arrow(loc, next_loc, thickness=0.05, 
                           arrow_size=0.1, color=color, life_time=duration)
    
    # Move spectator to view route
    spectator = world.get_spectator()
    
    # Position above the middle of the route
    mid_idx = len(route_planner.route_waypoints) // 2
    mid_wp = route_planner.route_waypoints[mid_idx]
    
    spectator_transform = carla.Transform(
        mid_wp.transform.location + carla.Location(z=50.0),
        carla.Rotation(pitch=-90, yaw=0)
    )
    spectator.set_transform(spectator_transform)
    
    print("\n✓ Route visualization active!")
    print("  Green point: Start")
    print("  Red point: Goal")
    print("  Blue->Yellow: Route progression")
    print(f"\nDisplaying for {duration} seconds...")
    print("(Spectator camera moved to overhead view)")
    
    # Keep alive
    time.sleep(duration)
    
    print("\nDone!")


def test_frenet_projection():
    """Test Frenet frame projection."""
    print("\nTesting Frenet projection...")
    
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    
    world = client.get_world()
    carla_map = world.get_map()
    
    # Get spawn points
    spawn_points = carla_map.get_spawn_points()
    
    if len(spawn_points) < 2:
        print("Not enough spawn points")
        return
    
    # Plan route
    route_planner = RoutePlanner(carla_map)
    start_location = spawn_points[0].location
    end_location = spawn_points[10].location
    
    success = route_planner.plan_route(start_location, end_location)
    
    if not success:
        print("Route planning failed")
        return
    
    # Test projection at various points along route
    print("\nTesting projection at route waypoints:")
    print("="*60)
    print(f"{'Index':>5} {'s (m)':>10} {'d (m)':>10} {'θ_err (deg)':>15} {'κ (1/m)':>12}")
    print("="*60)
    
    for i in range(0, len(route_planner.route_waypoints), 10):
        wp = route_planner.route_waypoints[i]
        
        # Project to Frenet
        s, d, vs, theta_err = route_planner.project_to_frenet(
            wp.transform.location,
            carla.Vector3D(10.0, 0.0, 0.0),  # Mock velocity
            prev_s=0.0
        )
        
        # Get curvature
        kappa = route_planner.get_upcoming_curvature(s, lookahead=10.0)
        
        print(f"{i:5d} {s:10.2f} {d:10.4f} {theta_err*57.3:15.2f} {kappa:12.6f}")
    
    print("="*60)
    print("✓ Frenet projection test completed")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Visualize CARLA route planning')
    parser.add_argument('--duration', type=int, default=60, 
                       help='Display duration (seconds)')
    parser.add_argument('--test-frenet', action='store_true',
                       help='Test Frenet projection')
    
    args = parser.parse_args()
    
    try:
        if args.test_frenet:
            test_frenet_projection()
        else:
            visualize_route(duration=args.duration)
    
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
