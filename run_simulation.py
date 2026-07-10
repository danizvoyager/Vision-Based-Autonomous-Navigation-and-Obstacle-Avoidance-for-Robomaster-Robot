import argparse
import os
import sys

CURRENT_DIR = os.path.abspath(os.path.dirname(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

try:
    from config import CONTROL_DT, NAV_VIS_DEFAULT_ENABLED, NAV_VIS_SIM_WAIT_MS
    from planning.navigation_stack import NavigationStack
    from simulation.sim_world import SimulationWorld
    from visualization.navigation_overlay import NavigationVisualizer
except ImportError:  # pragma: no cover - package fallback
    from .config import CONTROL_DT, NAV_VIS_DEFAULT_ENABLED, NAV_VIS_SIM_WAIT_MS
    from .planning.navigation_stack import NavigationStack
    from .simulation.sim_world import SimulationWorld
    from .visualization.navigation_overlay import NavigationVisualizer


def _simulation_status_lines(step_idx, world, latest_step, obstacles):
    return [
        f"Step: {step_idx:03d}",
        f"Mode: {latest_step.risk_state}",
        f"Goal Dist: {world.distance_to_goal():.2f} m",
        f"Cmd: v={latest_step.v_cmd:.2f} m/s  w={latest_step.w_cmd:.2f} rad/s",
        f"Replanned: {latest_step.replanned}",
        f"Obstacles: {len(obstacles)} total  {sum(1 for obs in obstacles if obs.get('dynamic', False))} dynamic",
    ]


def run_navigation_simulation(
    max_steps: int = 260,
    dt: float = CONTROL_DT,
    verbose: bool = True,
    visualize: bool = NAV_VIS_DEFAULT_ENABLED,
):
    world = SimulationWorld(dt=dt)
    navigator = NavigationStack(dt=dt)
    visualizer = (
        NavigationVisualizer.from_costmap_bounds(
            navigator.map_fusion.planning_costmap.bounds,
            enabled=visualize,
        )
        if visualize
        else None
    )

    latest_step = None
    executed_steps = 0
    try:
        for step_idx in range(max_steps):
            obstacles = world.obstacle_snapshot()
            latest_step = navigator.step(world.pose, world.goal, obstacles)

            if visualizer is not None:
                keep_running = visualizer.show(
                    wait_ms=max(NAV_VIS_SIM_WAIT_MS, int(round(1000.0 * dt * 0.75))),
                    pose=latest_step.pose,
                    goal_xy=world.goal,
                    global_path=latest_step.global_path,
                    local_path=latest_step.local_path,
                    obstacles=obstacles,
                    path_history=world.path_history,
                    costmap_grid=navigator.map_fusion.planning_costmap.grid,
                    local_goal_xy=latest_step.local_goal_xy,
                    status_lines=_simulation_status_lines(step_idx, world, latest_step, obstacles),
                )
                if not keep_running:
                    break

            world.step(latest_step.v_cmd, latest_step.w_cmd)
            executed_steps += 1

            if verbose:
                print(
                    f"[SIM] step={step_idx:03d} "
                    f"pose=({world.pose[0]:.2f}, {world.pose[1]:.2f}, {world.pose[2]:.2f}) "
                    f"local=({latest_step.local_goal_xy[0]:.2f}, {latest_step.local_goal_xy[1]:.2f}) "
                    f"risk={latest_step.risk_state:<5} "
                    f"replan={str(latest_step.replanned):<5} "
                    f"v={latest_step.v_cmd:.2f} "
                    f"w={latest_step.w_cmd:.2f} "
                    f"d_goal={world.distance_to_goal():.2f}"
                )

            if world.distance_to_goal() <= navigator.goal_tol:
                break
    finally:
        if visualizer is not None:
            visualizer.close()

    return world.build_result(executed_steps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=260, help="Maximum control cycles to simulate.")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-step console logging.")
    parser.add_argument("--no-vis", action="store_true", help="Disable the top-down navigation overlay window.")
    args = parser.parse_args()

    result = run_navigation_simulation(
        max_steps=args.max_steps,
        verbose=not args.quiet,
        visualize=not args.no_vis,
    )
    print(
        "\n[SIM RESULT] "
        f"reached_goal={result.reached_goal} "
        f"steps={result.steps} "
        f"final_pose=({result.final_pose[0]:.2f}, {result.final_pose[1]:.2f}, {result.final_pose[2]:.2f}) "
        f"path_length={result.path_length_m:.2f}m "
        f"min_clearance={result.min_clearance_m:.2f}m"
    )


if __name__ == "__main__":
    main()
