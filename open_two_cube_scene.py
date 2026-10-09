"""Open the two-cube Franka scene without executing any action."""

from isaaclab.app import AppLauncher


app_launcher = AppLauncher(headless=False, enable_cameras=False)
simulation_app = app_launcher.app


def main() -> None:
    import torch

    from simulation import create_two_cube_environment

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    environment = None

    try:
        print("Creating the two-cube Franka scene...", flush=True)
        environment = create_two_cube_environment(
            device=device,
            use_vision=False,
            record_video=False,
        )
        environment.reset()

        # Freeze the physics timeline after the initial scene is loaded.
        environment.unwrapped.sim.pause()
        print(
            "Scene loaded and paused. Close the Isaac Sim window to exit.",
            flush=True,
        )

        while simulation_app.is_running():
            simulation_app.update()
    finally:
        if environment is not None:
            environment.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
