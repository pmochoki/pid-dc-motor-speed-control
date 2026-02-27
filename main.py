"""
pid-dc-motor-speed-control
--------------------------

Simulate a first-order DC motor speed response controlled by a PID
controller. The script plots:

- target (setpoint) RPM vs. actual RPM
- control error vs. time

Tune the PID gains and basic simulation parameters in the
configuration section below.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np

from motor_model import DCMotorParams, FirstOrderDCMotor
from pid import PIDController


# ================================================================
# Configuration (tune these for experimentation)
# ================================================================

@dataclass
class Config:
    """
    High-level configuration for the simulation and controller.

    You can either:
    - Edit the defaults in DEFAULT_CONFIG below, or
    - Override values from the command line using arguments such as
      `--kp`, `--ki`, `--kd`, `--target`, etc.
    """

    kp: float = 0.005
    ki: float = 0.02
    kd: float = 0.0005

    dt: float = 0.001  # [s]
    sim_time: float = 2.0  # [s]

    target_speed_rpm: float = 1500.0

    # Scenario: "single_step" or "multi_step"
    scenario: str = "multi_step"

    # Whether to apply a brief load disturbance to the motor
    enable_disturbance: bool = True

    # Optional limits to represent actuator saturation and anti-windup
    control_output_limits: tuple[Optional[float], Optional[float]] = (-5.0, 5.0)
    integral_limits: tuple[Optional[float], Optional[float]] = (-2000.0, 2000.0)


DEFAULT_CONFIG = Config()


@dataclass
class SimulationResult:
    time: np.ndarray
    setpoint_rpm: np.ndarray
    speed_rpm: np.ndarray
    error: np.ndarray
    control_signal: np.ndarray
    disturbance: np.ndarray


def build_scenario(config: Config, time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Build the setpoint profile and optional disturbance profile.

    - For "single_step": a step from 0 RPM to target_speed_rpm at t = 0.2 s.
    - For "multi_step": 0 -> 1500 -> 1000 -> 2000 RPM sequence within sim_time.
    - Disturbance (if enabled): a short negative torque-like pulse that
      temporarily pulls the speed down, to demonstrate disturbance rejection.
    """
    setpoint = np.zeros_like(time)

    if config.scenario == "multi_step":
        # Times for step changes (as fractions of total simulation time)
        t1 = 0.2 * config.sim_time
        t2 = 0.5 * config.sim_time
        t3 = 0.75 * config.sim_time

        for i, t in enumerate(time):
            if t < t1:
                setpoint[i] = 0.0
            elif t < t2:
                setpoint[i] = 1500.0
            elif t < t3:
                setpoint[i] = 1000.0
            else:
                setpoint[i] = 2000.0
    else:
        # Single step at t = 0.2 s to the configured target
        step_time = 0.2 * config.sim_time
        for i, t in enumerate(time):
            setpoint[i] = 0.0 if t < step_time else config.target_speed_rpm

    # Disturbance profile
    disturbance = np.zeros_like(time)
    if config.enable_disturbance:
        # Apply a negative disturbance pulse around the middle of the simulation
        start = 0.45 * config.sim_time
        end = 0.55 * config.sim_time
        for i, t in enumerate(time):
            if start <= t <= end:
                disturbance[i] = -1500.0  # acts like a sudden load torque

    return setpoint, disturbance


def run_simulation(config: Config) -> SimulationResult:
    """Run the closed-loop PID + DC motor simulation."""
    num_steps = int(config.sim_time / config.dt)
    time = np.linspace(0.0, config.sim_time, num_steps)

    # Scenario profiles
    setpoint_rpm, disturbance_profile = build_scenario(config, time)

    # Model and controller
    motor = FirstOrderDCMotor(params=DCMotorParams(), dt=config.dt)
    controller = PIDController(
        kp=config.kp,
        ki=config.ki,
        kd=config.kd,
        dt=config.dt,
        output_limits=config.control_output_limits,
        integral_limits=config.integral_limits,
    )

    # Preallocate arrays for logging
    speed_log: List[float] = []
    error_log: List[float] = []
    control_log: List[float] = []
    disturbance_log: List[float] = []

    motor.reset(initial_speed_rpm=0.0)
    controller.reset()

    for k in range(num_steps):
        current_speed = motor.speed_rpm
        current_setpoint = setpoint_rpm[k]
        current_disturbance = disturbance_profile[k]

        # Compute control voltage / duty-cycle command
        control = controller.update(setpoint=current_setpoint, measurement=current_speed)

        # Advance the motor one timestep under load disturbance
        new_speed = motor.step(control, disturbance=current_disturbance)

        # Log data
        error = current_setpoint - new_speed
        speed_log.append(new_speed)
        error_log.append(error)
        control_log.append(control)
        disturbance_log.append(current_disturbance)

    speed_rpm = np.array(speed_log)
    error = np.array(error_log)
    control_signal = np.array(control_log)
    disturbance = np.array(disturbance_log)

    return SimulationResult(
        time=time,
        setpoint_rpm=setpoint_rpm,
        speed_rpm=speed_rpm,
        error=error,
        control_signal=control_signal,
        disturbance=disturbance,
    )


def plot_results(config: Config, result: SimulationResult) -> None:
    """Plot target vs actual RPM and error vs time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Speed plot
    ax1.plot(result.time, result.setpoint_rpm, "k--", label="Target speed (RPM)")
    ax1.plot(result.time, result.speed_rpm, "b", label="Actual speed (RPM)")
    ax1.set_ylabel("Speed [RPM]")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="best")
    ax1.set_title("DC Motor Speed Control with PID")

    # Annotate with controller gains and scenario information
    gain_text = f"Kp={config.kp:.4f}, Ki={config.ki:.4f}, Kd={config.kd:.4f}"
    scenario_text = f"Scenario: {config.scenario}"
    ax1.text(
        0.02,
        0.95,
        gain_text + "\n" + scenario_text,
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    # Error plot
    ax2.plot(result.time, result.error, "r", label="Speed error (RPM)")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Error [RPM]")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="best")

    plt.tight_layout()

    # Save figure to disk for portfolio use
    os.makedirs("results", exist_ok=True)
    output_path = os.path.join("results", "pid_dc_motor_response.png")
    fig.savefig(output_path, dpi=150)
    print(f"Saved plot to {output_path}")

    plt.show()


def parse_args() -> Config:
    """Parse optional command-line arguments to override defaults."""
    parser = argparse.ArgumentParser(description="PID-controlled DC motor speed simulation.")
    parser.add_argument("--kp", type=float, help="Proportional gain Kp")
    parser.add_argument("--ki", type=float, help="Integral gain Ki")
    parser.add_argument("--kd", type=float, help="Derivative gain Kd")
    parser.add_argument("--dt", type=float, help="Simulation timestep [s]")
    parser.add_argument("--sim-time", type=float, help="Total simulation time [s]")
    parser.add_argument("--target", type=float, help="Target speed [RPM] for single-step scenario")
    parser.add_argument(
        "--scenario",
        choices=["single_step", "multi_step"],
        help="Reference profile type (default: multi_step)",
    )
    parser.add_argument(
        "--no-disturbance",
        action="store_true",
        help="Disable load disturbance during the simulation.",
    )

    args = parser.parse_args()

    cfg = Config(**DEFAULT_CONFIG.__dict__)

    if args.kp is not None:
        cfg.kp = args.kp
    if args.ki is not None:
        cfg.ki = args.ki
    if args.kd is not None:
        cfg.kd = args.kd
    if args.dt is not None:
        cfg.dt = args.dt
    if args.sim_time is not None:
        cfg.sim_time = args.sim_time
    if args.target is not None:
        cfg.target_speed_rpm = args.target
    if args.scenario is not None:
        cfg.scenario = args.scenario
    if args.no_disturbance:
        cfg.enable_disturbance = False

    return cfg


def main() -> None:
    config = parse_args()
    result = run_simulation(config)
    final_speed = result.speed_rpm[-1]
    print(
        f"Final speed: {final_speed:.1f} RPM "
        f"(final reference {result.setpoint_rpm[-1]:.1f} RPM)",
    )
    plot_results(config, result)


if __name__ == "__main__":
    main()

