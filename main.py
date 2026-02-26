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

from dataclasses import dataclass
from typing import List

import matplotlib.pyplot as plt
import numpy as np

from motor_model import DCMotorParams, FirstOrderDCMotor
from pid import PIDController


# ================================================================
# Configuration (tune these for experimentation)
# ================================================================

# PID gains
KP: float = 0.005
KI: float = 0.02
KD: float = 0.0005

# Simulation timing
DT: float = 0.001  # [s] timestep
SIM_TIME: float = 2.0  # [s] total simulation time

# Motor / control configuration
TARGET_SPEED_RPM: float = 1500.0  # constant setpoint

# Optional limits to represent actuator saturation and anti-windup
CONTROL_OUTPUT_LIMITS: tuple[float | None, float | None] = (-5.0, 5.0)
INTEGRAL_LIMITS: tuple[float | None, float | None] = (-2000.0, 2000.0)


@dataclass
class SimulationResult:
    time: np.ndarray
    setpoint_rpm: np.ndarray
    speed_rpm: np.ndarray
    error: np.ndarray
    control_signal: np.ndarray


def run_simulation() -> SimulationResult:
    """Run the closed-loop PID + DC motor simulation."""
    num_steps = int(SIM_TIME / DT)
    time = np.linspace(0.0, SIM_TIME, num_steps)

    # Constant setpoint vector (can be made time-varying for step tests)
    setpoint_rpm = np.full_like(time, TARGET_SPEED_RPM)

    # Model and controller
    motor = FirstOrderDCMotor(params=DCMotorParams(), dt=DT)
    controller = PIDController(
        kp=KP,
        ki=KI,
        kd=KD,
        dt=DT,
        output_limits=CONTROL_OUTPUT_LIMITS,
        integral_limits=INTEGRAL_LIMITS,
    )

    # Preallocate arrays for logging
    speed_log: List[float] = []
    error_log: List[float] = []
    control_log: List[float] = []

    motor.reset(initial_speed_rpm=0.0)
    controller.reset()

    for k in range(num_steps):
        current_speed = motor.speed_rpm
        current_setpoint = setpoint_rpm[k]

        # Compute control voltage / duty-cycle command
        control = controller.update(setpoint=current_setpoint, measurement=current_speed)

        # Advance the motor one timestep
        new_speed = motor.step(control)

        # Log data
        error = current_setpoint - new_speed
        speed_log.append(new_speed)
        error_log.append(error)
        control_log.append(control)

    speed_rpm = np.array(speed_log)
    error = np.array(error_log)
    control_signal = np.array(control_log)

    return SimulationResult(
        time=time,
        setpoint_rpm=setpoint_rpm,
        speed_rpm=speed_rpm,
        error=error,
        control_signal=control_signal,
    )


def plot_results(result: SimulationResult) -> None:
    """Plot target vs actual RPM and error vs time."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Speed plot
    ax1.plot(result.time, result.setpoint_rpm, "k--", label="Target speed (RPM)")
    ax1.plot(result.time, result.speed_rpm, "b", label="Actual speed (RPM)")
    ax1.set_ylabel("Speed [RPM]")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(loc="best")
    ax1.set_title("DC Motor Speed Control with PID")

    # Error plot
    ax2.plot(result.time, result.error, "r", label="Speed error (RPM)")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Error [RPM]")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="best")

    plt.tight_layout()
    plt.show()


def main() -> None:
    result = run_simulation()
    final_speed = result.speed_rpm[-1]
    print(f"Final speed: {final_speed:.1f} RPM (target {TARGET_SPEED_RPM:.1f} RPM)")
    plot_results(result)


if __name__ == "__main__":
    main()

