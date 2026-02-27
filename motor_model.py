from dataclasses import dataclass


@dataclass
class DCMotorParams:
    """
    First-order DC motor speed model parameters.

    The continuous-time model is:
        dω/dt = (-ω + K_t * u) / τ

    where:
        - ω is the angular speed (rad/s or RPM)
        - u is the control input (e.g. armature voltage, normalized)
        - K_t is the static gain (speed per unit input)
        - τ is the mechanical time constant

    For this project we work directly in RPM for readability.
    """

    tau: float = 0.2  # [s] time constant (how fast the motor responds)
    k_t: float = 3000.0  # [RPM / input_unit] steady-state gain


class FirstOrderDCMotor:
    """
    Simple first-order DC motor model in discrete time.

    Uses forward Euler integration with fixed timestep `dt`.
    """

    def __init__(self, params: DCMotorParams, dt: float) -> None:
        self.params = params
        self.dt = dt
        self.speed_rpm = 0.0

    def reset(self, initial_speed_rpm: float = 0.0) -> None:
        """Reset the motor speed."""
        self.speed_rpm = initial_speed_rpm

    def step(self, control_input: float, disturbance: float = 0.0) -> float:
        """
        Advance the motor model by one timestep.

        `control_input` can be thought of as a normalized voltage command
        or duty cycle. In a more detailed model this would be limited to
        [0, 1] or a voltage range, but here we allow a wider range and
        optionally clamp at the controller level.
        """
        tau = self.params.tau
        k_t = self.params.k_t

        # Continuous-time first-order dynamics with optional disturbance:
        # dω/dt = (-ω + K_t * u + d) / τ
        domega_dt = (-self.speed_rpm + k_t * control_input + disturbance) / tau

        # Discretize using Euler integration
        self.speed_rpm += domega_dt * self.dt
        return self.speed_rpm

