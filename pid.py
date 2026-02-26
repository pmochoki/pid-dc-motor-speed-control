class PIDController:
    """
    Discrete-time PID controller.

    This implementation assumes a fixed simulation timestep `dt` and uses
    a simple rectangular rule for the integral term and a backward
    difference for the derivative term.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        dt: float,
        output_limits: tuple[float | None, float | None] = (None, None),
        integral_limits: tuple[float | None, float | None] = (None, None),
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.dt = dt

        self._integral = 0.0
        self._prev_error = 0.0
        self._first_update = True

        self.output_limits = output_limits
        self.integral_limits = integral_limits

    def reset(self) -> None:
        """Reset internal state (integral and derivative history)."""
        self._integral = 0.0
        self._prev_error = 0.0
        self._first_update = True

    def _apply_limits(self, value: float, limits: tuple[float | None, float | None]) -> float:
        lower, upper = limits
        if (lower is not None) and (value < lower):
            return lower
        if (upper is not None) and (value > upper):
            return upper
        return value

    def update(self, setpoint: float, measurement: float) -> float:
        """
        Compute the PID control output for the current timestep.

        - `setpoint`: desired value (e.g. target speed in RPM)
        - `measurement`: current process value (e.g. measured speed in RPM)
        """
        error = setpoint - measurement

        # Proportional term
        p = self.kp * error

        # Integral term (with optional clamping / anti-windup)
        self._integral += error * self.dt
        self._integral = self._apply_limits(self._integral, self.integral_limits)
        i = self.ki * self._integral

        # Derivative term (based on measurement error)
        if self._first_update:
            derivative = 0.0
            self._first_update = False
        else:
            derivative = (error - self._prev_error) / self.dt
        d = self.kd * derivative
        self._prev_error = error

        # Raw output
        output = p + i + d

        # Apply actuator limits, if any (e.g. voltage saturation)
        output = self._apply_limits(output, self.output_limits)
        return output

