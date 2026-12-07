"""1D1V Electrostatic Particle-In-Cell (PIC) Library."""

from .solver import (
    deposit_charge_shape,
    interpolate_field_shape,
    solve_field_fft,
    solve_potential_fft,
)
from .initializers import (
    ParticleState,
    init_initial_two_beams,
    init_quiet_maxwellian,
    init_random_thermal,
    init_two_stream_eigenmode,
    init_bump_on_tail,
    init_cold_plasma,
    init_warm_maxwellian,
    init_two_stream,
)
from .engine import SimulationConfig, SimulationResult, run_pic_simulation
from .diagnostics import (
    extract_peak_frequency,
    extract_linear_growth,
    solve_bump_on_tail_dispersion,
    solve_vlasov_dispersion,
    vlasov_dispersion_twostream,
    measure_omega_fft,
    fit_exponential_rate,
    solve_bohm_gross_dispersion,
    solve_landau_damping_rate,
)

__all__ = [
    "deposit_charge_shape",
    "interpolate_field_shape",
    "solve_field_fft",
    "solve_potential_fft",
    "ParticleState",
    "init_initial_two_beams",
    "init_quiet_maxwellian",
    "init_random_thermal",
    "init_two_stream_eigenmode",
    "init_bump_on_tail",
    "init_cold_plasma",
    "init_warm_maxwellian",
    "init_two_stream",
    "SimulationConfig",
    "SimulationResult",
    "run_pic_simulation",
    "extract_peak_frequency",
    "extract_linear_growth",
    "solve_bump_on_tail_dispersion",
    "measure_omega_fft",
    "fit_exponential_rate",
    "solve_bohm_gross_dispersion",
    "solve_landau_damping_rate",
    "solve_vlasov_dispersion",
    "vlasov_dispersion_twostream"
]