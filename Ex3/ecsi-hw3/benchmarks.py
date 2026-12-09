"""Ten minimization benchmarks from the ECSI HW1 lecture slides.

Reused verbatim from HW1 (Ex1/ecsi-hw1/src/benchmarks.py); only this line was added.

The public object is a small record per function. `Benchmark.evaluate` accepts
either one point of shape (n,) and returns a float, or a batch of shape (pop, n)
and returns an array of shape (pop,). The batch path is fully vectorized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

VARIABLE_DIMENSIONS = (10, 30, 50)

# Exact values, not the rounded displays in the prompt. The tests use the
# tolerances required by the assignment.
SCHWEFEL_2_26_F_STAR_PER_VARIABLE = -418.9828872724338
SCHWEFEL_2_26_OPTIMUM = 420.9687462275036
SIX_HUMP_CAMEL_F_STAR = -1.031628453489877
SIX_HUMP_CAMEL_OPTIMA = (
    np.array([0.0898420131, -0.7126564030]),
    np.array([-0.0898420131, 0.7126564030]),
)


def _sphere(x: np.ndarray) -> np.ndarray:
    return np.sum(x * x, axis=1)


def _schwefel_1_2(x: np.ndarray) -> np.ndarray:
    # The inner sum over j <= i is a prefix sum. Squaring the prefix sums is
    # the whole function; there is no separate sum of squares of x.
    return np.sum(np.cumsum(x, axis=1) ** 2, axis=1)


def _rosenbrock(x: np.ndarray) -> np.ndarray:
    return np.sum(
        100.0 * (x[:, 1:] - x[:, :-1] ** 2) ** 2 + (x[:, :-1] - 1.0) ** 2,
        axis=1,
    )


def _step(x: np.ndarray) -> np.ndarray:
    return np.sum(np.floor(x + 0.5) ** 2, axis=1)


def _schwefel_2_26(x: np.ndarray) -> np.ndarray:
    # abs is required because the domain includes negative x and sqrt would
    # otherwise produce NaN. The sine argument is sqrt(|x|), not |sqrt(x)|.
    return np.sum(-x * np.sin(np.sqrt(np.abs(x))), axis=1)


def _rastrigin(x: np.ndarray) -> np.ndarray:
    return np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x) + 10.0, axis=1)


def _ackley(x: np.ndarray) -> np.ndarray:
    root_mean_square = np.sqrt(np.mean(x * x, axis=1))
    mean_cosine = np.mean(np.cos(2.0 * np.pi * x), axis=1)
    return (
        -20.0 * np.exp(-0.2 * root_mean_square)
        - np.exp(mean_cosine)
        + 20.0
        + np.e
    )


def _griewank(x: np.ndarray) -> np.ndarray:
    # i runs from 1 in the formula. The denominator is sqrt(i), not sqrt(i+1).
    i = np.arange(1, x.shape[1] + 1, dtype=float)
    return np.sum(x * x, axis=1) / 4000.0 - np.prod(np.cos(x / np.sqrt(i)), axis=1) + 1.0


def penalty_term(x: np.ndarray, a: float, k: float, m: float) -> np.ndarray:
    """The piecewise penalty u(x, a, k, m) from F12, per coordinate."""
    values = np.asarray(x, dtype=float)
    penalty = np.zeros_like(values)
    above = values > a
    below = values < -a
    penalty[above] = k * (values[above] - a) ** m
    penalty[below] = k * (-values[below] - a) ** m
    return penalty


def _penalized_1(x: np.ndarray) -> np.ndarray:
    n = x.shape[1]
    y = 1.0 + (x + 1.0) / 4.0
    term_1 = 10.0 * np.sin(np.pi * y[:, 0]) ** 2
    term_2 = np.sum(
        (y[:, :-1] - 1.0) ** 2
        * (1.0 + 10.0 * np.sin(np.pi * y[:, 1:]) ** 2),
        axis=1,
    )
    term_3 = (y[:, -1] - 1.0) ** 2
    return (np.pi / n) * (term_1 + term_2 + term_3) + np.sum(
        penalty_term(x, 10.0, 100.0, 4.0), axis=1
    )


def _six_hump_camel(x: np.ndarray) -> np.ndarray:
    x_1 = x[:, 0]
    x_2 = x[:, 1]
    return (
        4.0 * x_1**2
        - 2.1 * x_1**4
        + x_1**6 / 3.0
        + x_1 * x_2
        - 4.0 * x_2**2
        + 4.0 * x_2**4
    )


def _zero_star(n: int) -> float:
    return 0.0


def _schwefel_2_26_star(n: int) -> float:
    return SCHWEFEL_2_26_F_STAR_PER_VARIABLE * n


def _six_hump_camel_star(n: int) -> float:
    if n != 2:
        raise ValueError(f"F16 is defined only for n=2, got n={n}")
    return SIX_HUMP_CAMEL_F_STAR


def _zero_optimum(n: int) -> tuple[np.ndarray, ...]:
    return (np.zeros(n),)


def _one_optimum(n: int) -> tuple[np.ndarray, ...]:
    return (np.ones(n),)


def _minus_one_optimum(n: int) -> tuple[np.ndarray, ...]:
    return (-np.ones(n),)


def _schwefel_2_26_optimum(n: int) -> tuple[np.ndarray, ...]:
    return (np.full(n, SCHWEFEL_2_26_OPTIMUM),)


def _six_hump_camel_optima(n: int) -> tuple[np.ndarray, ...]:
    if n != 2:
        raise ValueError(f"F16 is defined only for n=2, got n={n}")
    return tuple(point.copy() for point in SIX_HUMP_CAMEL_OPTIMA)


@dataclass(frozen=True)
class Benchmark:
    id: str
    name: str
    lo: float
    hi: float
    fixed_dimension: int | None
    function: Callable[[np.ndarray], np.ndarray]
    f_star_fn: Callable[[int], float]
    optima_fn: Callable[[int], tuple[np.ndarray, ...]]
    modality: str
    separable: bool
    optimum_location: str

    @property
    def optimum_at_center(self) -> bool:
        return self.optimum_location == "center"

    def dimensions(self) -> tuple[int, ...]:
        if self.fixed_dimension is not None:
            return (self.fixed_dimension,)
        return VARIABLE_DIMENSIONS

    def bounds(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        self._check_dimension(n)
        return np.full(n, self.lo), np.full(n, self.hi)

    def f_star(self, n: int) -> float:
        self._check_dimension(n)
        return float(self.f_star_fn(n))

    def optima(self, n: int) -> tuple[np.ndarray, ...]:
        self._check_dimension(n)
        points = self.optima_fn(n)
        for point in points:
            if point.shape != (n,):
                raise ValueError(f"{self.id}: optimum has shape {point.shape}, expected {(n,)}")
        return points

    def evaluate(self, x: np.ndarray) -> float | np.ndarray:
        values = np.asarray(x, dtype=float)
        if values.ndim == 1:
            values = values[None, :]
            self._check_dimension(values.shape[1])
            return float(self.function(values)[0])
        if values.ndim == 2:
            self._check_dimension(values.shape[1])
            return self.function(values)
        raise ValueError(f"{self.id}: expected a point (n,) or a batch (pop, n), got shape {values.shape}")

    def _check_dimension(self, n: int) -> None:
        if self.fixed_dimension is not None and n != self.fixed_dimension:
            raise ValueError(f"{self.id} is defined only for n={self.fixed_dimension}, got n={n}")
        if n < 1:
            raise ValueError(f"{self.id}: n must be positive, got {n}")


BENCHMARKS: dict[str, Benchmark] = {
    "F1": Benchmark(
        id="F1",
        name="Sphere",
        lo=-100.0,
        hi=100.0,
        fixed_dimension=None,
        function=_sphere,
        f_star_fn=_zero_star,
        optima_fn=_zero_optimum,
        modality="unimodal",
        separable=True,
        optimum_location="center",
    ),
    "F3": Benchmark(
        id="F3",
        name="Schwefel 1.2",
        lo=-100.0,
        hi=100.0,
        fixed_dimension=None,
        function=_schwefel_1_2,
        f_star_fn=_zero_star,
        optima_fn=_zero_optimum,
        modality="unimodal",
        separable=False,
        optimum_location="center",
    ),
    "F5": Benchmark(
        id="F5",
        name="Rosenbrock",
        lo=-30.0,
        hi=30.0,
        fixed_dimension=None,
        function=_rosenbrock,
        f_star_fn=_zero_star,
        optima_fn=_one_optimum,
        modality="unimodal",
        separable=False,
        optimum_location="off_center",
    ),
    "F6": Benchmark(
        id="F6",
        name="Step",
        lo=-100.0,
        hi=100.0,
        fixed_dimension=None,
        function=_step,
        f_star_fn=_zero_star,
        optima_fn=_zero_optimum,
        modality="unimodal",
        separable=True,
        optimum_location="center",
    ),
    "F8": Benchmark(
        id="F8",
        name="Schwefel 2.26",
        lo=-500.0,
        hi=500.0,
        fixed_dimension=None,
        function=_schwefel_2_26,
        f_star_fn=_schwefel_2_26_star,
        optima_fn=_schwefel_2_26_optimum,
        modality="multimodal",
        separable=True,
        optimum_location="off_center",
    ),
    "F9": Benchmark(
        id="F9",
        name="Rastrigin",
        lo=-5.12,
        hi=5.12,
        fixed_dimension=None,
        function=_rastrigin,
        f_star_fn=_zero_star,
        optima_fn=_zero_optimum,
        modality="multimodal",
        separable=True,
        optimum_location="center",
    ),
    "F10": Benchmark(
        id="F10",
        name="Ackley",
        lo=-32.0,
        hi=32.0,
        fixed_dimension=None,
        function=_ackley,
        f_star_fn=_zero_star,
        optima_fn=_zero_optimum,
        modality="multimodal",
        separable=False,
        optimum_location="center",
    ),
    "F11": Benchmark(
        id="F11",
        name="Griewank",
        lo=-600.0,
        hi=600.0,
        fixed_dimension=None,
        function=_griewank,
        f_star_fn=_zero_star,
        optima_fn=_zero_optimum,
        modality="multimodal",
        separable=False,
        optimum_location="center",
    ),
    "F12": Benchmark(
        id="F12",
        name="Penalized 1",
        lo=-50.0,
        hi=50.0,
        fixed_dimension=None,
        function=_penalized_1,
        f_star_fn=_zero_star,
        optima_fn=_minus_one_optimum,
        modality="multimodal",
        separable=False,
        optimum_location="off_center",
    ),
    "F16": Benchmark(
        id="F16",
        name="Six-hump camel",
        lo=-5.0,
        hi=5.0,
        fixed_dimension=2,
        function=_six_hump_camel,
        f_star_fn=_six_hump_camel_star,
        optima_fn=_six_hump_camel_optima,
        modality="multimodal",
        separable=False,
        optimum_location="near_center",
    ),
}


def all_benchmarks() -> tuple[Benchmark, ...]:
    return tuple(BENCHMARKS.values())


def get_benchmark(benchmark_id: str) -> Benchmark:
    if benchmark_id not in BENCHMARKS:
        raise KeyError(f"Unknown benchmark {benchmark_id!r}; known: {sorted(BENCHMARKS)}")
    return BENCHMARKS[benchmark_id]
