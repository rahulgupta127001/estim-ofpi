"""
monte_carlo_pi.py
=================

Estimate the value of pi with a Monte Carlo simulation.

THE BIG IDEA
------------
Picture a 1 x 1 square with a quarter circle of radius 1 inside it
(the circle is centered on the bottom-left corner of the square).

    * Area of the square         = 1 * 1                = 1
    * Area of the quarter circle = (1/4) * pi * 1 * 1   = pi / 4

If we throw darts completely at random into the square, the fraction of
darts that land inside the quarter circle should be close to the ratio of
the two areas:

    (darts inside circle) / (total darts)  ~  pi / 4

Rearranging gives our estimate:

    pi  ~  4 * (darts inside circle) / (total darts)

WHAT THIS SCRIPT DOES
---------------------
1. Generates N random points inside the unit square.
2. Counts how many of them fall inside the quarter circle.
3. Estimates pi from that count.
4. Prints a short report and saves two plots:
     - a scatter plot of the points (inside vs. outside the circle)
     - a convergence plot (how the estimate approaches the true pi)

HOW TO RUN
----------
    python monte_carlo_pi.py                      # default settings
    python monte_carlo_pi.py --points 200000      # use 200,000 points
    python monte_carlo_pi.py --seed 42            # same result every run
    python monte_carlo_pi.py --show               # also open plot windows
    python monte_carlo_pi.py --help               # list all options
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Settings (constants you can safely tweak)
# ---------------------------------------------------------------------------

DEFAULT_POINTS = 1_000_000         # how many random points to simulate
DEFAULT_PLOT_POINTS = 5_000        # how many points to draw in the scatter plot
MAX_POINTS = 10_000_000            # safety limit so we do not run out of memory
CONVERGENCE_CHECKPOINTS = 2_000    # how many dots the convergence line has

# Each random point gives a "4 if inside, 0 if outside" score. Statistics tells
# us the standard deviation of one such score is sqrt(pi * (4 - pi)) = 1.642...
# After N points, the typical error of our estimate is therefore:
#
#       typical error  =  1.642 / sqrt(N)
#
# This is why the method converges slowly (see README.md for details).
PI_STD_PER_POINT = math.sqrt(math.pi * (4 - math.pi))


# ---------------------------------------------------------------------------
# Step 1: the simulation itself
# ---------------------------------------------------------------------------

def generate_random_points(n_points, rng):
    """Return two arrays (x, y) holding n_points random coordinates.

    Every coordinate is a random number between 0 and 1, so each (x, y) pair
    is a random point inside the 1 x 1 square.
    """
    x = rng.random(n_points)  # n_points random numbers in [0, 1)
    y = rng.random(n_points)
    return x, y


def is_inside_quarter_circle(x, y):
    """Return an array of True/False values: True where the point is inside.

    A point (x, y) is inside a circle of radius 1 centered at (0, 0) when its
    distance from the center is at most 1:   sqrt(x^2 + y^2) <= 1.
    Squaring both sides gives x^2 + y^2 <= 1, which avoids a slow square root.
    """
    return x**2 + y**2 <= 1.0


def estimate_pi(inside):
    """Estimate pi from an array of True/False 'is inside' values."""
    n_inside = np.count_nonzero(inside)  # True counts as 1, False as 0
    n_total = inside.size                # total number of points
    return 4.0 * n_inside / n_total      # pi ~ 4 * (inside / total)


# ---------------------------------------------------------------------------
# Step 2: helpers for the convergence plot and the console table
# ---------------------------------------------------------------------------

def make_sample_sizes(n_points):
    """Pick roughly evenly spaced checkpoints on a log scale (10, 11, ..., N).

    Plotting all N running estimates would be slow and unnecessary, so we only
    look at a couple of thousand checkpoints. A log scale gives us plenty of
    detail early on, when the estimate changes quickly.
    """
    start = min(10, n_points)  # skip the very first few (wildly noisy) points
    sizes = np.logspace(math.log10(start), math.log10(n_points),
                        num=CONVERGENCE_CHECKPOINTS)
    sizes = np.round(sizes).astype(np.int64)    # whole numbers of points
    sizes = np.clip(sizes, 1, n_points)         # stay within valid range
    return np.unique(sizes)                     # remove duplicates, sort


def running_pi_estimates(inside, sample_sizes):
    """Return the pi estimate we would have had after each checkpoint size.

    For example, if sample_sizes contains 1000, the matching estimate uses
    only the first 1000 points.
    """
    # cumulative_inside[i] = how many of the first (i + 1) points were inside
    cumulative_inside = np.cumsum(inside, dtype=np.int64)
    inside_counts = cumulative_inside[sample_sizes - 1]  # -1: arrays start at 0
    return 4.0 * inside_counts / sample_sizes


def print_report(inside, seed):
    """Print the final result and a small table showing how accuracy improves."""
    n_total = inside.size
    pi_estimate = estimate_pi(inside)
    error = abs(pi_estimate - math.pi)

    print()
    print("Monte Carlo estimation of pi")
    print("=" * 60)
    print(f"Random points simulated : {n_total:,}")
    print(f"Random seed             : {seed if seed is not None else 'random'}")
    print(f"Points inside circle    : {np.count_nonzero(inside):,}")
    print(f"Estimated pi            : {pi_estimate:.6f}")
    print(f"True pi                 : {math.pi:.6f}")
    print(f"Absolute error          : {error:.6f}")
    print(f"Typical error (1 sigma) : {PI_STD_PER_POINT / math.sqrt(n_total):.6f}")
    print()

    # Show the estimate after 10, 100, 1,000, ... points (and after all points).
    checkpoints = []
    power = 10
    while power <= n_total:
        checkpoints.append(power)
        power *= 10
    if not checkpoints or checkpoints[-1] != n_total:
        checkpoints.append(n_total)

    print("How the accuracy improves as we add more points:")
    print(f"{'Points':>12} {'Estimate':>10} {'Abs. error':>11} {'Typical error':>14}")
    print("-" * 60)
    for n in checkpoints:
        estimate = estimate_pi(inside[:n])  # use only the first n points
        print(f"{n:>12,} {estimate:>10.5f} {abs(estimate - math.pi):>11.5f} "
              f"{PI_STD_PER_POINT / math.sqrt(n):>14.5f}")
    print()


# ---------------------------------------------------------------------------
# Step 3: plotting
# ---------------------------------------------------------------------------

def plot_scatter(x, y, inside):
    """Plot A: random points colored by whether they landed inside the circle."""
    fig, ax = plt.subplots(figsize=(6.5, 6.5))

    # Boolean masks pick out only the points we want: inside, or NOT inside (~).
    ax.scatter(x[inside], y[inside], s=6, color="tab:blue",
               label="Inside circle")
    ax.scatter(x[~inside], y[~inside], s=6, color="tab:red",
               label="Outside circle")

    # Draw the quarter-circle boundary: points (cos t, sin t) for t = 0 .. 90 degrees.
    angles = np.linspace(0, math.pi / 2, 200)
    ax.plot(np.cos(angles), np.sin(angles), color="black", linewidth=2,
            label="Quarter circle (radius 1)")

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")  # keep the square looking like a square
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"{x.size:,} random points: "
                 rf"$\pi \approx {estimate_pi(inside):.4f}$ (from these points)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3,
              frameon=False, fontsize=9)
    return fig


def plot_convergence(inside):
    """Plot B: how the running estimate of pi approaches the true value."""
    sample_sizes = make_sample_sizes(inside.size)
    estimates = running_pi_estimates(inside, sample_sizes)
    typical_error = PI_STD_PER_POINT / np.sqrt(sample_sizes)

    fig, ax = plt.subplots(figsize=(8, 5))

    # Shaded band: where we EXPECT the estimate to be (true pi +/- 1 sigma).
    ax.fill_between(sample_sizes, math.pi - typical_error,
                    math.pi + typical_error, color="tab:orange", alpha=0.3,
                    label=r"Expected typical error ($\pm 1.64/\sqrt{N}$)")
    # The estimate itself.
    ax.plot(sample_sizes, estimates, color="tab:blue", linewidth=1.2,
            label="Monte Carlo estimate")
    # The true value as a dashed horizontal line.
    ax.axhline(math.pi, color="tab:red", linestyle="--", linewidth=1.5,
               label=r"True $\pi$ (3.14159...)")

    ax.set_xscale("log")  # log scale: early and late behavior both visible
    ax.set_xlabel("Number of random points N (log scale)")
    ax.set_ylabel(r"Estimated value of $\pi$")
    ax.set_title(rf"Convergence of the Monte Carlo estimate of $\pi$ "
                 f"({inside.size:,} points)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    return fig


def save_figure(fig, path):
    """Save a figure as a PNG image and tell the user where it went."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {path}")


# ---------------------------------------------------------------------------
# Step 4: command-line options and the main program
# ---------------------------------------------------------------------------

def int_in_range(minimum, maximum):
    """Create an argparse 'type' that only accepts whole numbers in a range."""
    def checker(text):
        value = int(text)  # invalid text such as "abc" is reported by argparse
        if not minimum <= value <= maximum:
            raise argparse.ArgumentTypeError(
                f"must be a whole number between {minimum:,} and {maximum:,}")
        return value
    checker.__name__ = "whole number"  # shown in error messages, e.g. for "abc"
    return checker


def parse_args():
    """Read the options typed after 'python monte_carlo_pi.py'."""
    parser = argparse.ArgumentParser(
        description="Estimate pi with a Monte Carlo simulation.")
    parser.add_argument("--points", type=int_in_range(1, MAX_POINTS),
                        default=DEFAULT_POINTS, metavar="N",
                        help="number of random points to simulate "
                             "(default: %(default)s)")
    parser.add_argument("--plot-points", type=int_in_range(1, MAX_POINTS),
                        default=DEFAULT_PLOT_POINTS, metavar="N",
                        help="how many points to draw in the scatter plot "
                             "(default: %(default)s)")
    parser.add_argument("--seed", type=int_in_range(0, 2**32 - 1),
                        default=None, metavar="S",
                        help="random seed; use it to get identical results "
                             "on every run (default: a different result each run)")
    parser.add_argument("--output-dir", default="images", metavar="DIR",
                        help="folder where the PNG plots are saved "
                             "(default: %(default)s)")
    parser.add_argument("--show", action="store_true",
                        help="also open the plots in interactive windows")
    return parser.parse_args()


def main():
    args = parse_args()

    # A random number generator. With a fixed seed it repeats exactly.
    rng = np.random.default_rng(args.seed)

    # 1) Simulate: random points, then check which are inside the circle.
    x, y = generate_random_points(args.points, rng)
    inside = is_inside_quarter_circle(x, y)

    # 2) Report the estimate in the console.
    print_report(inside, args.seed)

    # 3) Build the two plots. The scatter plot only draws the first few
    #    thousand points, because drawing millions would be slow and messy.
    n_plot = min(args.plot_points, args.points)
    scatter_fig = plot_scatter(x[:n_plot], y[:n_plot], inside[:n_plot])
    convergence_fig = plot_convergence(inside)

    # 4) Save both plots as PNG files.
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)  # create the folder if needed
    save_figure(scatter_fig, output_dir / "scatter_plot.png")
    save_figure(convergence_fig, output_dir / "convergence_plot.png")

    # 5) Optionally display the plots, otherwise free the memory they use.
    if args.show:
        plt.show()
    else:
        plt.close("all")


# This line means: only run main() when the file is run directly,
# not when it is imported from another Python file.
if __name__ == "__main__":
    main()
