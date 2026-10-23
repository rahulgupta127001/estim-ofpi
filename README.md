# Monte Carlo Estimation of π

![Python](https://img.shields.io/badge/python-3.8%2B-blue)
![NumPy](https://img.shields.io/badge/numpy-%E2%89%A51.17-013243)
![Matplotlib](https://img.shields.io/badge/matplotlib-%E2%89%A53.3-11557c)

A small, beginner-friendly Python project that estimates **π** by throwing random "darts" at a square and counting how many land inside a quarter circle. It runs from a single, heavily commented script, prints a report, and saves two plots: a **scatter plot** of the points and a **convergence plot** showing the estimate approaching the true value.

![Scatter plot of random points inside and outside a quarter circle](images/scatter_plot.png)

---

## Table of Contents

- [Mathematical Intuition](#mathematical-intuition)
- [How Accurate Can It Get?](#how-accurate-can-it-get)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Example Output and Visualizations](#example-output-and-visualizations)
- [How the Code Works](#how-the-code-works)
- [Future Improvements](#future-improvements)

---

## Mathematical Intuition

Draw a **1 × 1 square**, and inside it a **quarter circle of radius 1** centered on the bottom-left corner.

| Shape          | Area                              |
| -------------- | --------------------------------- |
| Square         | 1 × 1 = **1**                     |
| Quarter circle | ¼ · π · 1² = **π / 4**            |

Now scatter points *uniformly at random* over the square. Every region gets hit in proportion to its area, so:

$$
\frac{\text{points inside the quarter circle}}{\text{total points}} \;\approx\; \frac{\text{area of quarter circle}}{\text{area of square}} \;=\; \frac{\pi}{4}
$$

Multiply both sides by 4 and we have an estimator for π:

$$
\pi \;\approx\; 4 \times \frac{\text{points inside}}{\text{total points}}
$$

A point $(x, y)$ is inside the quarter circle when its distance from the origin is at most 1, i.e. when

$$
x^2 + y^2 \le 1
$$

That is the whole algorithm. The more points you throw, the better the estimate (the **law of large numbers**).

---

## How Accurate Can It Get?

**Short answer: a few decimal places at most.** Monte Carlo is a wonderful way to *understand* π, but a very inefficient way to *compute* it.

### Why it converges slowly

Each random point is a coin flip: "inside" with probability $p = \pi/4$, "outside" otherwise. The estimate is 4 times the average of these flips, and the **Central Limit Theorem** tells us how far an average of N random flips typically wanders from the truth:

$$
\text{typical error} \;=\; \frac{4\sqrt{p\,(1-p)}}{\sqrt{N}} \;=\; \frac{\sqrt{\pi\,(4-\pi)}}{\sqrt{N}} \;\approx\; \frac{1.64}{\sqrt{N}}
$$

The error shrinks like $1/\sqrt{N}$, which has two painful consequences:

- **4× more points → only 2× smaller error.**
- **100× more points → only 1 extra correct decimal digit.**

### How many points for how many digits?

Let's call **d decimal places "reliable"** when the estimate stays within half a unit of the d-th decimal place of π (that is, within ±0.5 × 10⁻ᵈ), with a safety margin of about 3 standard deviations (roughly 99.7% of runs). That works out to about **N ≈ 100^(d+1)** points:

| Points (N) | Typical error | Reliable decimal places | Estimate stays within |
| ---------: | ------------: | ----------------------: | --------------------: |
| 10²        | ±0.16         | 0                       | ±0.5 of π             |
| 10⁴        | ±0.016        | 1                       | ±0.05 of π            |
| 10⁶        | ±0.0016       | 2                       | ±0.005 of π           |
| 10⁸        | ±0.00016      | 3                       | ±0.0005 of π          |
| 10¹⁰       | ±0.000016     | 4                       | ±0.00005 of π         |
| 10¹²       | ±0.0000016    | 5                       | ±0.000005 of π        |

("Reliable" describes the *size* of the error. The last printed digit can still differ from π's by one, e.g. 3.141 instead of 3.142, because of rounding.)

With NumPy on an ordinary laptop (about 10 million points per second), 10⁸ points takes seconds, 10¹⁰ takes a quarter of an hour, and 10¹² takes more than a day. So in practice you can expect **about 3 to 4 correct decimal places**, and this script (capped at 10 million points) gives you **2 reliable decimals**, with the third one hit-or-miss.

### What limits the precision?

| Limit | Role |
| ----- | ---- |
| **Statistical error ($1/\sqrt{N}$)** | The dominant limit. It is built into the method, so no clever coding removes it. |
| **Computation time and memory** | Every extra digit costs 100× more work. |
| **Pseudo-random numbers** | Computers generate numbers that *look* random but come from a deterministic formula. NumPy's default generator (PCG64) is excellent, so this only matters at astronomically large N. |
| **Floating-point precision** | `float64` holds about 15-16 digits. Irrelevant here, because statistical error blocks you after only a few digits. |

For comparison, modern algorithms (e.g. the Chudnovsky formula) produce about 14 correct digits *per term* and have computed π to over 100 trillion digits. Monte Carlo is not competitive for π, but it shines for problems where no formula exists, such as high-dimensional integrals in physics, finance and machine learning.

---

## Project Structure

```
monte-carlo-pi/
├── monte_carlo_pi.py      # the whole program (heavily commented)
├── requirements.txt       # Python dependencies
├── README.md              # this file
└── images/
    ├── scatter_plot.png       # example output (seed 42)
    └── convergence_plot.png   # example output (seed 42)
```

---

## Getting Started

### Prerequisites

- **Python 3.8 or newer** (developed and tested on Python 3.12)
- `pip` (comes with Python)
- Two libraries: **NumPy** and **Matplotlib**

### Installation

```bash
# 1. Get the code
git clone https://github.com/<your-username>/monte-carlo-pi.git
cd monte-carlo-pi

# 2. (Recommended) create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # macOS / Linux
venv\Scripts\activate           # Windows

# 3. Install the dependencies
pip install -r requirements.txt
```

> On some systems the command is `python3` / `pip3` instead of `python` / `pip`.

### Run it

```bash
python monte_carlo_pi.py
```

This simulates 1,000,000 points, prints a report, and saves two images into the `images/` folder.

### Command-line options

| Option | Default | Description |
| ------ | ------- | ----------- |
| `--points N` | `1000000` | Number of random points to simulate (1 to 10,000,000). |
| `--plot-points N` | `5000` | How many points to draw in the scatter plot. |
| `--seed S` | random | Fix the random seed to get identical results on every run. |
| `--output-dir DIR` | `images` | Folder where the PNG files are saved (created if missing). |
| `--show` | off | Also open the plots in interactive windows. |

Examples:

```bash
python monte_carlo_pi.py --points 200000          # fewer points
python monte_carlo_pi.py --seed 42                # reproducible run
python monte_carlo_pi.py --points 5000000 --show  # bigger run, show windows
python monte_carlo_pi.py --help                   # list all options
```

---

## Example Output and Visualizations

Running `python monte_carlo_pi.py --seed 42` prints:

```text
Monte Carlo estimation of pi
============================================================
Random points simulated : 1,000,000
Random seed             : 42
Points inside circle    : 785,609
Estimated pi            : 3.142436
True pi                 : 3.141593
Absolute error          : 0.000843
Typical error (1 sigma) : 0.001642

How the accuracy improves as we add more points:
      Points   Estimate  Abs. error  Typical error
------------------------------------------------------------
          10    2.40000     0.74159        0.51930
         100    2.92000     0.22159        0.16422
       1,000    3.05200     0.08959        0.05193
      10,000    3.14720     0.00561        0.01642
     100,000    3.14764     0.00605        0.00519
   1,000,000    3.14244     0.00084        0.00164

Saved plot: images/scatter_plot.png
Saved plot: images/convergence_plot.png
```

> Your numbers will differ if you omit `--seed` (that is the point of *random*). With the same seed you should get the same results, although a different NumPy version could in principle produce a different random stream.

Notice how the actual error (third column) stays close to the typical error predicted by $1.64/\sqrt{N}$ (fourth column). Sometimes it is a bit bigger, sometimes smaller: that's what "typical" means.

### Plot 1: Scatter plot (`images/scatter_plot.png`)

![Scatter plot](images/scatter_plot.png)

- **Blue dots** landed inside the quarter circle, **red dots** landed outside, and the **black arc** is the circle's boundary.
- The ratio of blue dots to all dots is close to π/4 ≈ 0.785. Multiply by 4 and you get the estimate shown in the title.
- Only the first 5,000 points are drawn (change with `--plot-points`), because drawing a million dots would be slow and look like a solid block of color. The estimate in the title is computed from just these drawn points.

### Plot 2: Convergence plot (`images/convergence_plot.png`)

![Convergence plot](images/convergence_plot.png)

- The **blue line** is the running estimate of π after N points. It starts wildly off with few points, then settles.
- The **red dashed line** is the true value of π.
- The **orange band** is the *theoretical* typical error, π ± 1.64/√N. About two thirds of the time the blue line should be inside the band, and it should leave it occasionally.
- The x-axis is **logarithmic**: each tick is 10× more points. Notice how much work it takes to tighten the line each step, which is the slow $1/\sqrt{N}$ convergence in action.

---

## How the Code Works

All logic lives in `monte_carlo_pi.py`, split into small functions:

| Function | What it does |
| -------- | ------------ |
| `generate_random_points(n_points, rng)` | Creates N random `(x, y)` points in the unit square. |
| `is_inside_quarter_circle(x, y)` | Returns `True` where `x² + y² ≤ 1`. |
| `estimate_pi(inside)` | Computes `4 × inside / total`. |
| `make_sample_sizes(n_points)` | Picks about 2,000 log-spaced checkpoints for the convergence plot. |
| `running_pi_estimates(inside, sample_sizes)` | Estimate of π using only the first *k* points, for each checkpoint *k*. |
| `print_report(inside, seed)` | Prints the final result and the accuracy table. |
| `plot_scatter(...)` / `plot_convergence(...)` | Build the two Matplotlib figures. |
| `main()` | Runs everything in order. |

The core of the project is only three lines of NumPy:

```python
x, y = rng.random(n), rng.random(n)      # random points in the unit square
inside = x**2 + y**2 <= 1.0              # True where inside the quarter circle
pi_estimate = 4.0 * inside.sum() / n     # the Monte Carlo estimate
```

---

## Future Improvements

Ideas for extending the project, roughly from easiest to hardest:

| Idea | Difficulty | What you will learn |
| ---- | ---------- | ------------------- |
| Write a pure-Python version using the `random` module and compare its speed with NumPy | Beginner | Why vectorization matters |
| Run the whole experiment 1,000 times and plot a **histogram** of the estimates | Beginner | The bell-curve shape of the error (Central Limit Theorem) |
| Plot the absolute error against N on **log-log axes** and check that the slope is about -½ | Beginner | Verifying the $1/\sqrt{N}$ law yourself |
| Create an **animated GIF** of points appearing one batch at a time (`matplotlib.animation`) | Intermediate | Animation and visual storytelling |
| Add a **95% confidence interval** to the report | Intermediate | Basic statistics |
| Simulate in **chunks** (e.g. 10 million at a time) so billions of points fit in memory | Intermediate | Streaming computation |
| Add unit tests with `pytest` (for example, check that the estimate is within 5σ of π with a fixed seed) | Intermediate | Testing randomized code |
| Use **quasi-random sequences** (`scipy.stats.qmc.Sobol`) and compare convergence | Advanced | Why error can shrink faster than $1/\sqrt{N}$ |
| Try other **variance-reduction** tricks (stratified or antithetic sampling) | Advanced | Getting more accuracy per point |
| Estimate other quantities: the area under a curve, the volume of a 3-D or n-D ball | Advanced | Where Monte Carlo really shines |
| Speed things up with `multiprocessing`, Numba or a GPU library | Advanced | Parallel and high-performance computing |
| Wrap it in a small interactive web app | Advanced | Sharing your simulation with others |

Pull requests and suggestions are welcome.
