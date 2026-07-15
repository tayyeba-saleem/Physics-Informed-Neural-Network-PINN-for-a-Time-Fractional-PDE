# Physics-Informed Neural Network (PINN) for a Time-Fractional PDE

## What this project does, in plain terms

This project trains a neural network to solve a **partial differential equation (PDE)** —
specifically one that includes a **fractional-order time derivative**, which is a more
mathematically demanding version of the diffusion equation used to model things like heat
spreading through a material or a pollutant diffusing through soil. "Fractional order" means the
rate of change with respect to time isn't a normal first or second derivative but something in
between (order 0.5 here), which better captures processes that have "memory" — where what
happens now depends on the entire history of the system, not just the previous instant.

Normally, PDEs like this are solved with numerical methods such as the **Finite Element Method
(FEM)**, which breaks the problem domain into a mesh of small pieces and solves the equation
piece by piece. This project instead uses a **PINN (Physics-Informed Neural Network)**: a neural
network that is trained not on labeled data, but on the physics itself. Instead of learning from
examples, the network is penalized during training whenever its output disobeys the PDE, the
boundary conditions, or the initial conditions. Over time, it learns a function that satisfies
the physics everywhere in the domain, not just at a finite set of grid points.

## Why this is a meaningful thing to build

- **PDE solving is central to applied math and physics** — anything involving heat, diffusion,
  fluid flow, or population spread over time is usually governed by a PDE.
- **Fractional PDEs are a genuinely active research area**, since many real-world systems (soil
  contamination, viscoelastic materials, anomalous diffusion in biology) show memory effects that
  ordinary (integer-order) PDEs can't capture.
- **PINNs are a modern alternative to classical numerical solvers** — instead of needing a mesh,
  they can be more flexible for irregular domains and can be paired with real experimental data.
  Comparing a PINN against a traditional method (like FEM) is a standard way to evaluate whether
  this newer approach is competitive.

## How the model actually works, step by step

1. **The network.** A simple feedforward neural network takes two numbers as input — a position
   `x` and a time `t` — and outputs one number, the predicted value of `u(x, t)` (temperature,
   concentration, etc., depending on what the PDE represents). The network has 4 hidden layers of
   50 neurons each.

2. **Teaching it the physics.** Rather than showing the network correct answers, the training
   loop repeatedly:
   - Picks a set of points spread across the domain (a grid of `x` and `t` values).
   - Asks the network what it predicts at all those points.
   - Uses **automatic differentiation** to compute how the network's output changes with respect
     to `x` and `t` — the same building blocks that appear inside the PDE itself.
   - Computes the fractional time-derivative using a numerical scheme called the **L1 scheme**,
     which approximates a fractional derivative as a weighted sum over the entire time history
     (this is what gives the model "memory").
   - Measures how far the network's implied physics is from correctly satisfying the PDE, the
     starting condition, and the edge conditions, and nudges the network's weights to reduce that
     error.

3. **Two-stage training.** The model first trains with the **Adam** optimizer for 5,000 steps
   (fast, robust, good at making rapid early progress), then switches to **L-BFGS**, a more
   precise optimizer that fine-tunes the solution once it's already close to correct. This
   two-stage recipe is standard practice for PINNs.

4. **Checking the answer.** Since the exact correct answer is known in this version of the
   project (a "manufactured solution," used specifically so the model's accuracy can be
   measured), the model's predictions are compared directly against the true values.

## What the results show

**Training progress:** the total error (loss) dropped steadily over training, from about **15.3**
at the very start down to about **0.0022** by the end of the Adam phase, and finally to
**0.00109** after the L-BFGS refinement step. A consistently falling loss like this is the
signature of a model that is successfully learning to obey the physics.

**Final accuracy:** the model's predictions differ from the true solution by a **relative error
of about 4.25%** (0.0425), averaged over the whole domain. In practical terms, that means the
network's solution is quite close to correct almost everywhere, though not perfect — genuinely
respectable accuracy for a first pass with these particular network and grid sizes.

**Visual output:** the notebook produces two figures —
- A **side-by-side comparison** of the network's prediction, the true solution, and the
  difference between them across the whole `(x, t)` domain, so you can see exactly where the
  model is most and least accurate (errors from fractional PDEs are typically largest near the
  very start of the time window, `t = 0`, since that's where the "memory" term has the least
  history to draw on).
- A **training curve** showing the loss decreasing (on a log scale) over the course of training,
  which is the standard way to demonstrate that training converged properly rather than stalling
  or diverging.

## How to reproduce it

1. Open the notebook in Kaggle (or any Jupyter environment with PyTorch installed).
2. Turn on GPU acceleration if using Kaggle (Settings → Accelerator → GPU T4 x2) — training will
   run on CPU too, just slower.
3. Run all cells top to bottom. Training the full 5,000 Adam steps plus L-BFGS refinement takes
   roughly 5–10 minutes on a GPU.
4. The final relative L2 error and both figures (`pinn_vs_exact.png`, `loss_curve.png`) will be
   printed/saved automatically.

## Adapting it beyond the demo

This version uses a synthetic ("manufactured") exact solution purely so accuracy can be measured
directly. The natural next step is to point it at a real PDE — for example, the same fractional
PDE already solved with FEM in prior work — and compare the PINN's output against that FEM
solution instead of an artificial one. That turns this from a proof-of-concept into a genuine
PINN-vs-FEM benchmarking study.
