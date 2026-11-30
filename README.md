# Assignment 3 — DQN & Double DQN on Classic Control

CMPS458 Reinforcement Learning · Fall 2026

**Team:** _Ahmed Mohammed Ahmed Abd Al-Jaleel-1230012,Yousef Wael Moursy-1230293_

**W&B project:** https://forge.coreweave.com/wandb/ahmedabdelglil21-cairo-university/rl-assignment3-dqn

**Sample Report - Cartpole:** [Report Link](https://forge.coreweave.com/wandb/yousefwmorsy-/DQN-Cartpole/reports/Cartpole-DQN-and-DDQN--VmlldzoxODM3NzQ1OA?accessToken=n2r6emyjmp75pxl5eclo315s5jo76mlwevq2ppajnxfrra2uet2y9058j1gu0ook)

---

## 1. Overview

We implemented **DQN** and **Double DQN (DDQN)** in PyTorch, trained both on three Gymnasium
classic-control environments, tested each trained agent for **100 greedy episodes**, studied the
effect of five hyperparameters, and tracked every experiment with Weights & Biases.

| Environment | State | Actions | Reward | Episode limit | "Good" means |
|---|---|---|---|---|---|
| CartPole-v1 | 4 (cart pos/vel, pole angle/ang. vel) | 2 | +1 per step | 500 | **long** episodes (500 = max) |
| Acrobot-v1 | 6 (cos/sin of 2 joints, 2 ang. vels) | 3 | −1 per step until goal | 500 | **short** episodes (~70–100) |
| MountainCar-v0 | 2 (position, velocity) | 3 | −1 per step until goal | 200 | **short** episodes (200 = failure) |

---

## 2. Implementation

| File | Purpose |
|---|---|
| `config.py` | Baseline hyperparameters per environment |
| `model.py` | Q-network: MLP `state → 128 → 128 → n_actions` (ReLU) |
| `memory.py` | Replay buffer (`deque`, uniform random sampling) |
| `agent.py` | ε-greedy action selection, DQN / DDQN update, target-network sync |
| `train.py` | Training loop, W&B logging, best/final checkpoint saving |
| `test.py` | 100 greedy test episodes, logs duration per episode + summary statistics |
| `record.py` | `RecordVideo` wrapper, records greedy episodes and uploads them to W&B |
| `shaping.py` | Potential-based reward shaping for MountainCar |
| `ablation.py` | One-factor-at-a-time hyperparameter study |
| `sweep.yaml`, `sweep_train.py` | W&B Bayesian sweep setup (not used for the reported results) |

### 2.1 DQN vs DDQN — the only difference is the target

```
DQN :  y = r + γ · max_a' Q_target(s', a')
DDQN:  y = r + γ · Q_target(s', argmax_a' Q_online(s', a'))
```

DQN uses the target network both to *choose* and to *evaluate* the next action, so the `max`
systematically picks over-estimated values. DDQN lets the online network choose and the target
network evaluate, which largely cancels this bias. In code this is a two-line branch in
`Agent.learn()`.

### 2.2 Design choices

- **Huber loss** (`SmoothL1Loss`) and **gradient-norm clipping (10)** to limit the effect of large TD errors.
- **Hard target update** every 500 environment steps.
- **ε-greedy** with multiplicative per-episode decay: `ε ← max(ε_end, ε · decay)`.
- **`terminated` vs `truncated`:** only true terminations are stored as `done`. Time-limit truncations
  are not, so the agent does not learn that the future is worth zero when the episode was merely cut off.
- **Checkpoints:** `_final.pt` (last episode) and `_best.pt` (highest 100-episode moving average,
  after the first 100 episodes). **All tests use `_best.pt`.**
- **Seeds:** training episodes use seeds 0…N−1, tests use 10000–10099, videos use 20000+. Test
  starts are never seen in training, and DQN and DDQN are tested on identical starts.

### 2.3 Reward shaping for MountainCar

Vanilla DQN never reached the goal in MountainCar (Section 4.3), so we added **potential-based reward
shaping** (Ng et al., 1999) using the car's mechanical energy:

```
Φ(s) = k · ( sin(3x)/3 + 200·v² )        k = 10
r'   = r + γ·Φ(s') − Φ(s)
```

`sin(3x)/3` is the potential energy of the track (height ∝ sin 3x), and `200·v²` is the kinetic energy
normalized so that top speed ≈ 1. Potential-based shaping speeds up learning without changing the
optimal policy. Our implementation is only *approximately* potential-based, because Φ is not set to 0 at
the goal state, so that guarantee holds approximately. **Shaping is applied only during training.** All logged rewards, the best-checkpoint
selection, and all tests use the **original** environment reward.

---

## 3. Experimental setup

### 3.1 Baseline hyperparameters

| | CartPole-v1 | Acrobot-v1 | MountainCar-v0 |
|---|---|---|---|
| Discount γ | 0.99 | 0.99 | 0.99 |
| Learning rate | 1e-3 | 1e-3 | 1e-3 |
| Batch size | 64 | 64 | 64 |
| Replay memory | 50,000 | 50,000 | 100,000 |
| ε start / end | 1.0 / 0.01 | 1.0 / 0.01 | 1.0 / 0.01 |
| ε decay (per episode) | 0.995 | 0.995 | 0.998 |
| Target update (steps) | 500 | 500 | 500 |
| Episodes | 1000 | 500 | 1500 |
| Reward shaping | – | – | energy-based, k = 10 |

The 1000 CartPole episodes are explained in Section 4.1. Hardware: CPU only, 32 cores.

### 3.2 Test protocol
Each agent's best checkpoint plays **100 episodes greedily (ε = 0)** on unseen seeds. We report the
duration mean ± std, min, max and success rate.

---

## 4. Results

### 4.1 CartPole-v1

**Training**

| | DQN (500 ep.) | DQN (1000 ep.) | DDQN (1000 ep.) |
|---|---|---|---|
| Best avg100 | 97.5 | 281.9 | 269.4 |
| Final avg100 | 97.5 | 281.9 | 119.8 |
| Episode where avg100 first passes 250 | – | ≈ 680 | **≈ 530** |
| Major collapses | – | 2 (≈ 450, ≈ 750), recovered | 1 (≈ 560), **not recovered** |
| Training time | 55 s | 220 s | 205 s |

- **500 episodes were not enough.** avg100 was still climbing steeply at the end, and ε was still
  0.08. We therefore trained CartPole for 1000 episodes.
- **Training is unstable for both algorithms.** Performance rises, collapses and (for DQN) recovers.
  We attribute this mainly to **catastrophic forgetting**: once the agent balances well, the
  replay buffer fills almost entirely with near-upright, near-center states, and the network
  forgets how to act in off-center states.
- **Loss rises during training** (≈ 0.02 → 0.5). In DQN the targets grow as the agent survives longer
  (Q → ~1/(1−γ)), so the loss is *not* a measure of progress. We judge agents by reward.
- DDQN reached high performance **earlier**, but DQN's final checkpoint had trained almost twice as long.

![CartPole training curves, DQN vs DDQN](figures/train_CartPole-v1.png)

**Test (100 greedy episodes)**

| | Duration mean ± std | Min | Max | Success (= 500) |
|---|---|---|---|---|
| DQN | **500.0 ± 0.0** | 500 | 500 | **100 %** |
| DDQN | 454.0 ± 117.6 | 133 | 500 | 85 % (15 failures) |

![CartPole test durations, DQN vs DDQN](figures/test_CartPole-v1.png)

**Failure analysis (DDQN).** We recorded 10 extra greedy episodes (seeds 20000–20009) and logged why
each one ended. 4 of the 10 failed, and all 4 had the **same cause and the same state**: the cart had drifted **right to x ≈ +1.0** (well inside the ±2.4
track limit) and the **pole fell** (angle ≈ −0.21 rad) during the recovery maneuver, typically about
135 steps in.

| Episode | Steps | Cart x | Pole angle | Cause |
|---|---|---|---|---|
| 0 | 137 | +1.21 | −0.210 | pole fell |
| 5 | 138 | +1.02 | −0.209 | pole fell |
| 6 | 366 | +0.99 | −0.210 | pole fell |
| 9 | 132 | +1.02 | −0.210 | pole fell |

So the failures are **systematic, not random**: the agent has a learned rightward drift, and it handles
off-center states poorly. This is consistent with the forgetting explanation above. (Our first
guess, "the cart drives off the track", turned out to be wrong.)

### 4.2 Acrobot-v1

**Training**

| | DQN | DDQN |
|---|---|---|
| Best / final avg100 | −91.3 / −91.4 | −93.3 / −93.7 |
| avg100 first above −200 | ≈ episode 210 | **≈ episode 195** |
| Collapses | none | none |
| Training time | **155 s** | 177 s (+14 %) |

- **Smooth, monotonic learning** for both algorithms, with no collapse.
- **The loss rises, then falls** after about episode 400. Acrobot Q-values ≈ −(steps to goal) shrink and
  stabilize as the agent improves. This is the opposite of CartPole, where Q-values keep growing.
- The two runs had almost identical episode lengths, so the **+14 % time is the real per-update cost
  of DDQN** (one extra forward pass of the online network on `s'`).

![Acrobot training curves, DQN vs DDQN](figures/train_Acrobot-v1.png)

**Test (100 greedy episodes)**

| | Duration mean ± std | Min | Max | Success (< 500) |
|---|---|---|---|---|
| DQN | 83.7 ± 21.1 | 62 | 229 | 100 % |
| DDQN | **77.6 ± 14.4** | 63 | **134** | 100 % |

![Acrobot test durations, DQN vs DDQN](figures/test_Acrobot-v1.png)

DDQN is faster and more consistent, and its worst case (134 steps) is far better than DQN's single
229-step outlier. With 100 test episodes, the standard error of each mean is about ±2 steps, so the
6-step gap between *these two models* is real. With only one training seed per algorithm, it
*suggests* but does not prove an algorithmic advantage.

### 4.3 MountainCar-v0

**Without shaping, DQN failed completely.** In all 1500 episodes (≈ 300,000 steps) the car
never reached the flag once (reward −200 throughout). The final loss was ≈ 0.001: the network had
"learned" that every action is worth about −100, so nothing pointed toward the goal. ε-greedy random
actions only jitter the car at the bottom of the valley, while the task needs a sustained
back-and-forth swing.

**With energy shaping:**

**Training**

| | DQN + shaping | DDQN + shaping |
|---|---|---|
| Regular successes from | **≈ episode 290** | ≈ episode 700 (one lone success at ≈ 450) |
| Best avg100 (real reward) | −129.6 | **−121.8** |
| Final avg100 | −135.9 | −138.6 |
| Final loss | **≈ 1400 (diverged)** | **0.13 (stable)** |
| Training time | **477 s** | 528 s |

- **Q-value divergence in DQN.** From about episode 600, DQN's loss grew exponentially to about 1400
  (clearly visible on the log-scale figure below; on a linear axis it only stands out after about episode 900),
  while the true Q-values are only about −70 to −100. DDQN, with identical inputs, shaping and
  hyperparameters, kept its loss below 0.3. The only difference is the target formula, so this
  points strongly to **overestimation** feeding on itself as the cause. It is the clearest
  DQN-vs-DDQN difference in this assignment.
- **DQN found the goal earlier.** A plausible explanation: DQN's optimistic (over-estimated) values
  make untried actions look attractive, which works as extra exploration in a sparse-reward task. Its
  bias helped early and hurt later.
- The policy kept working while DQN's Q-values diverged, because greedy action selection only
  depends on the *ranking* of Q-values, not their scale.

![MountainCar training curves with and without shaping](figures/train_MountainCar-v0.png)

![MountainCar loss, DQN diverges, DDQN stable](figures/mountaincar_loss.png)

**Test (100 greedy episodes, original reward)**

| | Duration mean ± std | Min | Max | Success (< 200) |
|---|---|---|---|---|
| DQN | **121.4 ± 27.8** | 84 | 200 | 98 % |
| DDQN | 133.1 ± 32.5 | 106 | 191 | **100 %** |

![MountainCar test durations, DQN vs DDQN](figures/test_MountainCar-v0.png)

**Bimodal durations.** Both agents' test durations form two bands, at about 100–115 steps and about
140–190 steps. Logging the start position showed that the **start position decides the band**:

| Start x | −0.586 | −0.530 | −0.523 | −0.495 | −0.469 | −0.443 |
|---|---|---|---|---|---|---|
| Steps (DDQN) | 107 | 109 | 109 | 116 | **176** | **140** |

Starts left of about −0.48 need one back-swing. Starts further right (up the right slope, with no
momentum) need an extra half-swing back left first. The second band is a property of the task, not
an agent flaw. This is based on a small sample of 6 episodes.

**Training vs test.** For DDQN, the test (−133) was *worse* than the best training avg100 (−121.8).
Choosing the checkpoint at the *maximum* of a noisy curve tends to pick a lucky moment (selection bias).
In CartPole and Acrobot the greedy test was *better* than training, because training includes ε-random
actions. Either way, the training curve alone is not a reliable estimate of final performance.

---

## 5. Summary of baseline results

| Environment | Algorithm | Test mean ± std | Success | Train time | Training stability |
|---|---|---|---|---|---|
| CartPole ↑ | DQN | **500 ± 0** | **100 %** | 220 s | 2 collapses, recovered |
| | DDQN | 454 ± 118 | 85 % | 205 s | 1 collapse, not recovered |
| Acrobot ↓ | DQN | 83.7 ± 21.1 | 100 % | **155 s** | smooth |
| | DDQN | **77.6 ± 14.4** | 100 % | 177 s | smooth |
| MountainCar ↓ (no shaping) | DQN | – | **0 %** | 501 s | never learned |
| MountainCar ↓ (shaped) | DQN | **121.4 ± 27.8** | 98 % | **477 s** | loss diverged |
| | DDQN | 133.1 ± 32.5 | **100 %** | 528 s | stable |

↑ higher is better · ↓ lower is better

---

## 6. Hyperparameter study

**Method:** one factor at a time with **DDQN** (`ablation.py`, W&B tags `ofat-<param>`). Each
parameter takes a low, a baseline and a high value while all others stay at baseline. One training
seed per value. Metrics are the best and final 100-episode moving average of the real reward.

| Parameter | Low | Baseline | High |
|---|---|---|---|
| Discount γ | 0.9 | 0.99 | 0.999 |
| ε decay | 0.98 | 0.995 (MountainCar: 0.998) | 0.998 |
| Learning rate | 1e-4 | 1e-3 | 1e-2 |
| Replay memory | 1,000 | 50,000 (MountainCar: 100,000) | 200,000 |
| Batch size | 32 | 64 | 256 |

**Noise level.** In each environment, the middle value of a parameter is usually the baseline, so
the study contains **repeats of the baseline config**: five for CartPole and Acrobot, four for
MountainCar (whose baseline memory of 100k is not in the grid), plus the original baseline run from
Section 4. Their spread shows how much results change from random initialization alone. A
hyperparameter effect counts as real only if it falls clearly outside that band.

> Ablation runs for the three environments were executed in parallel on a shared CPU, so wall-clock
> times are only roughly comparable, and only within an environment.

### 6.1 CartPole-v1 (DDQN, 1000 episodes)

**Baseline repeats:** best avg100 = 291.8, 278.6, 229.4, 356.6, 143.0 (and 269.4 from Section 4),
i.e. **143 – 357**. Final avg100 = **100 – 252**. The baseline alone varies by more than a factor of
two, so CartPole results from single runs are very noisy.

| Parameter | Value | Best avg100 | Final avg100 | Verdict |
|---|---|---|---|---|
| γ | 0.9 | 176.2 | 156.4 | within noise |
| | **0.999** | **406.7** | 162.6 | highest peak of the γ runs (above the band), then collapsed to a normal final |
| ε decay | **0.98** | **451.9** | **9.4** | **highest peak of the whole study, then a total collapse** |
| | 0.998 | 73.9 | 73.9 | **clearly worse**: ε is still ≈ 0.14 at episode 1000, still improving at the end |
| Learning rate | 1e-4 | 394.6 | 31.4 | high peak, then collapsed |
| | 0.01 | 66.2 | 45.5 | **clearly worse**: never learned well |
| Memory | **1,000** | 310.7 | **305.8** | peak within noise, but the **best final of all runs**: did not collapse |
| | 200,000 | 272.6 | 117.3 | within noise |
| Batch | 32 | 224.3 | 137.3 | within noise |
| | 256 | 154.2 | 81.3 | within noise (low end) |

**What we learned:**
- **Only two settings are clearly harmful:** lr = 0.01 and ε decay = 0.998. Both have best values
  below the lowest baseline repeat.
- **Faster learning came with harder collapses.** ε decay 0.98, γ 0.999 and lr 1e-4 all reached peaks
  above the baseline band (395–452), but every one of them collapsed afterwards. ε decay 0.98 ended at
  avg100 = 9.4, worse than a random policy (about 22). This is the catastrophic forgetting from
  Section 4.1 in its most extreme form: the agent stopped exploring early, mastered a narrow region of
  states, and then lost it.
- **A tiny replay memory (1k) was the most stable run.** This contradicts our expectation that a small
  buffer would forget faster. A possible explanation: a 1k buffer always holds the *current* policy's
  recent mistakes, while a large buffer, once the agent is good, fills up with near-perfect episodes
  and the rare recovery situations get diluted. With one seed this is a single observation, not a
  conclusion.
- **Batch size and γ = 0.9 had no measurable effect** beyond the noise.

![CartPole hyperparameter study](figures/ablation_CartPole-v1.png)

**Best setup for CartPole:** there is no clear winner. If the goal is the **highest-performing
checkpoint** (what we test), ε decay = 0.98 gave the best peak (451.9). If the goal is **stable
training**, memory = 1,000 kept its performance until the end (305.8). The baseline remains a
reasonable compromise. Stability, not peak performance, is CartPole's main problem.

### 6.2 Acrobot-v1 (DDQN, 500 episodes)

**Baseline repeats:** best avg100 = −90.8, −87.4, −105.6, −92.7, −93.6 (and −93.3 from Section 4),
i.e. **−106 to −87**, a much tighter band than CartPole.

| Parameter | Value | Best avg100 | Final avg100 | Time (s) | Verdict |
|---|---|---|---|---|---|
| γ | **0.9** | **−212.8** | −212.8 | 485 | **clearly worse**: about 213 steps per swing-up, twice the baseline |
| | 0.999 | −113.5 | −119.3 | 293 | slightly worse (just outside the band) |
| ε decay | **0.98** | **−81.4** | −82.9 | 216 | **best of the study**: better than every baseline repeat |
| | 0.998 | −131.3 | −131.3 | 393 | **clearly worse**: ε ≈ 0.37 at episode 500, still exploring heavily |
| Learning rate | 1e-4 | −100.9 | −104.4 | 277 | within noise (slower) |
| | **0.01** | **−492.0** | −492.0 | 805 | **complete failure**: almost every episode hit the 500-step limit |
| Memory | 1,000 | −102.8 | −106.5 | 248 | within noise |
| | 200,000 | −94.3 | −95.4 | 225 | within noise |
| Batch | 32 | −98.5 | −98.6 | 236 | within noise |
| | 256 | −93.4 | −93.4 | 237 | within noise |

**What we learned:**
- **Learning rate is the most critical parameter.** lr = 0.01 broke Acrobot completely: the agent never
  learned to swing up. That run also took the longest (805 s), because failed episodes always last the
  full 500 steps.
- **γ = 0.9 is too short-sighted.** A horizon of about 10 steps is not enough for a swing-up that needs
  70–100 coordinated steps, so the agent needed about twice as long. γ = 0.999 was only slightly worse.
- **Faster ε decay helps.** Acrobot needs little exploration: even early, mostly random episodes
  reach many different states. Decay 0.98 converged best (−81.4), while 0.998 was still too random
  after 500 episodes.
- **Memory and batch size don't matter** in the tested ranges. All values stayed inside the noise band.
- **Training is stable across almost every setting.** Unlike CartPole, best ≈ final in nearly
  every run, so there were no collapses.

![Acrobot hyperparameter study](figures/ablation_Acrobot-v1.png)

**Best setup for Acrobot:** **ε decay = 0.98** with the other parameters at baseline (γ = 0.99,
lr = 1e-3, memory 50k, batch 64): best avg100 = −81.4.

### 6.3 MountainCar-v0 (DDQN + shaping, 1500 episodes)

Baseline here: γ = 0.99, ε decay = 0.998, lr = 1e-3, memory = 100k, batch = 64, with energy shaping.
All scores use the real (unshaped) reward.

**Baseline repeats:** best avg100 = −112.0, −120.6, −111.7, −124.0 (and −121.8 from Section 4),
i.e. **−124 to −112**. Final avg100 = **−145 to −118**.

| Parameter | Value | Best avg100 | Final avg100 | Time (s) | Verdict |
|---|---|---|---|---|---|
| γ | **0.9** | **−197.2** | −197.2 | 914 | **almost total failure**: the goal is 100+ steps away, beyond a ~10-step horizon |
| | 0.999 | −139.9 | −146.6 | 806 | worse |
| ε decay | **0.98** | **−103.0** | −121.7 | 600 | **best of the study** |
| | 0.995 | −123.8 | −132.6 | 673 | within noise |
| Learning rate | 1e-4 | −133.8 | −134.5 | 517 | worse (slower) |
| | **0.01** | −166.8 | **−200.0** | 577 | **learned a little, then collapsed to total failure** |
| Memory | 1,000 | −133.2 | −135.9 | 501 | worse |
| | 50,000 | −115.2 | −116.1 | 476 | same as the 100k baseline (within noise) |
| | 200,000 | −135.4 | −149.3 | 534 | worse |
| Batch | 32 | −115.7 | −115.9 | 452 | within noise |
| | **256** | **−156.2** | −158.2 | 800 | **clearly worse** |

**What we learned:**
- **γ = 0.9 essentially breaks MountainCar** (−197, almost every episode times out). The swing-up is a
  100+ step plan, and with a 10-step horizon reaching the flag is "invisible" to the agent. This is
  the clearest γ effect in the study.
- **lr = 0.01 fails again**, the third environment where it does: a brief start (−167), then a total
  collapse to −200.
- **Fast ε decay (0.98) was the best setting**, which we did not expect for a sparse-reward task. The
  reason is the **shaping**: the energy bonus gives the greedy policy a direction to follow, so
  exploration matters much less. Without shaping, even a slow decay never found the goal
  (Section 4.3).
- **Batch 256 was clearly worse**, both in score (−156) and in time (800 s). A possible reason: with one
  update per step, larger batches average over many outdated transitions and react more slowly. This is the
  only environment where batch size mattered.
- **Memory:** 50k performed like the 100k baseline. Both 1k and 200k were worse. A possible reason: very
  small buffers lose the rare early successes, and very large ones keep data from early, poor policies longer.
- **Failing runs take longer:** γ = 0.9 took the most time (914 s) because failed episodes always last
  the full 200 steps.

![MountainCar hyperparameter study](figures/ablation_MountainCar-v0.png)

**Best setup for MountainCar:** **ε decay = 0.98** with γ = 0.99, lr = 1e-3, memory 50k–100k,
batch 32–64 and shaping: best avg100 = −103.0.

### 6.4 Sensitivity summary

| Parameter | CartPole | Acrobot | MountainCar |
|---|---|---|---|
| Learning rate | high (0.01 fails) | **very high** (0.01 fails completely) | high (0.01 collapses to −200) |
| ε decay | high (0.98: highest peak but collapses; 0.998 too slow) | high (0.98 best, 0.998 worse) | moderate (0.98 best) |
| γ | moderate (0.999 higher peak, 0.9 within noise) | high (0.9 doubles steps) | **very high** (0.9 almost total failure) |
| Replay memory | 1k most stable (single observation) | none | moderate (50k–100k best) |
| Batch size | none | none | moderate (256 clearly worse) |

**Best setups found:**

| Environment | Best change from baseline | Best avg100 |
|---|---|---|
| CartPole | ε decay 0.98 (highest peak, but collapses); memory 1k (most stable) | 451.9 (peak) / 305.8 (final) |
| Acrobot | ε decay 0.98 | −81.4 |
| MountainCar | ε decay 0.98 | −103.0 |

**Patterns across all three environments:**
1. **lr = 0.01 fails everywhere.** It is the single most dangerous setting.
2. **ε decay 0.98 gave the best (or highest-peak) result in every environment.** Our baseline schedules
   explored too long. In CartPole, though, the fast decay was followed by a collapse.
3. **γ matters in proportion to the plan length:** no effect on CartPole (it reacts step by step),
   large on Acrobot (70–100-step swing-up), and critical on MountainCar (100+ step plan).
4. **Memory and batch size mostly don't matter**, except on MountainCar, the hardest environment,
   where extreme values hurt.

---

## 7. Answers to the questions

### Q1. Difference between DQN and DDQN in training time and performance

**Training time.** DDQN costs about **14 % more per update** (measured on Acrobot), because the online network makes an
extra forward pass on `s'`. This is measured cleanly on Acrobot, where both runs had near-identical
episode lengths: 155 s vs 177 s. Total wall-clock time, however, depends mostly on **how many
environment steps** a run takes. On CartPole, DDQN finished *faster* (205 s vs 220 s) only because its
collapsed policy produced shorter episodes.

**Performance.**
- *CartPole:* both solve it. DDQN reached high performance about 150 episodes earlier, but DQN's final
  agent was more robust (100 % vs 85 % success). Both had unstable training.
- *Acrobot:* nearly identical learning curves. DDQN's agent was faster and more consistent
  (77.6 ± 14.4 vs 83.7 ± 21.1 steps; worst case 134 vs 229).
- *MountainCar:* neither learns without shaping. With shaping, **DQN's Q-values diverged
  (loss ≈ 1400) while DDQN stayed stable (loss 0.13)**, a direct demonstration of the
  overestimation problem DDQN was designed to fix. DQN's agent was faster (121 vs 133 steps), while
  DDQN's was more reliable (100 % vs 98 % success).

**Overall:** no algorithm wins every test metric. DDQN's consistent advantage is **more reliable value
estimates**, which matter most when bootstrapped values can grow without bound (MountainCar). Each
algorithm was trained with a single seed, so small differences are within run-to-run variance.

### Q2. How stable are the trained agents?

We separate **training stability** (how smoothly learning progresses) from **policy stability**
(how consistently the final agent behaves over 100 test episodes).

| Environment | Training stability | Policy stability (test) |
|---|---|---|
| CartPole | collapses for both (forgetting) | DQN perfect (std 0). DDQN 85 % success, bimodal: success or systematic failure at ≈ 135 steps |
| Acrobot | smooth for both | 100 % success, tight clusters (std 14–21), rare slow outliers |
| MountainCar | needs shaping; DQN diverges | 98–100 % success; bimodal durations explained by start position |

The test-duration figures in Sections 4.1–4.3 (`figures/test_*.png`) show this per environment:
a flat line at 500 for CartPole DQN versus sharp drops for DDQN, tight bands for Acrobot, and
two duration bands for MountainCar.

### Q3. Effect of each hyperparameter

Measured with one-factor-at-a-time DDQN runs (Section 6). Four or five repeats of the baseline
config in each environment give the noise level. Effects inside that band are treated as "no effect".

- **Learning rate: the most critical parameter.** lr = 0.01 failed in **all three** environments:
  CartPole (best avg100 66 vs baseline 143–357), Acrobot (−492, almost never reaching the goal) and
  MountainCar (a brief start, then a collapse to −200). The updates are too large, so the Q-values
  oscillate instead of converging. lr = 1e-4 was mostly just slower (MountainCar −134 vs about −118); on
  CartPole it even reached a high peak (395) before collapsing.
- **ε decay: fast decay was best everywhere, but with a stability cost on CartPole.** Decay 0.98 gave
  the best result in Acrobot (−81.4) and MountainCar (−103.0) and the highest CartPole peak (452).
  On CartPole it was followed by a total collapse (final 9.4). Slow decay (0.998) was clearly worse on
  CartPole and Acrobot, because ε was still 0.14–0.37 at the end of training. Surprisingly, MountainCar
  did not need slow decay: the reward shaping already guides the greedy policy, so extra random
  exploration adds little.
- **Discount factor γ matters in proportion to how far ahead the task must plan.** γ = 0.9 (a horizon of
  about 10 steps) had no measurable effect on CartPole, which is solved by reacting step by step. It
  doubled Acrobot's swing-up time (−213 vs about −93) and made MountainCar almost fail completely
  (−197), because those tasks need plans of 70–100 and 100+ steps. γ = 0.999 gave CartPole a higher
  peak (407) but was worse on Acrobot (−114) and MountainCar (−140), because its larger targets are noisier.
- **Replay memory size** had no effect on Acrobot. On MountainCar the middle sizes (50k–100k) were best,
  while 1k and 200k were both worse (about −134). On CartPole the smallest buffer (1k) was unexpectedly
  the most stable run (final 306, no collapse). A possible reason is that a small buffer keeps the
  current policy's recent mistakes in view instead of diluting them with near-perfect episodes. This
  is based on one seed.
- **Batch size** had no measurable effect on CartPole or Acrobot. On MountainCar, batch 256 was clearly
  worse (−156) and the slowest run (800 s).

**Overall:** learning rate and ε decay matter most, γ matters whenever the task requires a long plan,
and memory and batch size only matter in the hardest environment (MountainCar). Sensitivity follows
the planning horizon and difficulty of the task: γ matters most for **MountainCar, then Acrobot, then CartPole**;
batch size only mattered for MountainCar; and lr = 0.01 fails everywhere. CartPole's run-to-run noise is so large (best avg100 143–357 for the *same* config)
that only large effects can be detected with single runs.

### Q4. How well suited is DQN/DDQN to each problem?

- **CartPole — well suited, but fragile.** It is solved reliably, but training is unstable: the good
  policy only visits a tiny region of the state space, so the replay buffer loses variety and the
  network forgets how to recover. Best-checkpoint saving is essential.
- **Acrobot — very well suited.** Even a good policy sweeps through a wide range of states (from
  hanging down to swinging up), so the buffer stays varied. The −1/step reward gives a dense and
  consistent signal, and mistakes only cost a few steps. Learning was fast and smooth for both
  algorithms.
- **MountainCar — poorly suited without help.** The reward is sparse and ε-greedy exploration
  essentially never reaches the goal (0 successes in 1500 episodes). With potential-based shaping,
  both algorithms solve it (98–100 % success). Plain DQN's value estimates still diverged, so DDQN is
  the better choice here. Better exploration methods (e.g. noisy networks or curiosity bonuses) would
  avoid the need for shaping.

---

## 8. Videos

Recorded with Gymnasium's `RecordVideo` wrapper (greedy policy, seeds 20000+) and uploaded to the
W&B project, in the runs named `VIDEO-*`.

| W&B run | Episode | Shows |
|---|---|---|
| `VIDEO-DQN-CartPole-v1` | 0, 1 | Perfect balance for 500 steps |
| `VIDEO-DDQN-CartPole-v1` | 0 | Failure: drifts right to x ≈ +1.2, pole falls at step 137 |
| `VIDEO-DDQN-CartPole-v1` | 1 | Success, 500 steps |
| `VIDEO-DDQN-Acrobot-v1` | 0, 1 | Swing-up in 64 / 72 steps _[describe the pumping strategy]_ |
| `VIDEO-DDQN-MountainCar-v0` | 1 | Fast strategy (start x = −0.586): one back-swing, 107 steps |
| `VIDEO-DDQN-MountainCar-v0` | 4 | Slow strategy (start x = −0.469): extra half-swing, 176 steps |

---

## 9. Conclusion

Both DQN and DDQN solved all three environments, with reward shaping needed for MountainCar. The
environment mattered more than the algorithm: Acrobot trained smoothly, CartPole was solved but
unstable to train because of catastrophic forgetting, and MountainCar's sparse reward was impossible
for ε-greedy exploration alone. DDQN's main benefit was **stable value estimates**. DQN's loss diverged
on MountainCar while DDQN's did not, at about 14 % more compute per update. Among the hyperparameters,
the learning rate (0.01 failed everywhere) and the ε decay (0.98 was best everywhere) mattered most,
and γ mattered in proportion to the task's planning horizon.

## 10. Limitations

- **One training seed per configuration.** Run-to-run variance is large (CartPole best avg100 ranged
  143–357 for the same config), so small differences between settings or algorithms are not conclusive.
- **CartPole checkpoints are not equally trained.** The tested DQN model is from episode 999 and the
  DDQN model from about episode 540, where its moving average peaked.
- **MountainCar uses reward shaping** during training, so it is not a pure test of DQN on the original
  task (all scores use the original reward).
- **Inputs are not normalized.** MountainCar velocity is about 25× smaller than position, which may add
  to the instability.
- **Wall-clock times** were measured on a shared CPU (ablation runs in parallel) and include
  environment simulation time.
