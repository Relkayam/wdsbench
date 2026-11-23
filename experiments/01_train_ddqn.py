"""Train the Double DQN agent on randomly generated scenarios (training set only).

Training distribution:
  demand shape   : random three-peak SGD weekly profiles (demand.random_params)
  realisation    : hourly AR(1) noise, sigma = 0.05
  storage ratio  : RV ~ log-uniform [0.05, 1.5] days
  pumping ratio  : PCR ~ uniform [1.8, 4.0]
  tariff         : IEC 2023 high-voltage, summer
Evaluation (later scripts) uses the controlled shape variants, the eight
archetypes and a fresh random set, none of which is seen during training.
"""
import sys, time, json
import numpy as np
sys.path.insert(0, ".")
from wdsbench.system import make_tariff, MEKOROT_STATION
from wdsbench.demand import weekly_profile, random_params
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.ddqn import DDQNAgent

N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
tar = make_tariff("summer")


def sampler(rng):
    PCR = rng.uniform(1.8, 4.0)
    Qbar = MEKOROT_STATION.Qmax / PCR
    D = weekly_profile(random_params(rng), Qbar)
    D = realisation(D, 0.05, int(rng.integers(1_000_000)))
    RV = float(np.exp(rng.uniform(np.log(0.05), np.log(1.5))))
    return make_scenario(D, RV, tar)


t0 = time.time()
agent = DDQNAgent(seed=2026, hidden=(128, 128), gamma=0.995, lr=3e-4)
hist = agent.train(sampler, n_episodes=N_EP, buffer=150_000, batch=64, eps_frac=0.5,
                   target_every=2000, warmup=5000, log_every=200)
agent.save("results/ddqn_agent.npz")
np.save("results/ddqn_training_returns.npy", hist)
json.dump({"episodes": N_EP, "train_time_s": time.time() - t0}, open("results/ddqn_training.json", "w"))
print("done", time.time() - t0)
