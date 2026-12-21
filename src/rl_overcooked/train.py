"""Train an Overcooked agent with PPO self-play (one shared network controls both cooks).

Run:     python train.py --layout cramped_room --total-steps 1000000
Resume:  python train.py --layout cramped_room --resume checkpoints/latest.pt
Outputs: checkpoints/latest.pt (every --save-every updates), checkpoints/best.pt
         (best mean episode soup-reward), checkpoints/final.pt, progress.csv
Watch:   python live_play.py --checkpoint checkpoints/latest.pt
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn

from agent_def import ActorCritic, load_checkpoint, save_checkpoint
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=1_000_000, help="env steps (each = both cooks acting)")
    p.add_argument("--rollout", type=int, default=2048, help="env steps per PPO update")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--shaping-steps", type=int, default=500_000,
                   help="reward shaping (bonus for pot/dish/soup pickups) fades to 0 over this many steps")
    p.add_argument("--save-dir", default="checkpoints")
    p.add_argument("--save-every", type=int, default=10, help="updates between latest.pt saves")
    p.add_argument("--resume", default=None)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.save_dir, exist_ok=True)

    mdp = OvercookedGridworld.from_layout_name(a.layout)
    env = OvercookedEnv.from_mdp(mdp, horizon=a.horizon, info_level=0)
    env.reset()
    obs_dim = len(mdp.featurize_state(env.state, env.mlam)[0])

    model = ActorCritic(obs_dim, hidden=a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    total_steps, update, best = 0, 0, -1e9
    if a.resume:
        ck = load_checkpoint(a.resume)
        assert ck["meta"]["layout"] == a.layout, "checkpoint was trained on another layout"
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optim"])
        total_steps, update = ck["meta"]["total_steps"], ck["meta"]["update"]
        best = ck["meta"].get("best", best)
        print(f"Resumed from {a.resume} at step {total_steps}")

    def meta():
        return dict(layout=a.layout, obs_dim=obs_dim, hidden=a.hidden, update=update,
                    total_steps=total_steps, best=best, horizon=a.horizon)

    log_path = os.path.join(a.save_dir, "progress.csv")
    new_log = not os.path.exists(log_path)
    log_f = open(log_path, "a", newline=""); log = csv.writer(log_f)
    if new_log:
        log.writerow(["update", "total_steps", "mean_ep_sparse_reward", "episodes", "policy_loss", "value_loss", "entropy"])

    obs_now = [torch.as_tensor(o, dtype=torch.float32) for o in mdp.featurize_state(env.state, env.mlam)]
    ep_rewards, t0 = [], time.time()

    while total_steps < a.total_steps:
        shaping = max(0.0, 1.0 - total_steps / max(1, a.shaping_steps))
        T = a.rollout
        O = torch.zeros(T, 2, obs_dim); A = torch.zeros(T, 2, dtype=torch.long)
        LP = torch.zeros(T, 2); V = torch.zeros(T, 2); R = torch.zeros(T, 2); D = torch.zeros(T)
        for t in range(T):
            ob = torch.stack(obs_now)
            with torch.no_grad():
                logits, v = model(ob)
                dist = torch.distributions.Categorical(logits=logits)
                act = dist.sample()
            O[t], A[t], LP[t], V[t] = ob, act, dist.log_prob(act), v
            joint = tuple(Action.INDEX_TO_ACTION[i] for i in act.tolist())
            _, sparse, done, info = env.step(joint)
            # team reward (sparse soup reward shared by both cooks) + fading per-cook shaping
            R[t] = sparse + shaping * torch.tensor(info["shaped_r_by_agent"], dtype=torch.float32)
            D[t] = float(done)
            if done:
                ep_rewards.append(info["episode"]["ep_sparse_r"])
                env.reset()
            obs_now = [torch.as_tensor(o, dtype=torch.float32) for o in mdp.featurize_state(env.state, env.mlam)]
        total_steps += T

        with torch.no_grad():
            _, last_v = model(torch.stack(obs_now))
        # GAE (episodes end by time limit; treated as terminal for simplicity)
        adv = torch.zeros(T, 2); gae = torch.zeros(2)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else V[t + 1]
            nonterm = 1.0 - D[t]
            delta = R[t] + a.gamma * nv * nonterm - V[t]
            gae = delta + a.gamma * a.lam * nonterm * gae
            adv[t] = gae
        ret = adv + V

        bo, ba, blp, badv, bret = O.reshape(-1, obs_dim), A.reshape(-1), LP.reshape(-1), adv.reshape(-1), ret.reshape(-1)
        badv = (badv - badv.mean()) / (badv.std() + 1e-8)
        n = bo.shape[0]
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for i in range(0, n, a.minibatch):
                idx = perm[i:i + a.minibatch]
                logits, v = model(bo[idx])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(ba[idx]) - blp[idx])
                pl = -torch.min(ratio * badv[idx], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * badv[idx]).mean()
                vl = 0.5 * (v - bret[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pl + 0.5 * vl - a.ent * ent
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
        update += 1

        mean_r = float(np.mean(ep_rewards[-10:])) if ep_rewards else float("nan")
        log.writerow([update, total_steps, mean_r, len(ep_rewards), pl.item(), vl.item(), ent.item()]); log_f.flush()
        print(f"update {update:4d} | steps {total_steps:8d} | mean soup reward (last 10 eps) {mean_r:6.1f} "
              f"| shaping {shaping:.2f} | {total_steps / (time.time() - t0 + 1e-9):.0f} steps/s", flush=True)

        if len(ep_rewards) >= 10 and mean_r > best:
            best = mean_r
            save_checkpoint(os.path.join(a.save_dir, "best.pt"), model, opt, meta())
        if update % a.save_every == 0:
            save_checkpoint(os.path.join(a.save_dir, "latest.pt"), model, opt, meta())

    save_checkpoint(os.path.join(a.save_dir, "final.pt"), model, opt, meta())
    save_checkpoint(os.path.join(a.save_dir, "latest.pt"), model, opt, meta())
    print("Done. Saved final.pt / latest.pt")


if __name__ == "__main__":
    main()
