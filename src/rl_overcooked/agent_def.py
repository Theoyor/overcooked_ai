"""Your agent: the neural network + the Agent wrapper used for playing.
Shared by train.py (training) and live_play.py (visualisation)."""
import numpy as np

# overcooked-ai uses np.Inf, removed in NumPy 2.0 -> restore the alias before importing it
if not hasattr(np, "Inf"):
    np.Inf = np.inf

import torch
import torch.nn as nn

from overcooked_ai_py.agents.agent import Agent
from overcooked_ai_py.mdp.actions import Action


class ActorCritic(nn.Module):
    """Small MLP: observation -> action logits (6 actions) + state value."""

    def __init__(self, obs_dim, n_actions=Action.NUM_ACTIONS, hidden=128):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(obs_dim, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


def save_checkpoint(path, model, optimizer, meta):
    """meta: dict with layout, obs_dim, hidden, update, total_steps, ..."""
    torch.save({"model": model.state_dict(), "optim": optimizer.state_dict(), "meta": meta}, path)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


class TrainedAgent(Agent):
    """Plays with a saved checkpoint. Works in AgentPair / live_play.py."""

    def __init__(self, checkpoint_path, mlam, stochastic=True):
        ck = load_checkpoint(checkpoint_path)
        self.model = ActorCritic(ck["meta"]["obs_dim"], hidden=ck["meta"]["hidden"])
        self.model.load_state_dict(ck["model"])
        self.model.eval()
        self.mlam, self.stochastic = mlam, stochastic
        self.reset()

    def action(self, state):
        obs = self.mlam.mdp.featurize_state(state, self.mlam)[self.agent_index]
        with torch.no_grad():
            logits, _ = self.model(torch.as_tensor(obs, dtype=torch.float32))
        probs = torch.softmax(logits, -1)
        idx = torch.multinomial(probs, 1).item() if self.stochastic else int(probs.argmax())
        return Action.INDEX_TO_ACTION[idx], {"action_probs": probs.numpy()}
