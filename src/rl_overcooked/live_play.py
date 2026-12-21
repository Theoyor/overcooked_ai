"""Live pygame visualisation of two agents playing Overcooked.

Run:  python live_play.py [--layout cramped_room] [--horizon 400] [--fps 6]
Keys: SPACE pause/resume | RIGHT step once (when paused) | UP/DOWN speed | R restart | ESC/Q quit
To plug in your own agent, edit make_agents() below (subclass Agent, implement action(state)).
"""
import argparse
import os
import sys

import numpy as np
import pygame

# overcooked-ai uses np.Inf, removed in NumPy 2.0 -> restore the alias before importing it
if not hasattr(np, "Inf"):
    np.Inf = np.inf

from agent_def import TrainedAgent
from overcooked_ai_py.agents.agent import Agent, AgentPair, GreedyHumanModel, RandomAgent
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.visualization.state_visualizer import StateVisualizer


class MyAgent(Agent):
    """Template for your own agent. Replace the body of action()."""

    def action(self, state):
        # state.players[self.agent_index] is your player; return (action, info_dict)
        action = Action.STAY
        return action, {}


CHECKPOINT = None  # set from --checkpoint


def make_agents(env):
    if CHECKPOINT:  # your trained agent plays both cooks (self-play policy)
        return AgentPair(TrainedAgent(CHECKPOINT, env.mlam), TrainedAgent(CHECKPOINT, env.mlam))
    # HARDCODED: both players use the built-in greedy heuristic agent.
    # Swap for e.g. AgentPair(MyAgent(), GreedyHumanModel(env.mlam)) or RandomAgent.
    a0 = GreedyHumanModel(env.mlam)
    a1 = GreedyHumanModel(env.mlam)
    return AgentPair(a0, a1)


def new_episode(env, mdp):
    env.reset()
    pair = make_agents(env)
    pair.set_mdp(mdp)
    pair.reset()
    return pair


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--fps", type=float, default=6.0)
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (0 = run until closed)")
    p.add_argument("--checkpoint", default=None, help="e.g. checkpoints/latest.pt (from train.py)")
    args = p.parse_args()
    global CHECKPOINT
    CHECKPOINT = args.checkpoint

    mdp = OvercookedGridworld.from_layout_name(args.layout)
    env = OvercookedEnv.from_mdp(mdp, horizon=args.horizon, info_level=0)
    viz = StateVisualizer()
    pair = new_episode(env, mdp)

    pygame.init()
    first = viz.render_state(env.state, grid=mdp.terrain_mtx, hud_data={"timestep": 0, "score": 0})
    screen = pygame.display.set_mode(first.get_size())
    pygame.display.set_caption(f"Overcooked - {args.layout}")
    clock = pygame.time.Clock()

    fps, paused, score, t, total_steps = args.fps, False, 0, 0, 0
    step_once = False
    running = True
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_RIGHT:
                    step_once = True
                elif e.key == pygame.K_UP:
                    fps = min(fps * 1.5, 60)
                elif e.key == pygame.K_DOWN:
                    fps = max(fps / 1.5, 0.5)
                elif e.key == pygame.K_r:
                    pair = new_episode(env, mdp)
                    score, t = 0, 0

        if (not paused or step_once) and not env.is_done():
            joint = pair.joint_action(env.state)
            joint_action = tuple(a for a, _ in joint)
            infos = [i for _, i in joint]
            _, r, done, _ = env.step(joint_action, infos)
            score += r
            t += 1
            total_steps += 1
            step_once = False
            if done:
                print(f"Episode finished: score={score} in {t} steps. Press R to restart.")

        surf = viz.render_state(env.state, grid=mdp.terrain_mtx,
                                hud_data={"timestep": t, "score": score})
        screen.blit(surf, (0, 0))
        pygame.display.flip()
        clock.tick(fps)

        if args.max_steps and total_steps >= args.max_steps:
            pygame.image.save(screen, os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_frame.png"))
            print(f"max-steps reached, score={score}")
            break

    pygame.quit()


if __name__ == "__main__":
    sys.exit(main())
