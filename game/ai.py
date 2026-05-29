"""
ai.py  —  the "brain" that learns to play VIPER.

This is a Deep Q-Network (DQN) agent, adapted from a PyTorch snake-AI
tutorial and wired into VIPER's grid. Nothing here runs unless the player
picks "WATCH AI LEARN" on the home screen, so the normal game never needs
PyTorch installed.

How the learning works, in plain English
----------------------------------------
* The agent looks at the board and turns it into a short list of 16 numbers
  (the "state") describing what is dangerous around the head, which way the
  snake is heading, and where the food is. See AIEnvironment.get_state.
* A small neural network (ANN) reads those 16 numbers and outputs a score for
  each of the 4 possible moves (right, down, left, up). The highest score is
  the move it thinks is best.
* Early on the network is untrained, so it mostly moves at random
  ("exploration"). As it plays it remembers what happened and slowly trains
  itself to prefer moves that led to eating food and avoided dying. Over time
  it relies less on randomness and more on the network ("exploitation").
* "epsilon" is the chance of making a random move. It starts at 1.0 (always
  random) and decays toward 0.0 (always trust the network) as the agent
  improves. That single number is the clearest dial for "how much has it
  learned".

The environment here mirrors VIPER's look and geometry, but with one rule
change that makes the learning problem the classic, solvable one: in AI mode
the walls are deadly (the snake does NOT wrap around the edges).
"""

import json
import os
import random
from collections import deque

import numpy as np
import torch
from torch import nn, optim
import torch.nn.functional as F

# Board geometry is shared with the human game so the AI plays on an
# identical-looking field.
from snake import COLS, ROWS, Snake, Food


# --- Where the trained brain is stored -------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_FILE = os.path.join(MODEL_DIR, "model.pth")
DATA_FILE = os.path.join(MODEL_DIR, "data.json")

# --- Learning settings (hyperparameters) -----------------------------------
STATE_SIZE = 16            # how many numbers describe the board
ACTION_SIZE = 4           # right, down, left, up
LEARNING_RATE = 0.001     # how big a step the network takes when it learns
GAMMA = 0.9               # how much the agent values future reward vs now
EPSILON_START = 1.0       # start fully random (pure exploration)
EPSILON_MIN = 0.01        # never stop exploring entirely
EPSILON_DECAY = 0.992     # multiply epsilon by this after every game
BATCH_SIZE = 1000         # memories sampled per training step
MEMORY_SIZE = 100_000     # how many past moves to remember
TAU = 1e-2                # how gently the target network follows the main one
LEARN_EVERY = 4           # train once every N moves

# --- Rewards the agent feels -----------------------------------------------
REWARD_FOOD = 10.0
REWARD_DEATH = -10.0
REWARD_STEP = -0.01       # a tiny nudge so it does not wander forever

# Absolute move directions, indexed by the network's output (0..3).
# 0 = right, 1 = down, 2 = left, 3 = up
ACTION_VECTORS = [(1, 0), (0, 1), (-1, 0), (0, -1)]
ACTION_NAMES = ["RIGHT", "DOWN", "LEFT", "UP"]


class ANN(nn.Module):
    """A tiny two-layer network: 16 inputs -> 64 hidden -> 4 move scores."""

    def __init__(self, state_size=STATE_SIZE, action_size=ACTION_SIZE):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        return self.fc2(x)


class ReplayMemory:
    """A rolling log of past moves the agent trains on (experience replay)."""

    def __init__(self, capacity):
        self.memory = deque(maxlen=capacity)

    def push(self, event):
        # event = (state, action, reward, next_state, done)
        self.memory.append(event)

    def sample(self, k):
        batch = random.sample(self.memory, k)
        states = torch.from_numpy(np.vstack([e[0] for e in batch])).float()
        actions = torch.tensor([e[1] for e in batch]).long().unsqueeze(1)
        rewards = torch.tensor([e[2] for e in batch]).float().unsqueeze(1)
        next_states = torch.from_numpy(np.vstack([e[3] for e in batch])).float()
        dones = torch.tensor([e[4] for e in batch]).float().unsqueeze(1)
        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.memory)


class Agent:
    """Chooses moves, remembers outcomes, and trains the network."""

    def __init__(self):
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.local_network = ANN().to(self.device)
        self.target_network = ANN().to(self.device)
        self.target_network.load_state_dict(self.local_network.state_dict())
        self.optimizer = optim.Adam(self.local_network.parameters(), lr=LEARNING_RATE)
        self.memory = ReplayMemory(MEMORY_SIZE)
        self.t_step = 0

        self.epsilon = EPSILON_START
        # Useful read-outs for the on-screen display:
        self.last_action = 0
        self.last_explored = True
        self.last_q_values = [0.0, 0.0, 0.0, 0.0]

    def act(self, state):
        """Pick a move. Returns the chosen action index (0..3)."""
        # Roll the dice: explore (random) vs exploit (trust the network).
        if random.random() < self.epsilon:
            self.last_explored = True
            self.last_action = random.randint(0, ACTION_SIZE - 1)
            return self.last_action

        state_t = torch.from_numpy(state).float().unsqueeze(0).to(self.device)
        self.local_network.eval()
        with torch.no_grad():
            q_values = self.local_network(state_t)
        self.local_network.train()
        self.last_q_values = q_values.squeeze(0).tolist()
        self.last_explored = False
        self.last_action = int(torch.argmax(q_values).item())
        return self.last_action

    def remember(self, state, action, reward, next_state, done):
        """Store one move and train every few moves."""
        self.memory.push((state, action, reward, next_state, done))
        self.t_step = (self.t_step + 1) % LEARN_EVERY
        if self.t_step == 0 and len(self.memory) > BATCH_SIZE:
            self._learn(self.memory.sample(BATCH_SIZE))

    def _learn(self, experiences):
        states, actions, rewards, next_states, dones = experiences
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        # What the network currently predicts for the moves it took.
        q_expected = self.local_network(states).gather(1, actions)
        # What it should have predicted, using the steadier target network.
        next_q = self.target_network(next_states).detach().max(1)[0].unsqueeze(1)
        q_targets = rewards + GAMMA * next_q * (1 - dones)

        loss = F.mse_loss(q_expected, q_targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self._soft_update()

    def _soft_update(self):
        """Nudge the target network a little toward the main one."""
        for target_p, local_p in zip(self.target_network.parameters(),
                                     self.local_network.parameters()):
            target_p.data.copy_(TAU * local_p.data + (1.0 - TAU) * target_p.data)

    def decay_epsilon(self):
        self.epsilon = max(EPSILON_MIN, self.epsilon * EPSILON_DECAY)

    # -- saving / loading the brain ----------------------------------------
    def save(self, best_score):
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(self.local_network.state_dict(), MODEL_FILE)
        with open(DATA_FILE, "w") as f:
            json.dump({"record": int(best_score),
                       "epsilon": float(self.epsilon)}, f, indent=4)

    @staticmethod
    def load_best_score():
        try:
            with open(DATA_FILE) as f:
                return int(json.load(f).get("record", 0))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return 0


class AIEnvironment:
    """
    A VIPER board the agent can drive and learn from.

    It re-uses VIPER's Snake and Food objects (so it looks identical to the
    human game) but adds the bits a reinforcement-learning agent needs:
    a numeric state, a reward signal, and walls that end the game.
    """

    def __init__(self, color):
        self.color = color
        self.reset()

    def reset(self):
        self.snake = Snake(self.color, length=1)
        # Start in the middle, heading right.
        self.snake.cells = [(COLS // 2, ROWS // 2)]
        self.snake.direction = (1, 0)
        self.snake.pending = (1, 0)
        self.food = Food()
        self.score = 0
        self.frame = 0          # steps since the episode started
        self._place_food()
        return self.get_state()

    def _place_food(self):
        free = [(x, y) for x in range(COLS) for y in range(ROWS)
                if (x, y) not in self.snake.cells]
        if free:
            self.food.x, self.food.y = random.choice(free)

    def _is_danger(self, cell):
        """True if stepping onto this cell would end the game (wall or body)."""
        x, y = cell
        if not (0 <= x < COLS and 0 <= y < ROWS):
            return 1
        if (x, y) in self.snake.cells[1:]:
            return 1
        return 0

    def get_state(self):
        """Turn the board into the 16 numbers the network reads."""
        hx, hy = self.snake.cells[0]
        d = self.snake.direction

        state = [
            # Danger in the 4 cardinal directions ...
            self._is_danger((hx - 1, hy)),      # left
            self._is_danger((hx + 1, hy)),      # right
            self._is_danger((hx, hy - 1)),      # up
            self._is_danger((hx, hy + 1)),      # down
            # ... and the 4 diagonals.
            self._is_danger((hx - 1, hy - 1)),  # left-up
            self._is_danger((hx - 1, hy + 1)),  # left-down
            self._is_danger((hx + 1, hy - 1)),  # right-up
            self._is_danger((hx + 1, hy + 1)),  # right-down
            # Which way the snake is currently moving.
            int(d == (-1, 0)),                  # going left
            int(d == (1, 0)),                   # going right
            int(d == (0, -1)),                  # going up
            int(d == (0, 1)),                   # going down
            # Where the food is, relative to the head.
            int(self.food.x < hx),              # food is left
            int(self.food.x > hx),              # food is right
            int(self.food.y < hy),              # food is up
            int(self.food.y > hy),              # food is down
        ]
        return np.array(state, dtype=int)

    def step(self, action):
        """
        Apply a move. Returns (reward, done, score).
        action is 0..3 -> right, down, left, up.
        """
        self.frame += 1
        dx, dy = ACTION_VECTORS[action]
        # Block a 180-degree reversal (it would be instant suicide), exactly
        # like the human controls do.
        if (dx, dy) != (-self.snake.direction[0], -self.snake.direction[1]):
            self.snake.direction = (dx, dy)
        self.snake.pending = self.snake.direction

        hx, hy = self.snake.cells[0]
        nx, ny = hx + self.snake.direction[0], hy + self.snake.direction[1]

        # Did we die? (wall, or our own body -- tail is leaving so ignore it)
        hit_wall = not (0 <= nx < COLS and 0 <= ny < ROWS)
        hit_body = (nx, ny) in self.snake.cells[:-1]
        if hit_wall or hit_body:
            return REWARD_DEATH, True, self.score

        self.snake.cells.insert(0, (nx, ny))
        if (nx, ny) == (self.food.x, self.food.y):
            self.score += 1
            self.frame = 0      # reset the patience clock after eating
            if len(self.snake.cells) >= COLS * ROWS:
                return REWARD_FOOD, True, self.score   # board solved!
            self._place_food()
            return REWARD_FOOD, False, self.score

        self.snake.cells.pop()  # normal move: tail follows the head

        # Patience: if it wanders too long without eating, end the round so
        # training does not stall on a snake circling forever.
        if self.frame > 80 * len(self.snake.cells):
            return REWARD_STEP, True, self.score

        return REWARD_STEP, False, self.score
