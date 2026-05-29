# VIPER

A retro snake game built with pygame, with an optional mode where you can watch a small neural network learn to play it.

## Run it
- Create a virtual env and activate it
- `pip install -r requirements.txt`
- Run `game/snake.py`

## Home screen
When the game starts you choose between two modes:

- **PLAY** - steer the snake yourself (arrow keys / WASD, 1-5 for speed,
  P or Space to pause).
- **WATCH AI LEARN** - a Deep Q-Learning agent trains in front of you,
  starting from random moves and gradually getting better.

## How the AI works (the short version)
The agent lives in `game/ai.py`. Each turn it reduces the board to 16 numbers
(what is dangerous around the head, which way it is heading, and where the
food is), feeds them through a small neural network, and picks one of four
moves. It remembers what happened and trains itself to prefer moves that led
to food and avoided dying.

The on-screen display makes the learning visible:
- **GAME** - how many games it has played so far.
- **EXPLORE %** - how often it is still moving at random. This starts at 100%
  and falls as it learns to trust the network.
- **AVG** - average score over the last 100 games (this is the number that
  should climb as it learns).
- **SCORE PER GAME** - a live graph of every finished game.
- Coloured dots around the head show the danger sensors the network reads
  (green = safe, red = deadly), and the gold/white line shows the move it just
  chose (gold = the network decided, white = a random exploring move).

AI-screen keys: `1-5` training speed, `Space` pause, `R` wipe the brain and
start over, `Esc` back to the home screen. The best brain is saved to
`game/model/` so a new best score carries over between runs.

> Note: in AI mode the walls are deadly (the snake does not wrap around the
> edges). That is the classic, learnable version of the problem and is what
> makes the AI's progress easy to see.
