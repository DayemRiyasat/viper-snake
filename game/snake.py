"""
VIPER  —  a simple retro snake game built with pygame.

From the home screen you can either play the game yourself or watch a small
neural network learn to play it (see ai.py). The game is a state machine:

    HOME -> MENU -> PLAYING -> GAME_OVER -> (MENU or PLAYING)
    HOME -> AI_LEARN

Controls (human game)
    Arrow keys / WASD ... steer
    1-5 ................. game speed (slow -> fast)
    P / Space ........... pause
    Enter ............... select / restart
    Esc ................. back / quit
    Mouse ............... click a colour in the menu to pick your snake

Controls (AI learning screen)
    1-5 ................. how fast the AI trains (moves shown per frame)
    Space .............. pause / resume training
    R .................. wipe the brain and start learning from scratch
    Esc ................ back to the home screen
"""

import json
import os

import pygame

# --- Board geometry ---------------------------------------------------------
COLS, ROWS = 20, 20            # play field measured in cells
CELL = 38                      # pixel size of one cell
PLAY_W = COLS * CELL
PLAY_H = ROWS * CELL
HEADER = 84                    # top bar that holds the score readout
MARGIN = 20                    # breathing room around the board
WIDTH = PLAY_W + MARGIN * 2
HEIGHT = HEADER + PLAY_H + MARGIN * 2
PLAY_X = MARGIN                # top-left of the play field
PLAY_Y = HEADER + MARGIN

# --- Colours (a green monochrome LCD, like an old Nokia / Game Boy screen) --
BG = (14, 18, 14)              # the device shell around the screen
FIELD = (28, 36, 28)           # the lit LCD "glass" / play area
GRID = (40, 52, 40)            # unlit pixel dots, barely there
GRID_BOLD = (48, 62, 48)       # every 5th dot, a touch brighter
BORDER = (66, 86, 66)          # bezel line around the screen
TEXT = (150, 220, 130)         # the phosphor "ink"
TEXT_DIM = (84, 112, 84)       # dimmer ink for labels and hints
GOLD = (208, 184, 96)          # a warm backlight accent (records only)
FOOD = (170, 235, 150)         # food reads as the brightest lit pixels
INK = TEXT                     # alias used by the menu / home screens

# Selectable snake "phosphor" colours: (name, colour). On a mono LCD the
# snake is the one thing that changes hue -- pick the glow of your screen.
SNAKE_SKINS = [
    ("TOXIC",   (150, 230, 110)),
    ("CYAN",    (96, 220, 220)),
    ("MAGENTA", (235, 120, 160)),
    ("AMBER",   (235, 190, 96)),
    ("VIOLET",  (172, 150, 240)),
]

# Speed levels mapped to milliseconds between snake steps (lower == faster).
SPEED_LEVELS = {1: 200, 2: 150, 3: 110, 4: 80, 5: 55}
SPEED_KEYS = {pygame.K_1: 1, pygame.K_2: 2, pygame.K_3: 3,
              pygame.K_4: 4, pygame.K_5: 5}
DEFAULT_SPEED = 3

# --- States -----------------------------------------------------------------
HOME, MENU, PLAYING, PAUSED, GAME_OVER, AI_LEARN = (
    "home", "menu", "playing", "paused", "game_over", "ai_learn")

# AI training speed: keys 1-5 map to how many moves the agent takes per drawn
# frame. Higher = faster learning, but harder to follow each decision.
AI_SPEED_STEPS = {1: 1, 2: 2, 3: 5, 4: 15, 5: 40}
AI_DEFAULT_SPEED = 2
# A fixed colour for the AI's snake so it reads as "the machine".
AI_COLOR = (96, 220, 220)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESOURCES_DIR = os.path.join(BASE_DIR, "resources")
DATA_FILE = os.path.join(RESOURCES_DIR, "data.json")


def lighten(color, t):
    """Mix a colour toward white; t runs 0 (colour) -> 1 (white)."""
    return tuple(int(c + (255 - c) * t) for c in color)


def load_font(size, bold=True):
    """Pick the most retro monospace face the system offers."""
    for name in ("Press Start 2P", "Consolas", "Courier New", "Lucida Console"):
        path = pygame.font.match_font(name, bold=bold)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.SysFont("monospace", size, bold=bold)


def cell_center(cx, cy):
    """Pixel centre of a grid cell."""
    return PLAY_X + cx * CELL + CELL // 2, PLAY_Y + cy * CELL + CELL // 2


# A hand-plotted "fat pixel" apple, so the food looks drawn rather than
# generated. A space is an unlit pixel; any other character is lit.
APPLE = [
    "   #   ",
    "  ##   ",
    " ##### ",
    "#######",
    "#######",
    "#######",
    " ##### ",
]


def blit_pixels(surface, bitmap, left, top, psize, color):
    """Stamp a fat-pixel sprite: each lit character becomes a psize square."""
    for ry, row in enumerate(bitmap):
        for rx, ch in enumerate(row):
            if ch != " ":
                pygame.draw.rect(surface, color,
                                 (left + rx * psize, top + ry * psize,
                                  psize, psize))


class Snake:
    def __init__(self, color, length=4):
        self.color = color
        # Body cells in grid coordinates; index 0 is the head.
        start_x, start_y = COLS // 2, ROWS // 2
        self.cells = [(start_x - i, start_y) for i in range(length)]
        self.direction = (1, 0)
        self.pending = (1, 0)

    @property
    def length(self):
        return len(self.cells)

    def set_direction(self, dx, dy):
        # Block 180° reversals, which would be an instant self-collision.
        if (dx, dy) != (-self.direction[0], -self.direction[1]):
            self.pending = (dx, dy)

    def step(self):
        self.direction = self.pending
        hx, hy = self.cells[0]
        nx = (hx + self.direction[0]) % COLS
        ny = (hy + self.direction[1]) % ROWS
        self.cells.insert(0, (nx, ny))
        self.cells.pop()  # tail removed unless grow() re-added it

    def grow(self):
        self.cells.append(self.cells[-1])

    def hits_self(self):
        return self.cells[0] in self.cells[1:]

    def draw(self, surface, glow_layer=None):
        head_color = lighten(self.color, 0.25)
        gap = 4  # the dark screen shows between segments, like an LCD matrix
        for i, (cx, cy) in enumerate(self.cells):
            px, py = PLAY_X + cx * CELL, PLAY_Y + cy * CELL
            rect = pygame.Rect(px + gap, py + gap, CELL - 2 * gap, CELL - 2 * gap)
            # Flat blocks, hard corners -- no glow, no rounding.
            pygame.draw.rect(surface, head_color if i == 0 else self.color, rect)
        self._draw_eyes(surface)

    def _draw_eyes(self, surface):
        # A single unlit pixel punched into the head, nudged the way it's
        # heading -- enough to read direction without going cartoonish.
        cx, cy = cell_center(*self.cells[0])
        dx, dy = self.direction
        p = max(3, CELL // 9)
        ex = int(cx + dx * CELL * 0.18 - p / 2)
        ey = int(cy + dy * CELL * 0.18 - p / 2)
        pygame.draw.rect(surface, FIELD, (ex, ey, p, p))


class Food:
    def __init__(self):
        self.x, self.y = COLS - 5, ROWS // 2

    def relocate(self, snake):
        free = [(x, y) for x in range(COLS) for y in range(ROWS)
                if (x, y) not in snake.cells]
        if not free:
            return
        # Pick a varied free cell without seeding the global random module.
        idx = (snake.cells[0][0] * 31 + snake.cells[0][1] * 17
               + snake.length * 7 + pygame.time.get_ticks()) % len(free)
        self.x, self.y = free[idx]

    def draw(self, surface, glow_layer=None):
        psize = max(2, CELL // 9)
        w, h = psize * len(APPLE[0]), psize * len(APPLE)
        left = PLAY_X + self.x * CELL + (CELL - w) // 2
        top = PLAY_Y + self.y * CELL + (CELL - h) // 2
        blit_pixels(surface, APPLE, left, top, psize, FOOD)


class Game:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("VIPER")
        self.surface = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.f_huge = load_font(58)
        self.f_big = load_font(34)
        self.f_mid = load_font(22)
        self.f_small = load_font(15)

        self.background = self._build_background()

        self.record = self._load_record()
        self.skin_index = 0
        self.speed_level = DEFAULT_SPEED
        self.state = HOME
        self.home_index = 0          # 0 = PLAY, 1 = WATCH AI LEARN
        self.score = 0
        self.snake = None
        self.food = None
        self.move_accum = 0.0

        # --- AI learning state (only populated once that mode is opened) ----
        self.ai_agent = None         # the neural-network agent (ai.Agent)
        self.ai_env = None           # the board it learns on (ai.AIEnvironment)
        self.ai_error = None         # message if PyTorch/numpy are missing
        self.ai_paused = False
        self.ai_speed = AI_DEFAULT_SPEED
        self.ai_episode = 0
        self.ai_best = 0             # best score this session
        self.ai_best_ever = 0        # best score across all past sessions
        self.ai_scores = []          # one final score per finished episode
        self.ai_state = None         # latest 16-number state (for the display)

    # -- persistence --------------------------------------------------------
    def _load_record(self):
        try:
            with open(DATA_FILE) as f:
                return int(json.load(f).get("record", 0))
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return 0

    def _save_record(self):
        os.makedirs(RESOURCES_DIR, exist_ok=True)
        with open(DATA_FILE, "w") as f:
            json.dump({"record": self.record}, f, indent=4)

    # -- prebuilt background ------------------------------------------------
    def _build_background(self):
        bg = pygame.Surface((WIDTH, HEIGHT))
        bg.fill(BG)

        # The LCD "glass" -- a flat panel with hard, squared-off corners.
        field = pygame.Rect(PLAY_X, PLAY_Y, PLAY_W, PLAY_H)
        pygame.draw.rect(bg, FIELD, field)

        # The unlit pixel matrix: a faint dot in every cell so the empty
        # screen still reads as an LCD waiting to light up.
        dot = max(2, CELL // 9)
        for r in range(ROWS):
            for c in range(COLS):
                cx = PLAY_X + c * CELL + CELL // 2
                cy = PLAY_Y + r * CELL + CELL // 2
                color = GRID_BOLD if (c % 5 == 0 and r % 5 == 0) else GRID
                pygame.draw.rect(bg, color,
                                 (cx - dot // 2, cy - dot // 2, dot, dot))

        # A double bezel, the way a cheap LCD sits in its plastic shell.
        pygame.draw.rect(bg, BORDER, field, width=2)
        pygame.draw.rect(bg, TEXT_DIM, field.inflate(8, 8), width=1)
        return bg

    # -- helpers ------------------------------------------------------------
    def _text(self, font, msg, color, center=None, topleft=None):
        label = font.render(msg, True, color)
        rect = label.get_rect()
        if center:
            rect.center = center
        else:
            rect.topleft = topleft
        self.surface.blit(label, rect)
        return rect

    def _dim(self):
        veil = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        veil.fill((10, 14, 10, 190))
        self.surface.blit(veil, (0, 0))

    def _swatch_centers(self):
        """Screen positions of the colour swatches shown in the menu."""
        gap = 96
        x0 = WIDTH // 2 - (len(SNAKE_SKINS) - 1) * gap // 2
        return [(x0 + i * gap, 360) for i in range(len(SNAKE_SKINS))]

    def _home_buttons(self):
        """Rectangles for the two home-screen choices (PLAY / WATCH AI)."""
        bw, bh, gap = 520, 110, 36
        x = WIDTH // 2 - bw // 2
        y0 = 330
        return [pygame.Rect(x, y0 + i * (bh + gap), bw, bh) for i in range(2)]

    # -- rounds -------------------------------------------------------------
    def start_round(self):
        _, color = SNAKE_SKINS[self.skin_index]
        self.snake = Snake(color)
        self.food = Food()
        self.food.relocate(self.snake)
        self.score = 0
        self.move_accum = 0.0
        self.state = PLAYING

    def _tick_play(self, dt):
        self.move_accum += dt
        interval = SPEED_LEVELS[self.speed_level]
        while self.move_accum >= interval:
            self.move_accum -= interval
            self.snake.step()
            if self.snake.cells[0] == (self.food.x, self.food.y):
                self.score += 1
                self.snake.grow()
                self.food.relocate(self.snake)
                if self.score > self.record:
                    self.record = self.score
                    self._save_record()
            if self.snake.hits_self():
                self.state = GAME_OVER
                break

    # -- AI learning --------------------------------------------------------
    def start_ai_learn(self):
        """Open the AI screen, importing the brain lazily so the normal game
        never needs PyTorch/numpy installed."""
        try:
            import ai  # noqa: F401  (imported here on purpose)
        except Exception as exc:                      # torch/numpy missing, etc.
            self.ai_error = str(exc)
            self.state = AI_LEARN
            return

        self.ai_error = None
        self._ai = ai
        self.ai_agent = ai.Agent()
        self.ai_env = ai.AIEnvironment(AI_COLOR)
        self.ai_best_ever = ai.Agent.load_best_score()
        self.ai_paused = False
        self.ai_episode = 1
        self.ai_best = 0
        self.ai_scores = []
        self.ai_state = self.ai_env.get_state()
        self.state = AI_LEARN

    def reset_ai_brain(self):
        """Throw away everything learned and start fresh (the R key)."""
        if self.ai_error is not None:
            return
        self.ai_agent = self._ai.Agent()
        self.ai_env.reset()
        self.ai_paused = False
        self.ai_episode = 1
        self.ai_best = 0
        self.ai_scores = []
        self.ai_state = self.ai_env.get_state()

    def _tick_ai(self):
        """Run a batch of AI moves for this frame and train as we go."""
        if self.ai_agent is None or self.ai_paused:
            return
        for _ in range(AI_SPEED_STEPS[self.ai_speed]):
            state = self.ai_env.get_state()
            action = self.ai_agent.act(state)
            reward, done, score = self.ai_env.step(action)
            next_state = self.ai_env.get_state()
            self.ai_agent.remember(state, action, reward, next_state, done)
            self.ai_state = state

            if done:
                self.ai_scores.append(score)
                self.ai_best = max(self.ai_best, score)
                if score > self.ai_best_ever:
                    self.ai_best_ever = score
                    self.ai_agent.save(self.ai_best_ever)
                self.ai_agent.decay_epsilon()
                self.ai_episode += 1
                self.ai_env.reset()
                # When watching slowly, stop after a death so the eye can
                # follow each new game from the start.
                if AI_SPEED_STEPS[self.ai_speed] == 1:
                    break

    # -- drawing screens ----------------------------------------------------
    def _draw_hud(self):
        self._text(self.f_small, "SCORE", TEXT_DIM, topleft=(MARGIN + 6, 18))
        self._text(self.f_big, f"{self.score:03d}", TEXT, topleft=(MARGIN + 6, 36))

        self._text(self.f_small, "HIGH SCORE", TEXT_DIM,
                   topleft=(WIDTH - MARGIN - 150, 18))
        self._text(self.f_big, f"{self.record:03d}", GOLD,
                   topleft=(WIDTH - MARGIN - 150, 36))

        _, color = SNAKE_SKINS[self.skin_index]
        self._text(self.f_mid, "VIPER", color, center=(WIDTH // 2, 32))
        self._text(self.f_small, f"SPEED {self.speed_level}", TEXT_DIM,
                   center=(WIDTH // 2, 58))

    def draw_game(self):
        self.surface.blit(self.background, (0, 0))
        self.food.draw(self.surface)
        self.snake.draw(self.surface)
        self._draw_hud()

        if self.state == PAUSED:
            self._dim()
            self._text(self.f_big, "PAUSED", TEXT, center=(WIDTH // 2, HEIGHT // 2))
            self._text(self.f_small, "press P or SPACE to resume", TEXT_DIM,
                       center=(WIDTH // 2, HEIGHT // 2 + 40))

    def draw_home(self):
        self.surface.blit(self.background, (0, 0))
        accent = AI_COLOR

        self._text(self.f_huge, "VIPER", INK, center=(WIDTH // 2, 150))
        self._text(self.f_small, "PLAY IT  -  OR  -  WATCH AN AI LEARN IT",
                   TEXT_DIM, center=(WIDTH // 2, 205))

        labels = [
            ("PLAY", "steer the snake yourself", SNAKE_SKINS[0][1]),
            ("WATCH AI LEARN", "a neural net trains in front of you", accent),
        ]
        for i, (rect, (title, sub, col)) in enumerate(zip(self._home_buttons(),
                                                          labels)):
            selected = i == self.home_index
            if selected:
                # Inverted highlight bar -- the way an old phone marks a choice.
                pygame.draw.rect(self.surface, col, rect)
                self._text(self.f_big, title, BG,
                           center=(rect.centerx, rect.centery - 16))
                self._text(self.f_small, sub, BG,
                           center=(rect.centerx, rect.centery + 26))
            else:
                pygame.draw.rect(self.surface, BORDER, rect, width=2)
                self._text(self.f_big, title, TEXT_DIM,
                           center=(rect.centerx, rect.centery - 16))
                self._text(self.f_small, sub, TEXT_DIM,
                           center=(rect.centerx, rect.centery + 26))

        self._text(self.f_small, "use UP / DOWN then ENTER, or click a panel",
                   TEXT_DIM, center=(WIDTH // 2, 640))
        self._text(self.f_small, f"HIGH SCORE  {self.record:03d}", GOLD,
                   center=(WIDTH // 2, 690))

    # -- AI learning screen -------------------------------------------------
    def _draw_ai_sensors(self):
        """Show what the AI 'feels' around its head and which way it chose."""
        if self.ai_state is None:
            return
        hx, hy = self.ai_env.snake.cells[0]
        cx, cy = cell_center(hx, hy)
        # The first four state numbers are danger left/right/up/down.
        offsets = {"left": (-1, 0, 0), "right": (1, 0, 1),
                   "up": (0, -1, 2), "down": (0, 1, 3)}
        for dx, dy, idx in offsets.values():
            danger = self.ai_state[idx]
            mx = cx + dx * CELL
            my = cy + dy * CELL
            # Danger lights up an alert pixel; safe stays calm phosphor.
            col = (220, 110, 90) if danger else INK
            pygame.draw.rect(self.surface, col, (mx - 4, my - 4, 8, 8))
            pygame.draw.rect(self.surface, FIELD, (mx - 4, my - 4, 8, 8), 1)

        # An arrow from the head showing the move it just chose.
        adx, ady = [(1, 0), (0, 1), (-1, 0), (0, -1)][self.ai_agent.last_action]
        tip = (cx + adx * CELL, cy + ady * CELL)
        arrow_col = GOLD if not self.ai_agent.last_explored else TEXT
        pygame.draw.line(self.surface, arrow_col, (cx, cy), tip, 3)
        pygame.draw.rect(self.surface, arrow_col, (tip[0] - 4, tip[1] - 4, 8, 8))

    def _draw_sparkline(self):
        """A little graph of the score from each finished game."""
        if len(self.ai_scores) < 2:
            return
        box = pygame.Rect(PLAY_X + 14, PLAY_Y + 14, 240, 96)
        bg = pygame.Surface(box.size, pygame.SRCALPHA)
        bg.fill((12, 16, 12, 180))
        self.surface.blit(bg, box.topleft)
        pygame.draw.rect(self.surface, BORDER, box, width=1)
        self._text(self.f_small, "SCORE PER GAME", TEXT_DIM,
                   topleft=(box.x + 10, box.y + 6))

        data = self.ai_scores[-120:]
        top = max(max(data), 1)
        plot = box.inflate(-24, -44)
        plot.move_ip(0, 12)
        pts = []
        for i, s in enumerate(data):
            px = plot.x + (plot.w * i / max(len(data) - 1, 1))
            py = plot.bottom - (plot.h * s / top)
            pts.append((px, py))
        if len(pts) >= 2:
            pygame.draw.lines(self.surface, AI_COLOR, False, pts, 2)
        self._text(self.f_small, f"{top}", TEXT_DIM,
                   topleft=(box.right - 34, box.y + 6))

    def _draw_ai_hud(self):
        eps_pct = int(round(self.ai_agent.epsilon * 100))
        avg = (sum(self.ai_scores[-100:]) / len(self.ai_scores[-100:])
               if self.ai_scores else 0.0)

        self._text(self.f_small, "GAME", TEXT_DIM, topleft=(MARGIN + 6, 16))
        self._text(self.f_big, f"{self.ai_episode}", TEXT,
                   topleft=(MARGIN + 6, 34))

        self._text(self.f_small, "SCORE", TEXT_DIM, topleft=(MARGIN + 110, 16))
        self._text(self.f_big, f"{self.ai_env.score:03d}", AI_COLOR,
                   topleft=(MARGIN + 110, 34))

        self._text(self.f_small, "BEST EVER", TEXT_DIM,
                   topleft=(WIDTH - MARGIN - 150, 16))
        self._text(self.f_big, f"{self.ai_best_ever:03d}", GOLD,
                   topleft=(WIDTH - MARGIN - 150, 34))

        # Centre: a clear read-out of how much it is still guessing.
        mode = "EXPLORING" if self.ai_agent.last_explored else "EXPLOITING"
        self._text(self.f_mid, "AI LEARNING", AI_COLOR, center=(WIDTH // 2, 26))
        self._text(self.f_small, f"{mode}  .  EXPLORE {eps_pct:02d}%  .  AVG {avg:.1f}",
                   TEXT_DIM, center=(WIDTH // 2, 54))

    def draw_ai(self):
        self.surface.blit(self.background, (0, 0))

        if self.ai_error is not None:
            self._dim()
            self._text(self.f_big, "AI MODE NEEDS PYTORCH", FOOD,
                       center=(WIDTH // 2, HEIGHT // 2 - 70))
            self._text(self.f_small, "install the extras, then reopen this screen:",
                       TEXT_DIM, center=(WIDTH // 2, HEIGHT // 2 - 20))
            self._text(self.f_mid, "pip install torch numpy", TEXT,
                       center=(WIDTH // 2, HEIGHT // 2 + 18))
            self._text(self.f_small, "ESC  back to home", TEXT_DIM,
                       center=(WIDTH // 2, HEIGHT // 2 + 80))
            return

        self.ai_env.food.draw(self.surface)
        self.ai_env.snake.draw(self.surface)

        self._draw_ai_sensors()
        self._draw_sparkline()
        self._draw_ai_hud()

        # Footer hint, sitting in the bottom margin.
        self._text(self.f_small,
                   f"SPEED {self.ai_speed} (1-5)   SPACE pause   R reset brain   ESC home",
                   TEXT_DIM, center=(WIDTH // 2, HEIGHT - MARGIN + 2))

        if self.ai_paused:
            self._dim()
            self._text(self.f_big, "PAUSED", TEXT, center=(WIDTH // 2, HEIGHT // 2))
            self._text(self.f_small, "press SPACE to resume training", TEXT_DIM,
                       center=(WIDTH // 2, HEIGHT // 2 + 40))

    def draw_menu(self):
        self.surface.blit(self.background, (0, 0))
        _, color = SNAKE_SKINS[self.skin_index]

        self._text(self.f_huge, "VIPER", color, center=(WIDTH // 2, 150))
        self._text(self.f_small, "A RETRO SNAKE", TEXT_DIM, center=(WIDTH // 2, 200))
        self._text(self.f_mid, "CHOOSE YOUR SNAKE", TEXT, center=(WIDTH // 2, 300))
        self._text(self.f_small, "click a colour or use the arrow keys", TEXT_DIM,
                   center=(WIDTH // 2, 330))

        for i, (cx, cy) in enumerate(self._swatch_centers()):
            name, swatch_color = SNAKE_SKINS[i]
            selected = i == self.skin_index
            box = pygame.Rect(0, 0, 48, 48)
            box.center = (cx, cy)
            pygame.draw.rect(self.surface, swatch_color, box.inflate(-14, -14))
            if selected:
                pygame.draw.rect(self.surface, TEXT, box, width=2)
            self._text(self.f_small, name, TEXT if selected else TEXT_DIM,
                       center=(cx, cy + 44))

        self._text(self.f_small, f"SPEED  <  {self.speed_level}  >   (keys 1-5)",
                   TEXT_DIM, center=(WIDTH // 2, 470))
        self._text(self.f_small, "ARROWS / WASD  move      P  pause", TEXT_DIM,
                   center=(WIDTH // 2, 540))
        self._text(self.f_mid, "PRESS ENTER TO PLAY", color, center=(WIDTH // 2, 600))
        self._text(self.f_small, f"HIGH SCORE  {self.record:03d}", GOLD,
                   center=(WIDTH // 2, 660))

    def draw_game_over(self):
        self.draw_game()  # frozen board underneath
        self._dim()
        self._text(self.f_big, "GAME OVER", FOOD,
                   center=(WIDTH // 2, HEIGHT // 2 - 80))
        self._text(self.f_mid, f"SCORE  {self.score:03d}", TEXT,
                   center=(WIDTH // 2, HEIGHT // 2 - 10))
        if self.score >= self.record and self.score > 0:
            self._text(self.f_mid, "NEW HIGH SCORE!", GOLD,
                       center=(WIDTH // 2, HEIGHT // 2 + 30))
        else:
            self._text(self.f_small, f"HIGH SCORE  {self.record:03d}", GOLD,
                       center=(WIDTH // 2, HEIGHT // 2 + 30))
        self._text(self.f_small, "ENTER  play again      ESC  menu", TEXT_DIM,
                   center=(WIDTH // 2, HEIGHT // 2 + 90))

    # -- input --------------------------------------------------------------
    def _handle_key(self, key):
        # Number keys mean game speed during human play, but training speed on
        # the AI screen.
        if key in SPEED_KEYS:
            if self.state == AI_LEARN:
                self.ai_speed = SPEED_KEYS[key]
            else:
                self.speed_level = SPEED_KEYS[key]

        if self.state == HOME:
            if key in (pygame.K_UP, pygame.K_w, pygame.K_LEFT, pygame.K_a):
                self.home_index = (self.home_index - 1) % 2
            elif key in (pygame.K_DOWN, pygame.K_s, pygame.K_RIGHT, pygame.K_d):
                self.home_index = (self.home_index + 1) % 2
            elif key in (pygame.K_RETURN, pygame.K_SPACE):
                self._enter_home_choice()

        elif self.state == MENU:
            if key in (pygame.K_LEFT, pygame.K_a):
                self.skin_index = (self.skin_index - 1) % len(SNAKE_SKINS)
            elif key in (pygame.K_RIGHT, pygame.K_d):
                self.skin_index = (self.skin_index + 1) % len(SNAKE_SKINS)
            elif key in (pygame.K_RETURN, pygame.K_SPACE):
                self.start_round()
            elif key == pygame.K_ESCAPE:
                self.state = HOME

        elif self.state == PLAYING:
            if key in (pygame.K_UP, pygame.K_w):
                self.snake.set_direction(0, -1)
            elif key in (pygame.K_DOWN, pygame.K_s):
                self.snake.set_direction(0, 1)
            elif key in (pygame.K_LEFT, pygame.K_a):
                self.snake.set_direction(-1, 0)
            elif key in (pygame.K_RIGHT, pygame.K_d):
                self.snake.set_direction(1, 0)
            elif key in (pygame.K_p, pygame.K_SPACE):
                self.state = PAUSED
            elif key == pygame.K_ESCAPE:
                self.state = HOME

        elif self.state == PAUSED:
            if key in (pygame.K_p, pygame.K_SPACE, pygame.K_RETURN):
                self.state = PLAYING
            elif key == pygame.K_ESCAPE:
                self.state = HOME

        elif self.state == GAME_OVER:
            if key in (pygame.K_RETURN, pygame.K_SPACE):
                self.start_round()
            elif key == pygame.K_ESCAPE:
                self.state = HOME

        elif self.state == AI_LEARN:
            if key == pygame.K_ESCAPE:
                self.state = HOME
            elif self.ai_error is None:
                if key == pygame.K_SPACE:
                    self.ai_paused = not self.ai_paused
                elif key == pygame.K_r:
                    self.reset_ai_brain()

    def _enter_home_choice(self):
        if self.home_index == 0:
            self.state = MENU
        else:
            self.start_ai_learn()

    def _handle_click(self, pos):
        """Click a home panel to enter it, or a colour swatch in the menu."""
        if self.state == HOME:
            for i, rect in enumerate(self._home_buttons()):
                if rect.collidepoint(pos):
                    self.home_index = i
                    self._enter_home_choice()
                    return
        elif self.state == MENU:
            for i, (cx, cy) in enumerate(self._swatch_centers()):
                if (pos[0] - cx) ** 2 + (pos[1] - cy) ** 2 <= 32 ** 2:
                    self.skin_index = i
                    return

    # -- main loop ----------------------------------------------------------
    def run(self):
        running = True
        while running:
            dt = self.clock.tick(60)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE and self.state == HOME:
                        running = False
                    else:
                        self._handle_key(event.key)
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    self._handle_click(event.pos)

            if self.state == PLAYING:
                self._tick_play(dt)
            elif self.state == AI_LEARN:
                self._tick_ai()

            if self.state == HOME:
                self.draw_home()
            elif self.state == MENU:
                self.draw_menu()
            elif self.state == AI_LEARN:
                self.draw_ai()
            elif self.state == GAME_OVER:
                self.draw_game_over()
            else:  # PLAYING or PAUSED
                self.draw_game()

            pygame.display.update()

        pygame.quit()

if __name__ == "__main__":
    Game().run()