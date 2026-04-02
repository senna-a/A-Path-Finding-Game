"""
Dynamic A* Path Planning with Moving Obstacles
Run: pip install pygame && python dynamic_astar.py

Controls:
  SPACE     - Start / Pause
  R         - Reset
  UP / DOWN - More / fewer obstacles
  + / -     - Faster / slower
"""

import pygame
import heapq
import random
import sys

# ── Grid config 
COLS = 28
ROWS = 20
CELL = 28
W    = COLS * CELL
H    = ROWS * CELL + 80

FPS  = 30

# ── Colors 
BG         = (13,  17,  23)
GRID_LINE  = (28,  38,  50)
C_EXPLORED = (20,  55,  100)
C_PATH     = (59,  130, 246)
C_OBS      = (220, 50,  50)
C_TRAIL    = (110, 40,  200)
C_START    = (30,  180, 80)
C_GOAL     = (240, 110, 20)
C_AGENT    = (80,  150, 255)
C_RING     = (180, 210, 255)
C_TEXT     = (220, 230, 240)
C_MUTED    = (120, 130, 145)
C_PANEL    = (18,  24,  32)
C_BORDER   = (42,  50,  60)

START = (1, 1)
GOAL  = (COLS - 2, ROWS - 2)
DIRS  = [(1, 0), (-1, 0), (0, 1), (0, -1)]


# ── A* 
def astar(start, goal, obs_set):
    open_heap = [(0, start)]
    came_from = {}
    g = {start: 0}
    seen = set()

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in seen:
            continue
        seen.add(cur)
        if cur == goal:
            path = []
            while cur in came_from:
                path.append(cur)
                cur = came_from[cur]
            path.append(start)
            path.reverse()
            return path, seen
        for dx, dy in DIRS:
            nb = (cur[0] + dx, cur[1] + dy)
            if not (0 <= nb[0] < COLS and 0 <= nb[1] < ROWS):
                continue
            if nb in obs_set:
                continue
            ng = g[cur] + 1
            if ng < g.get(nb, 10**9):
                came_from[nb] = cur
                g[nb] = ng
                f = ng + abs(nb[0] - goal[0]) + abs(nb[1] - goal[1])
                heapq.heappush(open_heap, (f, nb))

    return [], seen


# ── Obstacle factory ──
def make_obstacles(n):
    obs = []
    attempts = 0
    while len(obs) < n and attempts < 600:
        attempts += 1
        x = random.randint(2, COLS - 3)
        y = random.randint(2, ROWS - 3)
        if abs(x - START[0]) + abs(y - START[1]) < 4:
            continue
        if abs(x - GOAL[0]) + abs(y - GOAL[1]) < 4:
            continue
        if any(o["x"] == x and o["y"] == y for o in obs):
            continue
        dx, dy = random.choice(DIRS)
        obs.append({"x": x, "y": y, "dx": dx, "dy": dy, "trail": []})
    return obs


def move_obstacles(obstacles):
    """Move every obstacle one step; bounce off walls and each other."""
    current_positions = {(o["x"], o["y"]) for o in obstacles}

    for o in obstacles:
        # record trail
        o["trail"] = [{"x": o["x"], "y": o["y"]}] + o["trail"][:3]

        # occasionally turn randomly for lively movement
        if random.random() < 0.06:
            o["dx"], o["dy"] = random.choice(DIRS)

        nx = o["x"] + o["dx"]
        ny = o["y"] + o["dy"]

        # bounce off walls
        if not (0 <= nx < COLS and 0 <= ny < ROWS):
            o["dx"], o["dy"] = -o["dx"], -o["dy"]
            nx = o["x"] + o["dx"]
            ny = o["y"] + o["dy"]

        # avoid other obstacles (check original positions this frame)
        others = current_positions - {(o["x"], o["y"])}
        if (nx, ny) in others:
            # try perpendicular
            o["dx"], o["dy"] = o["dy"], o["dx"]
            nx = o["x"] + o["dx"]
            ny = o["y"] + o["dy"]
            if (nx, ny) in others or not (0 <= nx < COLS and 0 <= ny < ROWS):
                # stay put
                nx, ny = o["x"], o["y"]

        o["x"] = nx
        o["y"] = ny


# ── Simulation ─
class Sim:
    def __init__(self, num_obs, speed=4):
        self.num_obs    = num_obs
        self.speed      = speed
        self.agent      = START
        self.obstacles  = make_obstacles(num_obs)
        self.path       = []
        self.explored   = set()
        self.path_idx   = 0
        self.replans    = 0
        self.steps      = 0
        self.status     = "press SPACE to start"
        self.running    = False
        self.paused     = False
        self.tick       = 0

    @property
    def obs_set(self):
        return {(o["x"], o["y"]) for o in self.obstacles}

    def replan(self):
        path, explored = astar(self.agent, GOAL, self.obs_set)
        self.path     = path
        self.explored = explored
        self.path_idx = 0
        self.replans += 1
        self.status   = f"replanned ({self.replans})" if path else "no path found"

    def path_blocked(self):
        obs = self.obs_set
        return any(cell in obs for cell in self.path[self.path_idx:])

    def update(self):
        """Called every frame. Runs one logical step when enough ticks accumulate."""
        if not self.running or self.paused:
            return

        self.tick += 1
        # ticks_per_step: speed=1 → 9 ticks, speed=10 → 1 tick
        ticks_per_step = max(1, 10 - self.speed)
        if self.tick % ticks_per_step != 0:
            return

        # --- step 1: move obstacles ---
        move_obstacles(self.obstacles)

        # --- step 2: replan if needed ---
        if not self.path or self.path_blocked():
            self.replan()

        # --- step 3: advance agent one cell ---
        if self.path and self.path_idx < len(self.path) - 1:
            self.path_idx += 1
            self.agent     = self.path[self.path_idx]
            self.steps    += 1
            if self.agent == GOAL:
                self.status  = "reached goal!"
                self.running = False
            else:
                self.status = "moving"
        elif not self.path:
            self.status = "blocked — replanning"
            self.replan()


# Drawing 
def draw(screen, sim, font, small_font):
    screen.fill(BG)

    # grid
    for x in range(COLS):
        for y in range(ROWS):
            pygame.draw.rect(screen, GRID_LINE,
                             pygame.Rect(x * CELL, y * CELL, CELL, CELL), 1)

    # explored
    for (ex, ey) in sim.explored:
        pygame.draw.rect(screen, C_EXPLORED,
                         pygame.Rect(ex * CELL + 1, ey * CELL + 1, CELL - 2, CELL - 2))

    # path
    n = len(sim.path)
    for i, (px, py) in enumerate(sim.path[sim.path_idx:], start=sim.path_idx):
        t = i / max(n - 1, 1)
        col = tuple(int(c * (0.25 + 0.75 * t)) for c in C_PATH)
        pygame.draw.rect(screen, col,
                         pygame.Rect(px * CELL + 4, py * CELL + 4, CELL - 8, CELL - 8),
                         border_radius=3)

    # obstacle trails
    for o in sim.obstacles:
        for ti, t in enumerate(o["trail"]):
            fade = max(0, 90 - ti * 22)
            s = pygame.Surface((CELL - 2, CELL - 2), pygame.SRCALPHA)
            s.fill((*C_TRAIL, fade))
            screen.blit(s, (t["x"] * CELL + 1, t["y"] * CELL + 1))

    # obstacles
    for o in sim.obstacles:
        pygame.draw.rect(screen, C_OBS,
                         pygame.Rect(o["x"] * CELL + 2, o["y"] * CELL + 2, CELL - 4, CELL - 4),
                         border_radius=4)
        # direction dot
        cx = o["x"] * CELL + CELL // 2 + o["dx"] * 6
        cy = o["y"] * CELL + CELL // 2 + o["dy"] * 6
        pygame.draw.circle(screen, (255, 180, 180), (cx, cy), 3)

    # start
    pygame.draw.rect(screen, C_START,
                     pygame.Rect(START[0] * CELL + 2, START[1] * CELL + 2, CELL - 4, CELL - 4),
                     border_radius=4)
    lbl = font.render("S", True, (255, 255, 255))
    screen.blit(lbl, lbl.get_rect(center=(START[0] * CELL + CELL // 2,
                                           START[1] * CELL + CELL // 2)))

    # goal
    pygame.draw.rect(screen, C_GOAL,
                     pygame.Rect(GOAL[0] * CELL + 2, GOAL[1] * CELL + 2, CELL - 4, CELL - 4),
                     border_radius=4)
    lbl = font.render("G", True, (255, 255, 255))
    screen.blit(lbl, lbl.get_rect(center=(GOAL[0] * CELL + CELL // 2,
                                           GOAL[1] * CELL + CELL // 2)))

    # agent
    ax = sim.agent[0] * CELL + CELL // 2
    ay = sim.agent[1] * CELL + CELL // 2
    r  = CELL // 2 - 3
    pygame.draw.circle(screen, C_AGENT, (ax, ay), r)
    pygame.draw.circle(screen, C_RING,  (ax, ay), r, 2)

    # ── panel 
    py0 = ROWS * CELL
    pygame.draw.rect(screen, C_PANEL, pygame.Rect(0, py0, W, 80))
    pygame.draw.line(screen, C_BORDER, (0, py0), (W, py0), 1)

    stats = [
        ("Replans",   str(sim.replans)),
        ("Steps",     str(sim.steps)),
        ("Obstacles", str(sim.num_obs)),
        ("Speed",     str(sim.speed)),
        ("Status",    sim.status),
    ]
    col_w = W // len(stats)
    for i, (label, val) in enumerate(stats):
        x = i * col_w + 10
        screen.blit(small_font.render(label, True, C_MUTED), (x, py0 + 6))
        screen.blit(font.render(val, True, C_TEXT),           (x, py0 + 22))

    legend = [
        (C_START,    "Start"),
        (C_GOAL,     "Goal"),
        (C_AGENT,    "Agent"),
        (C_PATH,     "Path"),
        (C_EXPLORED, "Explored"),
        (C_OBS,      "Obstacle"),
        (C_TRAIL,    "Trail"),
    ]
    lx = 10
    for col, lbl in legend:
        pygame.draw.rect(screen, col, pygame.Rect(lx, py0 + 52, 12, 12), border_radius=2)
        lt = small_font.render(lbl, True, C_MUTED)
        screen.blit(lt, (lx + 16, py0 + 52))
        lx += 16 + lt.get_width() + 14

    hint = small_font.render(
        "SPACE start/pause   R reset   UP/DOWN obstacles   +/- speed", True, C_MUTED)
    screen.blit(hint, hint.get_rect(bottomright=(W - 10, py0 + 76)))

    pygame.display.flip()


# ── Main 
def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Dynamic A* Path Planning")
    clock  = pygame.time.Clock()

    try:
        font       = pygame.font.SysFont("Consolas", 14, bold=True)
        small_font = pygame.font.SysFont("Consolas", 11)
    except Exception:
        font       = pygame.font.SysFont(None, 16)
        small_font = pygame.font.SysFont(None, 13)

    num_obs = 8
    sim     = Sim(num_obs)

    while True:
        clock.tick(FPS)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_r:
                    sim = Sim(num_obs, sim.speed)

                elif event.key == pygame.K_SPACE:
                    if not sim.running:
                        sim.running = True
                        sim.paused  = False
                        sim.status  = "planning..."
                        sim.replan()
                    else:
                        sim.paused = not sim.paused
                        sim.status = "paused — SPACE to resume" if sim.paused else "moving"

                elif event.key == pygame.K_UP:
                    num_obs = min(22, num_obs + 1)
                    sim = Sim(num_obs, sim.speed)

                elif event.key == pygame.K_DOWN:
                    num_obs = max(2, num_obs - 1)
                    sim = Sim(num_obs, sim.speed)

                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    sim.speed = min(9, sim.speed + 1)

                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    sim.speed = max(1, sim.speed - 1)

        sim.update()
        draw(screen, sim, font, small_font)


if __name__ == "__main__":
    main()