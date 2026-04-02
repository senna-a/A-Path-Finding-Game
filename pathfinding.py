
import pygame
import random
import math
import heapq

# --- Config ---
COLS, ROWS = 36, 24
CELL = 22
WIDTH, HEIGHT = COLS * CELL, ROWS * CELL
FPS = 60

# Colors
BG          = (5, 7, 9)
GRID_LINE   = (13, 21, 32)
WALL_FILL   = (19, 28, 40)
WALL_BORDER = (30, 45, 61)
VISITED     = (13, 32, 53)
PATH_START  = (0, 176, 255)
PATH_END    = (0, 120, 180)
AGENT_OUTER = (13, 79, 124)
AGENT_MID   = (79, 195, 247)
AGENT_INNER = (225, 245, 254)
GOAL_OUTER  = (0, 200, 83)
GOAL_INNER  = (105, 240, 174)
OBS_OUTER   = (127, 16, 16)
OBS_INNER   = (239, 83, 80)
TEXT_COLOR  = (79, 195, 247)
TEXT_DIM    = (84, 110, 122)
PANEL_BG    = (13, 17, 23)
STAT_SEP    = (30, 42, 58)

START = (1, 1)
GOAL  = (ROWS - 2, COLS - 2)


def key(r, c):
    return (r, c)


def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def near(r, c, pos, d):
    return abs(r - pos[0]) <= d and abs(c - pos[1]) <= d


def astar(agent, goal, walls, movers):
    mover_set = {(m['r'], m['c']) for m in movers}

    def blocked(r, c):
        if (r, c) in walls or (r, c) in mover_set:
            return True
        if r < 0 or r >= ROWS or c < 0 or c >= COLS:
            return True
        return False

    sr, sc = agent
    gr, gc = goal
    open_heap = []
    heapq.heappush(open_heap, (heuristic(agent, goal), 0, sr, sc))
    g_score = {agent: 0}
    came_from = {}
    visited = set()
    dirs = [(1,0),(-1,0),(0,1),(0,-1)]

    while open_heap:
        f, g, r, c = heapq.heappop(open_heap)
        if (r, c) in visited:
            continue
        visited.add((r, c))
        if (r, c) == (gr, gc):
            path = []
            cur = (r, c)
            while cur in came_from:
                path.append(cur)
                cur = came_from[cur]
            path.append(cur)
            path.reverse()
            return path, visited
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if blocked(nr, nc):
                continue
            ng = g + 1
            if ng < g_score.get((nr, nc), float('inf')):
                g_score[(nr, nc)] = ng
                came_from[(nr, nc)] = (r, c)
                heapq.heappush(open_heap, (ng + heuristic((nr, nc), goal), ng, nr, nc))

    return [], visited


def init_walls():
    walls = set()
    # Border walls
    for c in range(COLS):
        walls.add((0, c))
        walls.add((ROWS - 1, c))
    for r in range(ROWS):
        walls.add((r, 0))
        walls.add((r, COLS - 1))
    # Random inner walls
    for _ in range(90):
        r = random.randint(1, ROWS - 2)
        c = random.randint(1, COLS - 2)
        if not near(r, c, START, 2) and not near(r, c, GOAL, 2):
            walls.add((r, c))
    return walls


def init_movers(walls):
    movers = []
    for _ in range(7):
        while True:
            r = random.randint(2, ROWS - 3)
            c = random.randint(2, COLS - 3)
            if (r, c) not in walls and not near(r, c, START, 3) and not near(r, c, GOAL, 3):
                movers.append({'r': r, 'c': c,
                               'dr': random.choice([-1, 1]),
                               'dc': random.choice([-1, 1])})
                break
    return movers


def move_movers(movers, walls, path_set):
    for m in movers:
        nr, nc = m['r'] + m['dr'], m['c'] + m['dc']
        if (nr, nc) not in walls and not near(nr, nc, GOAL, 1) and not near(nr, nc, START, 1):
            m['r'], m['c'] = nr, nc
        else:
            if (m['r'] + m['dr'], m['c']) in walls:
                m['dr'] *= -1
            if (m['r'], m['c'] + m['dc']) in walls:
                m['dc'] *= -1

    needs_replan = any((m['r'], m['c']) in path_set for m in movers)
    return needs_replan


def draw_cell(surface, r, c, color, alpha=255, pad=1):
    s = pygame.Surface((CELL - pad*2, CELL - pad*2), pygame.SRCALPHA)
    s.fill((*color, alpha))
    surface.blit(s, (c * CELL + pad, r * CELL + pad))


def draw_rect(surface, r, c, color, pad=1):
    pygame.draw.rect(surface, color,
                     (c * CELL + pad, r * CELL + pad, CELL - pad*2, CELL - pad*2))


def lerp_color(c1, c2, t):
    return tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))


def draw_scene(surface, walls, visited, path, movers, agent, goal, pulse):
    surface.fill(BG)

    # Grid lines
    for r in range(ROWS + 1):
        pygame.draw.line(surface, GRID_LINE, (0, r * CELL), (WIDTH, r * CELL))
    for c in range(COLS + 1):
        pygame.draw.line(surface, GRID_LINE, (c * CELL, 0), (c * CELL, HEIGHT))

    path_set = set(path)

    # Walls
    for (r, c) in walls:
        draw_rect(surface, r, c, WALL_FILL, pad=1)
        pygame.draw.rect(surface, WALL_BORDER,
                         (c * CELL + 1, r * CELL + 1, CELL - 2, CELL - 2), 1)

    # Visited nodes
    for (r, c) in visited:
        if (r, c) in walls or (r, c) in path_set:
            continue
        draw_cell(surface, r, c, VISITED, alpha=130, pad=1)

    # Path gradient
    pl = len(path)
    for i, (r, c) in enumerate(path):
        if i == 0 or i == pl - 1:
            continue
        t = i / max(pl - 1, 1)
        color = lerp_color(PATH_START, PATH_END, t)
        s = pygame.Surface((CELL - 4, CELL - 4), pygame.SRCALPHA)
        s.fill((*color, 200))
        surface.blit(s, (c * CELL + 2, r * CELL + 2))

    # Moving obstacles
    for m in movers:
        draw_rect(surface, m['r'], m['c'], OBS_OUTER, pad=1)
        draw_rect(surface, m['r'], m['c'], OBS_INNER, pad=3)

    # Goal (pulsing)
    ga = int(180 + 75 * pulse)
    s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
    s.fill((*GOAL_OUTER, ga))
    surface.blit(s, (goal[1] * CELL, goal[0] * CELL))
    gi = int(CELL * 0.4)
    pygame.draw.rect(surface, GOAL_INNER,
                     (goal[1] * CELL + (CELL - gi) // 2,
                      goal[0] * CELL + (CELL - gi) // 2, gi, gi))
    # Crosshair
    cx2, cy2 = goal[1] * CELL + CELL // 2, goal[0] * CELL + CELL // 2
    pygame.draw.line(surface, GOAL_INNER, (cx2 - 4, cy2), (cx2 + 4, cy2), 1)
    pygame.draw.line(surface, GOAL_INNER, (cx2, cy2 - 4), (cx2, cy2 + 4), 1)

    # Agent
    ar, ac = agent
    draw_rect(surface, ar, ac, AGENT_OUTER, pad=0)
    as_ = int(CELL * 0.7)
    off = (CELL - as_) // 2
    pygame.draw.rect(surface, AGENT_MID,
                     (ac * CELL + off, ar * CELL + off, as_, as_))
    ac2 = int(CELL * 0.3)
    off2 = (CELL - ac2) // 2
    pygame.draw.rect(surface, AGENT_INNER,
                     (ac * CELL + off2, ar * CELL + off2, ac2, ac2))


def draw_panel(surface, font_big, font_small, path_len, explored, num_obs, status, spd, ospd, panel_y):
    panel_h = HEIGHT - panel_y
    pygame.draw.rect(surface, PANEL_BG, (0, panel_y, WIDTH, panel_h))
    pygame.draw.line(surface, STAT_SEP, (0, panel_y), (WIDTH, panel_y))

    # Stats
    stats = [
        ("PATH", str(path_len) if path_len else "—"),
        ("EXPLORED", str(explored)),
        ("OBSTACLES", str(num_obs)),
        ("STATUS", status),
    ]
    col_w = WIDTH // len(stats)
    for i, (label, val) in enumerate(stats):
        x = i * col_w + 10
        lbl = font_small.render(label, True, TEXT_DIM)
        surface.blit(lbl, (x, panel_y + 6))
        color = (255, 215, 64) if status == "REACHED!" and label == "STATUS" \
            else (239, 83, 80) if status == "BLOCKED" and label == "STATUS" \
            else (105, 240, 174) if label == "STATUS" \
            else TEXT_COLOR
        val_surf = font_big.render(val, True, color)
        surface.blit(val_surf, (x, panel_y + 18))
        if i > 0:
            pygame.draw.line(surface, STAT_SEP,
                             (i * col_w, panel_y), (i * col_w, panel_y + panel_h))

    # Controls hint
    ctrl_y = panel_y + 52
    pygame.draw.line(surface, STAT_SEP, (0, ctrl_y), (WIDTH, ctrl_y))
    hints = [
        f"SPEED: {spd}  [UP/DOWN]",
        f"OBS SPEED: {ospd}  [LEFT/RIGHT]",
        "[R] RESET AGENT",
        "[C] CLEAR WALLS",
        "[CLICK/DRAG] DRAW WALLS",
    ]
    x = 10
    for hint in hints:
        h = font_small.render(hint, True, TEXT_DIM)
        if x + h.get_width() + 20 > WIDTH:
            break
        surface.blit(h, (x, ctrl_y + 7))
        x += h.get_width() + 20


def main():
    pygame.init()
    PANEL_HEIGHT = 80
    screen = pygame.display.set_mode((WIDTH, HEIGHT + PANEL_HEIGHT))
    pygame.display.set_caption("A* Pathfinder — Autonomous AI")
    clock = pygame.time.Clock()

    font_big   = pygame.font.SysFont("Courier New", 15, bold=True)
    font_small = pygame.font.SysFont("Courier New", 10)

    scene_surf = pygame.Surface((WIDTH, HEIGHT))

    walls  = init_walls()
    movers = init_movers(walls)
    agent  = list(START)
    path, visited = astar(tuple(agent), GOAL, walls, movers)
    path_set = set(path)

    status = "RUNNING"
    spd    = 5
    ospd   = 3
    agent_tick = 0
    obs_tick   = 0
    pulse_t    = 0
    drawing    = False
    paint_mode = None

    def do_replan():
        nonlocal path, visited, path_set, status
        path, visited = astar(tuple(agent), GOAL, walls, movers)
        path_set = set(path)
        status = "RUNNING" if path else "BLOCKED"

    running = True
    while running:
        dt = clock.tick(FPS)
        pulse = math.sin(pulse_t * 0.004)
        pulse_t += dt

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    agent = list(START)
                    do_replan()
                elif event.key == pygame.K_c:
                    walls = init_walls()
                    do_replan()
                elif event.key == pygame.K_UP:
                    spd = min(10, spd + 1)
                elif event.key == pygame.K_DOWN:
                    spd = max(1, spd - 1)
                elif event.key == pygame.K_RIGHT:
                    ospd = min(8, ospd + 1)
                elif event.key == pygame.K_LEFT:
                    ospd = max(1, ospd - 1)

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if my < HEIGHT:
                    c2 = mx // CELL
                    r2 = my // CELL
                    if not near(r2, c2, START, 1) and not near(r2, c2, GOAL, 1):
                        paint_mode = 'erase' if (r2, c2) in walls else 'draw'
                        if paint_mode == 'draw':
                            walls.add((r2, c2))
                        else:
                            walls.discard((r2, c2))
                        drawing = True
                        do_replan()

            elif event.type == pygame.MOUSEBUTTONUP:
                drawing = False
                paint_mode = None

            elif event.type == pygame.MOUSEMOTION and drawing:
                mx, my = event.pos
                if my < HEIGHT:
                    c2 = mx // CELL
                    r2 = my // CELL
                    if not near(r2, c2, START, 1) and not near(r2, c2, GOAL, 1):
                        if paint_mode == 'draw':
                            walls.add((r2, c2))
                        else:
                            walls.discard((r2, c2))
                        do_replan()

        # Agent step
        agent_tick += 1
        agent_interval = max(1, 11 - spd)
        if agent_tick >= agent_interval:
            agent_tick = 0
            if len(path) > 1:
                agent[0], agent[1] = path[1]
                path.pop(0)
                path_set = set(path)
                if tuple(agent) == GOAL:
                    status = "REACHED!"
                    pygame.time.delay(400)
                    agent = list(START)
                    do_replan()
            elif not path:
                do_replan()

        # Obstacle step
        obs_tick += 1
        obs_interval = max(1, 9 - ospd)
        if obs_tick >= obs_interval:
            obs_tick = 0
            if move_movers(movers, walls, path_set):
                do_replan()

        # Draw
        draw_scene(scene_surf, walls, visited, path, movers, tuple(agent), GOAL, pulse)
        screen.blit(scene_surf, (0, 0))
        draw_panel(screen, font_big, font_small,
                   len(path), len(visited), len(movers),
                   status, spd, ospd, HEIGHT)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()