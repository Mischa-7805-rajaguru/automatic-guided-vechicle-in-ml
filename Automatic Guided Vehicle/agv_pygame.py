"""
============================================================
  AGV (Automatic Guided Vehicle) — Pygame Simulation
  College Project | Electronics & Robotics Department
  
  HOW TO RUN:
    1. Install pygame:  pip install pygame
    2. Run:             python agv_pygame.py

  CONTROLS:
    SPACE      — Start / Pause the AGV
    R          — Reset to start
    1          — Experiment 1: Basic Path
    2          — Experiment 2: Add obstacles & re-route
    3          — Experiment 3: Low battery test
    4          — Experiment 4: Pickup & Delivery
    LEFT CLICK — Place / remove a wall on the grid
    ESC        — Quit
============================================================
"""

import pygame
import heapq
import time
import sys
import math

# ──────────────────────────────────────────────────────────
#  CONSTANTS
# ──────────────────────────────────────────────────────────

CELL      = 60          # pixel size of each grid cell
COLS      = 12
ROWS      = 10
W_GRID    = COLS * CELL
H_GRID    = ROWS * CELL
PANEL_W   = 280         # right-side info panel
WIN_W     = W_GRID + PANEL_W
WIN_H     = H_GRID + 60  # bottom bar for legend

FPS       = 60
MOVE_DELAY= 0.18        # seconds between each AGV step

# Colours
C_BG       = (15,  17,  26)
C_CELL     = (25,  30,  48)
C_GRID     = (40,  48,  70)
C_WALL     = (55,  65,  90)
C_WALL_HL  = (80,  95, 130)
C_PATH     = (80, 120, 220)
C_PATH_DIM = (40,  60, 110)
C_TRAIL    = (50,  80, 170)
C_START    = (30, 180,  80)
C_GOAL     = (220, 80,  50)
C_PICKUP   = (180,140,  20)
C_DELIVERY = (20, 160, 180)
C_AGV_BODY = (30, 160, 240)
C_AGV_OUT  = (255,255,255)
C_TEXT     = (200,210,230)
C_TEXT_DIM = (100,115,145)
C_PANEL    = (18,  22,  36)
C_BAR_BG   = (35,  40,  58)
C_GREEN    = (50, 200, 100)
C_ORANGE   = (240,160,  40)
C_RED      = (220,  60,  60)
C_WHITE    = (255,255,255)
C_YELLOW   = (255,220,  60)
C_ACCENT   = (80, 140, 255)

# ──────────────────────────────────────────────────────────
#  BASE GRID  (0=free, 1=wall)
# ──────────────────────────────────────────────────────────

BASE_GRID = [
    [0,0,0,0,0,0,0,0,0,0,0,0],
    [0,1,1,0,0,0,1,0,0,0,0,0],
    [0,0,0,0,1,0,1,0,1,0,0,0],
    [0,0,1,0,1,0,0,0,1,0,0,0],
    [0,0,1,0,0,0,1,0,0,0,1,0],
    [0,0,0,0,0,0,1,0,1,0,0,0],
    [0,1,0,1,0,0,0,0,0,0,1,0],
    [0,0,0,0,0,1,0,1,0,0,0,0],
    [0,0,1,0,0,0,0,0,0,1,0,0],
    [0,0,0,0,0,0,0,0,0,0,0,0],
]

# ──────────────────────────────────────────────────────────
#  A* PATHFINDING
# ──────────────────────────────────────────────────────────

def heuristic(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def astar(grid, start, goal):
    rows, cols = len(grid), len(grid[0])
    open_list  = []
    heapq.heappush(open_list, (0, start))
    came_from  = {start: None}
    g_cost     = {start: 0}

    while open_list:
        _, cur = heapq.heappop(open_list)
        if cur == goal:
            path = []
            while cur:
                path.append(cur)
                cur = came_from[cur]
            path.reverse()
            return path

        for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nb = (cur[0]+dr, cur[1]+dc)
            r, c = nb
            if not (0<=r<rows and 0<=c<cols): continue
            if grid[r][c] == 1:              continue
            ng = g_cost[cur] + 1
            if ng < g_cost.get(nb, 1e9):
                g_cost[nb] = ng
                heapq.heappush(open_list,
                    (ng + heuristic(nb, goal), nb))
                came_from[nb] = cur
    return None

# ──────────────────────────────────────────────────────────
#  DRAWING HELPERS
# ──────────────────────────────────────────────────────────

def cell_rect(r, c):
    return pygame.Rect(c*CELL, r*CELL, CELL, CELL)

def cell_centre(r, c):
    return (c*CELL + CELL//2, r*CELL + CELL//2)

def draw_rounded_rect(surf, color, rect, radius=8):
    pygame.draw.rect(surf, color, rect, border_radius=radius)

def draw_wall(surf, r, c):
    rect = cell_rect(r, c).inflate(-4, -4)
    draw_rounded_rect(surf, C_WALL, rect, radius=6)
    # shelf lines
    for i in range(3):
        y = rect.top + 8 + i*14
        pygame.draw.line(surf, C_WALL_HL,
                         (rect.left+6, y), (rect.right-6, y), 1)

def draw_agv(surf, px, py, battery, angle=0, scale=1.0):
    """Draw AGV as a rounded vehicle with direction arrow."""
    s = int(CELL * 0.72 * scale)
    half = s // 2

    # Body
    body = pygame.Rect(px - half, py - half, s, s)
    draw_rounded_rect(surf, C_AGV_BODY, body, radius=10)
    pygame.draw.rect(surf, C_AGV_OUT, body, width=2, border_radius=10)

    # Wheels (4 corners)
    wsize = max(5, int(s * 0.18))
    for wr, wc in [(-1,-1),(-1,1),(1,-1),(1,1)]:
        wx = px + wc * (half - wsize//2)
        wy = py + wr * (half - wsize//2)
        pygame.draw.rect(surf, (20,20,30),
                         (wx-wsize//2, wy-wsize//2, wsize, wsize),
                         border_radius=2)

    # Direction arrow
    angle_rad = math.radians(angle)
    ax = px + int(math.sin(angle_rad) * half * 0.5)
    ay = py - int(math.cos(angle_rad) * half * 0.5)
    pygame.draw.circle(surf, C_YELLOW, (ax, ay), max(3, s//8))

    # Battery stripe on top
    bar_w = int(s * 0.6)
    bar_h = 5
    bx = px - bar_w // 2
    by = py - half + 4
    pygame.draw.rect(surf, C_BAR_BG, (bx, by, bar_w, bar_h), border_radius=2)
    fill = int(bar_w * battery / 100)
    bat_col = C_GREEN if battery > 50 else C_ORANGE if battery > 20 else C_RED
    if fill > 0:
        pygame.draw.rect(surf, bat_col,
                         (bx, by, fill, bar_h), border_radius=2)

def draw_panel(surf, font_b, font, font_s, state):
    """Draw right-side info panel."""
    panel = pygame.Rect(W_GRID, 0, PANEL_W, WIN_H)
    pygame.draw.rect(surf, C_PANEL, panel)
    pygame.draw.line(surf, C_GRID, (W_GRID, 0), (W_GRID, WIN_H), 2)

    x = W_GRID + 16
    y = 18

    def txt(text, f, col, indent=0):
        nonlocal y
        surf.blit(f.render(text, True, col), (x + indent, y))
        y += f.get_height() + 4

    # Title
    txt("AGV SIMULATION", font_b, C_ACCENT)
    txt("Electronics & Robotics", font_s, C_TEXT_DIM)
    y += 8

    # Separator
    pygame.draw.line(surf, C_GRID,
                     (x, y), (W_GRID + PANEL_W - 16, y), 1)
    y += 10

    # Experiment name
    txt(f"[ {state['exp_name']} ]", font_b, C_YELLOW)
    y += 4

    # Status
    status_col = {
        "MOVING"   : C_GREEN,
        "PAUSED"   : C_ORANGE,
        "DONE"     : C_ACCENT,
        "NO PATH"  : C_RED,
        "IDLE"     : C_TEXT_DIM,
        "CHARGING" : C_ORANGE,
    }.get(state["status"], C_TEXT)
    txt(f"Status:  {state['status']}", font, status_col)

    # Battery bar
    txt(f"Battery: {state['battery']}%", font, C_TEXT)
    bw = PANEL_W - 32
    bh = 12
    pygame.draw.rect(surf, C_BAR_BG, (x, y, bw, bh), border_radius=6)
    fill = int(bw * state["battery"] / 100)
    bc = C_GREEN if state["battery"]>50 else C_ORANGE if state["battery"]>20 else C_RED
    if fill > 0:
        pygame.draw.rect(surf, bc, (x, y, fill, bh), border_radius=6)
    y += bh + 8

    txt(f"Position: {state['pos']}", font, C_TEXT)
    txt(f"Steps taken: {state['steps']}", font, C_TEXT)
    txt(f"Path length: {state['path_len']} steps", font, C_TEXT)

    y += 8
    pygame.draw.line(surf, C_GRID,
                     (x, y), (W_GRID + PANEL_W - 16, y), 1)
    y += 10

    # Algorithm info
    txt("Algorithm: A* Search", font_b, C_TEXT)
    txt("Heuristic: Manhattan dist.", font_s, C_TEXT_DIM)
    txt(f"Nodes explored: {state['nodes']}", font_s, C_TEXT_DIM)
    y += 6

    pygame.draw.line(surf, C_GRID,
                     (x, y), (W_GRID + PANEL_W - 16, y), 1)
    y += 10

    # Controls
    txt("CONTROLS", font_b, C_TEXT_DIM)
    controls = [
        ("SPACE", "Start / Pause"),
        ("R",     "Reset"),
        ("1-4",   "Experiments"),
        ("CLICK", "Add/Remove wall"),
        ("ESC",   "Quit"),
    ]
    for key, desc in controls:
        surf.blit(font_s.render(key, True, C_ACCENT), (x, y))
        surf.blit(font_s.render(f" — {desc}", True, C_TEXT_DIM), (x+36, y))
        y += font_s.get_height() + 3

    y += 8
    pygame.draw.line(surf, C_GRID,
                     (x, y), (W_GRID + PANEL_W - 16, y), 1)
    y += 10

    # Experiments list
    txt("EXPERIMENTS", font_b, C_TEXT_DIM)
    exps = [
        ("1", "Basic Pathfinding"),
        ("2", "Obstacle Avoidance"),
        ("3", "Low Battery Test"),
        ("4", "Pickup & Delivery"),
    ]
    for k, desc in exps:
        col = C_YELLOW if state["exp_num"] == k else C_TEXT_DIM
        surf.blit(font_s.render(f"[{k}]", True, col), (x, y))
        surf.blit(font_s.render(f" {desc}", True, col), (x+26, y))
        y += font_s.get_height() + 3

# ──────────────────────────────────────────────────────────
#  MAIN SIMULATION CLASS
# ──────────────────────────────────────────────────────────

class AGVSim:

    def __init__(self, screen, fonts):
        self.screen = screen
        self.font_b, self.font, self.font_s = fonts
        self.load_experiment("1")

    def load_experiment(self, num):
        import copy
        self.exp_num  = num
        self.grid     = copy.deepcopy(BASE_GRID)
        self.trail    = []
        self.moving   = False
        self.done     = False
        self.step_idx = 0
        self.last_t   = 0
        self.battery  = 100
        self.nodes_ex = 0
        self.phase    = 0       # for multi-phase exp4
        self.angle    = 0
        self.anim_px  = 0      # smooth pixel x
        self.anim_py  = 0      # smooth pixel y
        self.lerp_t   = 1.0    # 0→1 interpolation
        self.lerp_from= (0,0)
        self.lerp_to  = (0,0)
        self.msg      = ""

        if num == "1":
            self.exp_name  = "Exp 1: Basic Path"
            self.start     = (0, 0)
            self.goal      = (9, 11)
            self.pickup    = None
            self.delivery  = None
            self.battery   = 100

        elif num == "2":
            self.exp_name  = "Exp 2: Obstacle Avoidance"
            self.start     = (0, 0)
            self.goal      = (9, 11)
            self.pickup    = None
            self.delivery  = None
            self.battery   = 100
            # Extra walls
            for r, c in [(3,5),(4,5),(5,5),(6,5),(2,7),(3,7)]:
                self.grid[r][c] = 1

        elif num == "3":
            self.exp_name  = "Exp 3: Low Battery"
            self.start     = (0, 0)
            self.goal      = (9, 11)
            self.pickup    = None
            self.delivery  = None
            self.battery   = 28   # starts low

        elif num == "4":
            self.exp_name  = "Exp 4: Pickup & Delivery"
            self.start     = (0, 0)
            self.goal      = (4, 8)   # pickup first
            self.pickup    = (4, 8)
            self.delivery  = (9, 6)
            self.battery   = 100

        self.pos = self.start
        self.anim_px, self.anim_py = cell_centre(*self.start)
        self.lerp_from = (self.anim_px, self.anim_py)
        self.lerp_to   = (self.anim_px, self.anim_py)
        self._plan_path()

    def _plan_path(self):
        self.path = astar(self.grid, self.pos, self.goal)
        if self.path:
            # rough node count estimate
            self.nodes_ex = len(self.path) * 3
        else:
            self.nodes_ex = 0
        self.path_set = set(self.path) if self.path else set()
        self.step_idx = 0
        self.done     = False

    def toggle_wall(self, mx, my):
        c = mx // CELL
        r = my // CELL
        if not (0 <= r < ROWS and 0 <= c < COLS): return
        if (r, c) in (self.start, self.goal): return
        if self.pickup and (r,c) == self.pickup: return
        if self.delivery and (r,c) == self.delivery: return
        self.grid[r][c] = 1 - self.grid[r][c]
        self._plan_path()

    def update(self):
        # Smooth lerp animation
        self.lerp_t = min(1.0, self.lerp_t + 0.12)
        fx, fy = self.lerp_from
        tx, ty = self.lerp_to
        self.anim_px = fx + (tx - fx) * self.lerp_t
        self.anim_py = fy + (ty - fy) * self.lerp_t

        if not self.moving or self.done: return
        if not self.path:
            self.done   = True
            self.moving = False
            self.msg    = "NO PATH FOUND!"
            return

        now = time.time()
        if now - self.last_t < MOVE_DELAY: return
        self.last_t = now

        if self.step_idx >= len(self.path):
            # Arrived at current goal
            if self.exp_num == "4" and self.phase == 0:
                # Phase 2: go to delivery
                self.phase    = 1
                self.trail    = []
                self.goal     = self.delivery
                self._plan_path()
                self.msg      = "Item picked up! Heading to delivery..."
            else:
                self.done   = True
                self.moving = False
                self.msg    = "✔ GOAL REACHED!"
            return

        nxt = self.path[self.step_idx]
        self.trail.append(self.pos)

        # Update lerp
        self.lerp_from = (self.anim_px, self.anim_py)
        self.lerp_to   = cell_centre(*nxt)
        self.lerp_t    = 0.0

        # Direction angle
        dr = nxt[0] - self.pos[0]
        dc = nxt[1] - self.pos[1]
        if   dc ==  1: self.angle =  90
        elif dc == -1: self.angle = 270
        elif dr ==  1: self.angle = 180
        elif dr == -1: self.angle =   0

        self.pos       = nxt
        self.step_idx += 1
        self.battery   = max(0, self.battery - 2)

        if self.battery == 0:
            self.done   = True
            self.moving = False
            self.msg    = "⚠ BATTERY DEAD!"

    def draw(self):
        s = self.screen
        s.fill(C_BG)

        # ── Grid cells ──
        for r in range(ROWS):
            for c in range(COLS):
                rect = cell_rect(r, c)
                pygame.draw.rect(s, C_CELL, rect)
                pygame.draw.rect(s, C_GRID, rect, 1)

        # ── Walls ──
        for r in range(ROWS):
            for c in range(COLS):
                if self.grid[r][c] == 1:
                    draw_wall(s, r, c)

        # ── Explored glow (path background) ──
        if self.path:
            for (r, c) in self.path[self.step_idx:]:
                rect = cell_rect(r, c).inflate(-8, -8)
                glow = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
                glow.fill((*C_PATH_DIM, 60))
                s.blit(glow, rect)

        # ── Trail ──
        for i, (r, c) in enumerate(self.trail):
            alpha = int(80 * (i+1) / max(len(self.trail),1))
            rect  = cell_rect(r, c).inflate(-16, -16)
            glow  = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
            glow.fill((*C_TRAIL, alpha))
            s.blit(glow, rect)

        # ── Start marker ──
        r, c = self.start
        cx, cy = cell_centre(r, c)
        pygame.draw.circle(s, C_START, (cx, cy), CELL//3, 3)
        lbl = self.font_s.render("S", True, C_START)
        s.blit(lbl, lbl.get_rect(center=(cx, cy)))

        # ── Goal marker ──
        r, c = self.goal
        cx, cy = cell_centre(r, c)
        pulse = int(4 + 3 * math.sin(time.time()*4))
        pygame.draw.circle(s, C_GOAL, (cx, cy), CELL//3 + pulse, 3)
        lbl = self.font_s.render("G", True, C_GOAL)
        s.blit(lbl, lbl.get_rect(center=(cx, cy)))

        # ── Pickup / Delivery markers ──
        if self.pickup and self.phase == 0:
            r, c = self.pickup
            cx, cy = cell_centre(r, c)
            draw_rounded_rect(s, C_PICKUP,
                pygame.Rect(cx-18, cy-18, 36, 36), radius=8)
            lbl = self.font_s.render("P", True, C_WHITE)
            s.blit(lbl, lbl.get_rect(center=(cx, cy)))

        if self.delivery:
            r, c = self.delivery
            cx, cy = cell_centre(r, c)
            draw_rounded_rect(s, C_DELIVERY,
                pygame.Rect(cx-18, cy-18, 36, 36), radius=8)
            lbl = self.font_s.render("D", True, C_WHITE)
            s.blit(lbl, lbl.get_rect(center=(cx, cy)))

        # ── AGV (smooth animated) ──
        px, py = int(self.anim_px), int(self.anim_py)
        draw_agv(s, px, py, self.battery, self.angle)

        # ── Status message ──
        if self.msg:
            msg_col = C_RED if "DEAD" in self.msg or "NO PATH" in self.msg \
                      else C_GREEN if "GOAL" in self.msg \
                      else C_YELLOW
            lbl = self.font.render(self.msg, True, msg_col)
            s.blit(lbl, (10, H_GRID + 18))

        # ── Legend bar ──
        bar_y = H_GRID + 8
        items = [
            (C_AGV_BODY, "[A] AGV"),
            (C_START,    "S Start"),
            (C_GOAL,     "G Goal"),
            (C_PICKUP,   "P Pickup"),
            (C_DELIVERY, "D Delivery"),
            (C_WALL,     "█ Wall"),
            (C_TRAIL,    "* Trail"),
        ]
        lx = 10
        for col, label in items:
            pygame.draw.rect(s, col, (lx, bar_y+22, 12, 12), border_radius=3)
            t = self.font_s.render(label, True, C_TEXT_DIM)
            s.blit(t, (lx+16, bar_y+20))
            lx += t.get_width() + 30

        # ── Panel ──
        status = ("MOVING"  if self.moving and not self.done
                  else "DONE"    if self.done and "GOAL" in self.msg
                  else "NO PATH" if "NO PATH" in self.msg
                  else "BATTERY" if "DEAD"    in self.msg
                  else "IDLE")

        draw_panel(s, self.font_b, self.font, self.font_s, {
            "exp_name" : self.exp_name,
            "exp_num"  : self.exp_num,
            "status"   : status,
            "battery"  : self.battery,
            "pos"      : self.pos,
            "steps"    : max(0, self.step_idx - 1),
            "path_len" : len(self.path)-1 if self.path else 0,
            "nodes"    : self.nodes_ex,
        })


# ──────────────────────────────────────────────────────────
#  MAIN LOOP
# ──────────────────────────────────────────────────────────

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("AGV Simulation — College Project")
    clock  = pygame.time.Clock()

    # Fonts
    font_b = pygame.font.SysFont("consolas",  15, bold=True)
    font   = pygame.font.SysFont("consolas",  14)
    font_s = pygame.font.SysFont("consolas",  12)

    sim = AGVSim(screen, (font_b, font, font_s))

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit(); sys.exit()

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit(); sys.exit()

                elif event.key == pygame.K_SPACE:
                    if sim.done:
                        sim.load_experiment(sim.exp_num)
                    sim.moving = not sim.moving
                    sim.msg    = ""

                elif event.key == pygame.K_r:
                    sim.load_experiment(sim.exp_num)

                elif event.key == pygame.K_1:
                    sim.load_experiment("1")
                elif event.key == pygame.K_2:
                    sim.load_experiment("2")
                elif event.key == pygame.K_3:
                    sim.load_experiment("3")
                elif event.key == pygame.K_4:
                    sim.load_experiment("4")

            elif event.type == pygame.MOUSEBUTTONDOWN:
                mx, my = event.pos
                if mx < W_GRID and my < H_GRID:
                    sim.toggle_wall(mx, my)

        sim.update()
        sim.draw()
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
