"""Interactive Pygame visualiser for the trained SMARTPARK PPO policy."""

from __future__ import annotations

import argparse
import inspect
import sys
from collections import Counter
from pathlib import Path

import pygame
import torch

from agents.ppo_agent import PPOAgent
from agents.sumo_action_manager import SUMOActionManager
from environment.city_scenario import load_city_scenario
from environment.network_parking_env import NetworkParkingEnvironment
from training.checkpoints import load_checkpoint


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "models/checkpoints/sumo_pilot_100/smartpark_sumo_ppo.pt"
MAPS = ("grid_44", "organic_42", "organic_43", "radial_44")
MAX_TICKS = 5000
VEHICLE_COUNT = 36

WIDTH, HEIGHT = 1500, 900
SIDEBAR = 340
FPS = 60

BG = (17, 23, 34)
PANEL = (25, 34, 48)
ROAD = (73, 83, 98)
ROAD_EDGE = (117, 128, 143)
TEXT = (231, 237, 245)
MUTED = (151, 165, 183)
GREEN = (65, 205, 133)
BLUE = (70, 160, 245)
ORANGE = (244, 165, 66)
RED = (235, 91, 91)
PURPLE = (174, 130, 245)
CYAN = (67, 205, 210)


def construct_agent(manager):
    """Construct PPOAgent using its declared constructor parameter names."""
    signature = inspect.signature(PPOAgent)
    values = {
        "state_dim": manager.observation_dim,
        "obs_dim": manager.observation_dim,
        "observation_dim": manager.observation_dim,
        "input_dim": manager.observation_dim,
        "action_dim": manager.action_dim,
        "output_dim": manager.action_dim,
        "device": torch.device("cpu"),
    }

    kwargs = {}
    positional = []
    for name, parameter in signature.parameters.items():
        if name in ("self", "args", "kwargs"):
            continue
        if name in values:
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(values[name])
            else:
                kwargs[name] = values[name]
        elif parameter.default is inspect.Parameter.empty:
            raise TypeError(
                f"Cannot infer required PPOAgent parameter {name!r}. "
                f"Constructor signature: {signature}"
            )

    return PPOAgent(*positional, **kwargs)


def restore_checkpoint(agent, path):
    """Call the project's checkpoint loader without assuming argument order."""
    signature = inspect.signature(load_checkpoint)
    values = {
        "agent": agent,
        "model": agent,
        "policy": agent,
        "path": str(path),
        "checkpoint_path": str(path),
        "filepath": str(path),
        "file_path": str(path),
        "filename": str(path),
        "map_location": "cpu",
        "device": torch.device("cpu"),
    }

    kwargs = {}
    positional = []
    for name, parameter in signature.parameters.items():
        if name in ("self", "args", "kwargs"):
            continue
        if name in values:
            value = values[name]
            if parameter.kind == inspect.Parameter.POSITIONAL_ONLY:
                positional.append(value)
            else:
                kwargs[name] = value
        elif parameter.default is inspect.Parameter.empty:
            raise TypeError(
                f"Cannot infer required checkpoint-loader parameter {name!r}. "
                f"Loader signature: {signature}"
            )

    return load_checkpoint(*positional, **kwargs)


class Simulation:
    def __init__(self, map_name: str, checkpoint: Path):
        self.map_name = map_name
        self.checkpoint = checkpoint
        self.scenario = load_city_scenario(
            str(ROOT / "data/scenarios/generated" / f"{map_name}.json")
        )
        self.env = NetworkParkingEnvironment(
            self.scenario, demand_profile="normal"
        )
        self.manager = SUMOActionManager(self.scenario, MAX_TICKS)

        if self.manager.observation_dim != 23 or self.manager.action_dim != 4:
            raise ValueError(
                f"Checkpoint expects 23 observations / 4 actions; "
                f"{map_name} provides {self.manager.observation_dim} / "
                f"{self.manager.action_dim}"
            )

        if not checkpoint.is_file():
            raise FileNotFoundError(f"PPO checkpoint not found: {checkpoint}")

        self.agent = construct_agent(self.manager)
        restore_checkpoint(self.agent, checkpoint)
        self.agent.policy.eval()

        self.env.lot_selector = (
            lambda arrival, candidates: self.manager.choose_candidate(
                self.env, arrival, candidates, self.agent, deterministic=True
            )
        )

        self.finished = False
        self.last_summary = self.env.summary()

    def step(self):
        if self.finished:
            return
        self.env.step(dt=1.0)
        self.last_summary = self.env.summary()

        counts = self.status_counts()
        total = sum(counts.values())
        terminal = counts.get("departed", 0) + counts.get("rejected", 0)
        if terminal >= VEHICLE_COUNT or self.env.tick >= MAX_TICKS:
            self.finished = True

    def status_counts(self):
        counts = Counter()
        for vehicle in self.env.vehicles.values():
            status = getattr(vehicle.status, "value", str(vehicle.status))
            counts[status] += 1
        return counts


def make_button(screen, rect, label, font, mouse, active=False):
    hovered = rect.collidepoint(mouse)
    color = (55, 79, 105) if active else ((57, 72, 91) if hovered else (39, 52, 70))
    pygame.draw.rect(screen, color, rect, border_radius=7)
    pygame.draw.rect(screen, (78, 98, 122), rect, 1, border_radius=7)
    surface = font.render(label, True, TEXT)
    screen.blit(surface, surface.get_rect(center=rect.center))


def draw_text(screen, font, text, x, y, color=TEXT):
    screen.blit(font.render(str(text), True, color), (x, y))


def map_transform(bounds, area):
    min_x, min_y, max_x, max_y = bounds
    pad = 34
    scale = min(
        (area.width - 2 * pad) / max(1, max_x - min_x),
        (area.height - 2 * pad) / max(1, max_y - min_y),
    )
    used_w = (max_x - min_x) * scale
    used_h = (max_y - min_y) * scale
    offset_x = area.x + (area.width - used_w) / 2
    offset_y = area.y + (area.height - used_h) / 2

    def point(position):
        x, y = position
        return (
            int(offset_x + (x - min_x) * scale),
            int(offset_y + (max_y - y) * scale),
        )

    return point, scale


def draw_world(screen, sim, area, fonts):
    point, scale = map_transform(sim.scenario.bounds, area)
    network = sim.scenario.network

    # Draw lane-level road geometry from the loaded SUMO network.
    for road in network.roads.values():
        for lane in road.lanes:
            if len(lane.shape) >= 2:
                coords = [point(p) for p in lane.shape]
                pygame.draw.lines(screen, ROAD_EDGE, False, coords, 9)
                pygame.draw.lines(screen, ROAD, False, coords, 5)

    # Junctions.
    for node in network.nodes.values():
        p = point(node.position)
        pygame.draw.circle(screen, (105, 117, 132), p, 3)

    # Parking-lot footprints and individual slots.
    for lot in sim.env.lots.values():
        polygon = [point(p) for p in lot.footprint]
        if len(polygon) >= 3:
            pygame.draw.polygon(screen, (39, 69, 69), polygon)
            pygame.draw.polygon(screen, (83, 143, 132), polygon, 2)

        for slot in lot.slots:
            p = point(slot.position)
            status = getattr(slot.status, "value", str(slot.status))
            color = GREEN if status == "occupied" else (ORANGE if status == "reserved" else (115, 133, 151))
            w = max(4, int(4.4 * scale))
            h = max(3, int(2.2 * scale))
            pygame.draw.rect(screen, color, (p[0] - w // 2, p[1] - h // 2, w, h), border_radius=2)

        label = fonts["small"].render(lot.lot_id.replace("parking_", "LOT "), True, TEXT)
        center = point(lot.center)
        screen.blit(label, (center[0] - label.get_width() // 2, center[1] - 20))

    # Entry/exit gates.
    for gate in sim.scenario.gates:
        p = point(gate.position)
        color = CYAN if gate.entry_enabled else ORANGE
        pygame.draw.circle(screen, color, p, 6)
        pygame.draw.circle(screen, BG, p, 2)

    # Moving vehicles: positions/headings are from the actual movement runtime.
    runtime = sim.env.movement_runtime
    for vehicle_id, vehicle in runtime.vehicles.items():
        if vehicle.finished:
            continue
        x, y = point(vehicle.position)
        angle = vehicle.heading
        half_l = max(5.0, vehicle.length * scale / 2)
        half_w = max(3.0, vehicle.width * scale / 2)
        forward = (math_cos(angle), -math_sin(angle))
        side = (-forward[1], forward[0])
        corners = []
        for along, across in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            corners.append((
                int(x + along * half_l * forward[0] + across * half_w * side[0]),
                int(y + along * half_l * forward[1] + across * half_w * side[1]),
            ))
        pygame.draw.polygon(screen, BLUE, corners)
        pygame.draw.polygon(screen, (210, 231, 255), corners, 1)
        if scale > 0.65:
            pygame.draw.circle(screen, TEXT, (x, y), 2)

    # Keep parked cars visible after they leave the movement runtime.
    for lot in sim.env.lots.values():
        for slot in lot.slots:
            if slot.vehicle_id:
                p = point(slot.position)
                pygame.draw.circle(screen, GREEN, p, max(3, int(2.4 * scale)))

    return point, scale


def math_cos(value):
    import math
    return math.cos(value)


def math_sin(value):
    import math
    return math.sin(value)


def slider_rate(position):
    import math
    position = max(0.0, min(1.0, float(position)))
    if position <= 0.5:
        f = position * 2.0
        return math.exp(math.log(2) + f * (math.log(10) - math.log(2)))
    f = (position - 0.5) * 2.0
    return math.exp(math.log(10) + f * (math.log(120) - math.log(10)))


def slider_position(rate):
    import math
    rate = max(2.0, min(120.0, float(rate)))
    if rate <= 10:
        f = (math.log(rate) - math.log(2)) / (math.log(10) - math.log(2))
        return 0.5 * f
    f = (math.log(rate) - math.log(10)) / (math.log(120) - math.log(10))
    return 0.5 + 0.5 * f


def draw_sidebar(screen, sim, running, ticks_per_second, fonts, mouse):
    x = WIDTH - SIDEBAR
    pygame.draw.rect(screen, PANEL, (x, 0, SIDEBAR, HEIGHT))
    pygame.draw.line(screen, (56, 70, 89), (x, 0), (x, HEIGHT), 2)

    draw_text(screen, fonts["title"], "SMARTPARK AI", x + 24, 24)
    draw_text(screen, fonts["small"], "PPO POLICY • LIVE INFERENCE", x + 25, 59, CYAN)
    draw_text(screen, fonts["body"], f"Scenario: {sim.map_name}", x + 24, 102)
    draw_text(screen, fonts["small"], f"Tick: {sim.env.tick:,} / {MAX_TICKS:,}", x + 24, 132, MUTED)

    button_y = 166
    make_button(screen, pygame.Rect(x + 22, button_y, 140, 38), "Resume" if not running else "Pause", fonts["body"], mouse, running)
    make_button(screen, pygame.Rect(x + 174, button_y, 140, 38), "Restart", fonts["body"], mouse)

    # Speed lever: midpoint = 1x = 10 simulation ticks/second.
    track = pygame.Rect(x + 27, 231, SIDEBAR - 54, 6)
    pygame.draw.rect(screen, (66, 82, 102), track, border_radius=4)
    knob_x = int(track.left + slider_position(ticks_per_second) * track.width)
    pygame.draw.circle(screen, CYAN, (knob_x, track.centery), 10)
    pygame.draw.circle(screen, TEXT, (knob_x, track.centery), 10, 2)

    multiplier = ticks_per_second / 10.0
    speed_label = "1x" if abs(multiplier - 1.0) < 0.015 else f"{multiplier:.1f}x"
    draw_text(screen, fonts["body"], f"Speed: {ticks_per_second:.1f} ticks/sec ({speed_label})", x + 24, 197)
    draw_text(screen, fonts["small"], "2 ticks/s", x + 24, 246, MUTED)
    draw_text(screen, fonts["small"], "1x", x + SIDEBAR // 2 - 8, 246, CYAN)
    draw_text(screen, fonts["small"], "120 ticks/s", x + SIDEBAR - 100, 246, MUTED)

    draw_text(screen, fonts["heading"], "SCENARIO", x + 24, 278)
    for i, name in enumerate(MAPS):
        rect = pygame.Rect(x + 22 + (i % 2) * 150, 310 + (i // 2) * 39, 140, 32)
        make_button(screen, rect, name, fonts["small"], mouse, name == sim.map_name)

    counts = sim.status_counts()
    draw_text(screen, fonts["heading"], "LIVE VEHICLE STATUS", x + 24, 408)
    rows = [
        ("Queued", "queued", ORANGE),
        ("Inbound", "inbound", BLUE),
        ("Parked", "parked", GREEN),
        ("Outbound", "outbound", PURPLE),
        ("Departed", "departed", CYAN),
        ("Rejected", "rejected", RED),
    ]
    for i, (label, key, color) in enumerate(rows):
        y = 448 + i * 39
        pygame.draw.circle(screen, color, (x + 31, y + 10), 5)
        draw_text(screen, fonts["body"], label, x + 47, y)
        value = fonts["body"].render(str(counts.get(key, 0)), True, TEXT)
        screen.blit(value, (x + SIDEBAR - 45 - value.get_width(), y))

    summary = sim.env.summary()
    draw_text(screen, fonts["heading"], "PARKING CAPACITY", x + 24, 700)
    draw_text(screen, fonts["body"], f"Occupied: {summary.get('occupied_slots', 0)}", x + 24, 739)
    draw_text(screen, fonts["body"], f"Reserved: {summary.get('reserved_slots', 0)}", x + 24, 772)
    draw_text(screen, fonts["body"], f"Available: {summary.get('available_slots', 0)}", x + 24, 805)
    draw_text(screen, fonts["small"], "Drag the speed lever while running", x + 24, 846, MUTED)
    draw_text(screen, fonts["small"], "SPACE: pause/resume   R: restart   +/-: speed", x + 24, 870, MUTED)


def run_smoke_test(map_name, checkpoint, steps):
    sim = Simulation(map_name, checkpoint)
    torch.set_grad_enabled(False)
    for _ in range(steps):
        sim.step()
        if sim.finished:
            break
    print(f"Smoke test passed: map={map_name}, tick={sim.env.tick}")
    print(f"Status: {dict(sim.status_counts())}")
    print(f"Summary: {sim.env.summary()}")
    return 0


def run_gui(map_name, checkpoint):
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("SMARTPARK AI — PPO Network Simulator")
    clock = pygame.time.Clock()

    fonts = {
        "title": pygame.font.SysFont("segoeui", 27, bold=True),
        "heading": pygame.font.SysFont("segoeui", 18, bold=True),
        "body": pygame.font.SysFont("segoeui", 16),
        "small": pygame.font.SysFont("segoeui", 13),
    }

    torch.set_grad_enabled(False)
    sim = Simulation(map_name, checkpoint)
    running = False
    ticks_per_second = 10.0  # Midpoint: 1x
    tick_accumulator = 0.0
    dragging_speed = False
    alive = True
    mouse = (0, 0)

    while alive:
        mouse = pygame.mouse.get_pos()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                alive = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    alive = False
                elif event.key == pygame.K_SPACE:
                    running = not running and not sim.finished
                elif event.key == pygame.K_r:
                    sim = Simulation(sim.map_name, checkpoint)
                    running = False
                    tick_accumulator = 0.0
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    ticks_per_second = min(120.0, ticks_per_second * 1.2)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    ticks_per_second = max(2.0, ticks_per_second / 1.2)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                px, py = event.pos
                sx = WIDTH - SIDEBAR
                if sx + 22 <= px <= sx + 162 and 166 <= py <= 204:
                    running = not running and not sim.finished
                elif sx + 174 <= px <= sx + 314 and 166 <= py <= 204:
                    sim = Simulation(sim.map_name, checkpoint)
                    running = False
                    tick_accumulator = 0.0
                elif sx + 27 <= px <= sx + SIDEBAR - 27 and 216 <= py <= 251:
                    dragging_speed = True
                    ticks_per_second = slider_rate(
                        (px - (sx + 27)) / (SIDEBAR - 54)
                    )
                elif sx + 22 <= px <= sx + 322 and 310 <= py <= 381:
                    col = 0 if px < sx + 172 else 1
                    row = 0 if py < 346 else 1
                    index = row * 2 + col
                    if index < len(MAPS):
                        selected = MAPS[index]
                        if selected != sim.map_name:
                            sim = Simulation(selected, checkpoint)
                            running = False
                            tick_accumulator = 0.0
            elif event.type == pygame.MOUSEMOTION and dragging_speed:
                sx = WIDTH - SIDEBAR
                ticks_per_second = slider_rate(
                    (event.pos[0] - (sx + 27)) / (SIDEBAR - 54)
                )
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_speed = False

        # Advance whole simulation ticks at the selected real-time rate.
        elapsed = min(clock.tick(FPS) / 1000.0, 0.25)
        if running and not sim.finished:
            tick_accumulator += elapsed * ticks_per_second
            while tick_accumulator >= 1.0 and not sim.finished:
                sim.step()
                tick_accumulator -= 1.0
            if sim.finished:
                running = False
                tick_accumulator = 0.0

        screen.fill(BG)
        world_area = pygame.Rect(0, 0, WIDTH - SIDEBAR, HEIGHT)
        draw_world(screen, sim, world_area, fonts)
        draw_sidebar(screen, sim, running, ticks_per_second, fonts, mouse)

        if sim.finished:
            banner = fonts["heading"].render(
                "SIMULATION COMPLETE" if sim.env.tick < MAX_TICKS else "TICK LIMIT REACHED",
                True, GREEN if sim.env.tick < MAX_TICKS else ORANGE
            )
            screen.blit(banner, (28, 24))

        pygame.display.flip()

    pygame.quit()
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", choices=MAPS, default="grid_44")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args()

    if args.smoke_test:
        return run_smoke_test(args.map, args.checkpoint, args.steps)
    return run_gui(args.map, args.checkpoint)


if __name__ == "__main__":
    raise SystemExit(main())
