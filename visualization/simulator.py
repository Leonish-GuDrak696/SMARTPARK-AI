"""Live Pygame visualisation for SMARTPARK-AI."""

from dataclasses import replace

import pygame

from config import create_config
from environment.parking_env import ParkingEnvironment


WIDTH, HEIGHT = 1280, 900
PANEL_X = 880
SCALE = 1.05
ORIGIN = (70, 70)

BG = (235, 240, 246)
ROAD = (105, 119, 137)
ROAD_EDGE = (76, 89, 106)
TEXT = (232, 238, 246)
MUTED = (151, 166, 185)
GREEN = (78, 201, 145)
BLUE = (91, 166, 245)
AMBER = (245, 183, 76)


def create_environment():
    config = replace(create_config(3, 5, 15), random_seed=42)
    env = ParkingEnvironment(config)
    env.dispatch_all_vehicles()
    return env


def screen_pos(position):
    return (
        int(ORIGIN[0] + position[0] * SCALE),
        int(ORIGIN[1] + position[1] * SCALE),
    )


def draw_world(screen, env, small_font):
    screen.fill(BG, (0, 0, PANEL_X, HEIGHT))

    # Restricted city terrain: drawn beneath roads and vehicles.
    terrain_colors = {
        "water": (104, 174, 207),
        "forest": (116, 158, 112),
        "mountain": (157, 145, 133),
        "restricted": (174, 151, 174),
    }
    for region in getattr(env, "terrain", ()).regions:
        polygon = [screen_pos(point) for point in region.vertices]
        pygame.draw.polygon(
            screen,
            terrain_colors.get(region.terrain_type, (150, 150, 150)),
            polygon,
        )
        pygame.draw.polygon(screen, (70, 83, 96), polygon, 2)

    # Road network
    for section in env.grid.road_sections:
        a = screen_pos(section.start_position)
        b = screen_pos(section.end_position)
        pygame.draw.line(screen, ROAD_EDGE, a, b, 34)
        pygame.draw.line(screen, ROAD, a, b, 29)
        pygame.draw.line(screen, (190, 199, 210), a, b, 1)

    # Roundabouts and central obstacles
    for geometry in env.grid.get_all_roundabouts().values():
        center = screen_pos(geometry.center)
        pygame.draw.circle(
            screen, (246, 248, 251), center,
            int((geometry.circulation_radius + 2) * SCALE), 2
        )
        pygame.draw.circle(
            screen, (215, 222, 231), center,
            int(geometry.circulation_radius * SCALE), 2
        )
        pygame.draw.circle(
            screen, (111, 122, 137), center,
            int(geometry.statue_radius * SCALE)
        )

    for position in env.grid.intersections.values():
        pygame.draw.circle(screen, (83, 98, 116), screen_pos(position), 5)

    # Parking slots: green = available, amber = reserved, blue = occupied
    slot_colors = {
        "available": (90, 177, 139),
        "reserved": (242, 177, 67),
        "occupied": (72, 113, 176),
    }

    for area in env.parking_areas:
        for slot in area.slots:
            x, y = screen_pos(slot.position)
            rect = (
                pygame.Rect(x - 5, y - 9, 10, 18)
                if area.orientation == "horizontal"
                else pygame.Rect(x - 9, y - 5, 18, 10)
            )
            color = slot_colors.get(slot.status.value, (90, 177, 139))
            pygame.draw.rect(screen, color, rect, border_radius=2)
            pygame.draw.rect(screen, (250, 252, 255), rect, 1, border_radius=2)

        label_pos = screen_pos(area.position)
        screen.blit(
            small_font.render(area.area_id, True, (35, 48, 64)),
            (label_pos[0] - 19, label_pos[1] - 22)
        )

    # Vehicles
    vehicle_colors = {
        "navigating": (34, 115, 220),
        "waiting": (236, 157, 48),
        "parked": (35, 157, 105),
        "idle": (125, 137, 153),
        "exited": (160, 160, 160),
    }

    for vehicle in env.vehicles:
        point = screen_pos(vehicle.position)
        color = vehicle_colors.get(vehicle.status.value, (125, 137, 153))
        radius = max(4, int(vehicle.radius * SCALE))
        pygame.draw.circle(screen, (255, 255, 255), point, radius + 2)
        pygame.draw.circle(screen, color, point, radius)

    # Map legend
    legend = [
        ((34, 115, 220), "Moving"),
        ((236, 157, 48), "Waiting"),
        ((35, 157, 105), "Parked"),
        ((90, 177, 139), "Free slot"),
        ((72, 113, 176), "Occupied"),
    ]
    cursor = 24
    for color, label in legend:
        pygame.draw.circle(screen, color, (cursor + 5, HEIGHT - 30), 5)
        rendered = small_font.render(label, True, (62, 75, 92))
        screen.blit(rendered, (cursor + 16, HEIGHT - 37))
        cursor += rendered.get_width() + 42


def draw_dashboard(screen, env, font, small, paused, speed):
    pygame.draw.rect(screen, (20, 27, 39), (PANEL_X, 0, WIDTH - PANEL_X, HEIGHT))
    x = PANEL_X + 24

    def heading(label, value, y, color=TEXT):
        screen.blit(small.render(label, True, MUTED), (x, y))
        screen.blit(font.render(str(value), True, color), (x, y + 22))

    screen.blit(font.render("SMARTPARK-AI", True, TEXT), (x, 28))
    screen.blit(small.render("AUTONOMOUS PARKING SIMULATION", True, MUTED), (x, 58))
    pygame.draw.line(screen, (55, 69, 89), (x, 92), (WIDTH - 24, 92), 1)

    vehicles = env.vehicles
    parked = sum(v.is_parked for v in vehicles)
    moving = sum(v.status.value == "navigating" for v in vehicles)
    waiting = sum(v.status.value == "waiting" for v in vehicles)
    idle = sum(v.status.value == "idle" for v in vehicles)
    exited = sum(v.is_exited for v in vehicles)

    capacity = sum(a.capacity for a in env.parking_areas)
    occupied = sum(a.occupied_slots for a in env.parking_areas)
    reserved = sum(a.reserved_slots for a in env.parking_areas)

    screen.blit(font.render("LIVE STATUS", True, TEXT), (x, 116))
    heading("Simulation tick", f"{env.simulation_step:,}", 158, BLUE)
    heading("Vehicles parked", f"{parked} / {len(vehicles)}", 222, GREEN)
    heading("Currently navigating", moving, 286, BLUE)
    heading("Waiting / idle / exited", f"{waiting} / {idle} / {exited}", 350, AMBER)
    heading("Parking occupancy", f"{occupied} / {capacity}", 414, GREEN)
    heading("Reserved slots", reserved, 478, AMBER)

    bar = pygame.Rect(x, 552, WIDTH - PANEL_X - 48, 13)
    pygame.draw.rect(screen, (55, 69, 89), bar, border_radius=6)
    if capacity:
        fill_width = int(bar.width * occupied / capacity)
        if fill_width:
            pygame.draw.rect(
                screen, GREEN,
                (bar.x, bar.y, fill_width, bar.height),
                border_radius=6
            )

    pygame.draw.line(screen, (55, 69, 89), (x, 598), (WIDTH - 24, 598), 1)
    screen.blit(font.render("CONTROLS", True, TEXT), (x, 620))

    for index, (key, description) in enumerate([
        ("SPACE", "Pause / resume"),
        ("R", "Restart demo"),
        ("+ / -", "Simulation speed"),
        ("ESC", "Quit"),
    ]):
        y = 662 + index * 38
        screen.blit(small.render(key, True, BLUE), (x, y))
        screen.blit(small.render(description, True, MUTED), (x + 105, y))

    state = "PAUSED" if paused else "RUNNING"
    color = AMBER if paused else GREEN
    screen.blit(small.render(f"{state}  |  {speed}x", True, color), (x, HEIGHT - 42))


def run_simulation():
    pygame.init()
    pygame.display.set_caption("SMARTPARK-AI | Autonomous Parking Simulator")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("arial", 21, bold=True)
    small = pygame.font.SysFont("arial", 15)

    env = create_environment()
    paused = False
    speed = 1
    frame_counter = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    env = create_environment()
                    frame_counter = 0
                elif event.key in (
                    pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS
                ):
                    speed = min(8, speed * 2)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    speed = max(1, speed // 2)

        if not paused:
            frame_counter += 1
            if frame_counter >= max(1, 8 // speed):
                frame_counter = 0
                env.step()

        draw_world(screen, env, small)
        draw_dashboard(screen, env, font, small, paused, speed)

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()


if __name__ == "__main__":
    run_simulation()
