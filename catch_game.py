
import pygame
import random
import sys

# Initialize Pygame
pygame.init()

# Screen settings
WIDTH = 600
HEIGHT = 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Pixel Lab - Catch Game")

clock = pygame.time.Clock()
FPS = 60

# Sunset color palette
BACKGROUND = (255, 247, 237)
PANEL = (255, 255, 255)
ORANGE = (244, 112, 72)
DARK_ORANGE = (210, 78, 48)
YELLOW = (255, 193, 92)
DARK = (55, 48, 48)
MUTED = (145, 125, 115)
LIGHT_LINE = (240, 225, 210)
RED = (220, 75, 65)
WHITE = (255, 255, 255)

# Fonts
title_font = pygame.font.SysFont("Arial", 48, bold=True)
font = pygame.font.SysFont("Arial", 27, bold=True)
small_font = pygame.font.SysFont("Arial", 19)
tiny_font = pygame.font.SysFont("Arial", 16)

# Basket settings
basket_width = 100
basket_height = 25
basket_x = WIDTH // 2 - basket_width // 2
basket_y = HEIGHT - 70
basket_speed = 7

# Falling object settings
object_size = 25
object_x = random.randint(0, WIDTH - object_size)
object_y = 0
object_speed = 5

# Game settings
score = 0
missed = 0
game_state = "start"
catch_particles = []
score_popups = []

def reset_game():
    global basket_x, object_x, object_y, score, missed, game_state

    basket_x = WIDTH // 2 - basket_width // 2
    object_x = random.randint(0, WIDTH - object_size)
    object_y = 0

    score = 0
    missed = 0
    game_state = "playing"


def draw_background():
    screen.fill(BACKGROUND)

    # Subtle decorative circles
    pygame.draw.circle(screen, (255, 235, 215), (40, 150), 75)
    pygame.draw.circle(screen, (255, 239, 220), (560, 480), 100)

    # Header panel
    pygame.draw.rect(
        screen, PANEL,
        (20, 20, WIDTH - 40, 105),
        border_radius=18
    )

    pygame.draw.line(
        screen, LIGHT_LINE,
        (40, 125), (WIDTH - 40, 125), 2
    )


def draw_hud():
    # Game title
    title = font.render("CATCH GAME", True, DARK)
    screen.blit(title, (40, 35))

    subtitle = tiny_font.render(
        "PIXEL LAB ARCADE", True, MUTED
    )
    screen.blit(subtitle, (42, 72))

    # Score
    score_label = tiny_font.render("SCORE", True, MUTED)
    score_value = font.render(str(score), True, ORANGE)

    screen.blit(score_label, (350, 35))
    screen.blit(score_value, (350, 58))

    # Missed objects
    missed_label = tiny_font.render("MISSED", True, MUTED)
    screen.blit(missed_label, (465, 35))

    missed_value = font.render(f"{missed}/5", True, RED)
    screen.blit(missed_label, (465, 35))
    screen.blit(missed_value, (465, 58))

    # Progress indicators
    for i in range(5):
        color = RED if i < missed else LIGHT_LINE
        pygame.draw.circle(
            screen, color,
            (475 + i * 17, 105), 5
        )


def draw_basket():
    # Basket shadow
    pygame.draw.rect(
        screen, (235, 204, 184),
        (basket_x + 3, basket_y + 5, basket_width, basket_height),
        border_radius=9
    )

    # Basket body
    pygame.draw.rect(
        screen, ORANGE,
        (basket_x, basket_y, basket_width, basket_height),
        border_radius=9
    )

    # Basket top edge
    pygame.draw.line(
        screen, DARK_ORANGE,
        (basket_x + 10, basket_y + 5),
        (basket_x + basket_width - 10, basket_y + 5),
        3
    )


def draw_object():
    center_x = object_x + object_size // 2
    center_y = object_y + object_size // 2

    # Object shadow
    pygame.draw.circle(
        screen, (235, 215, 190),
        (center_x + 2, center_y + 3),
        object_size // 2
    )

    # Falling object
    pygame.draw.circle(
        screen, YELLOW,
        (center_x, center_y),
        object_size // 2
    )

    # Highlight
    pygame.draw.circle(
        screen, WHITE,
        (center_x - 5, center_y - 5),
        4
    )


def draw_center_message(title, message, button_text):
    # Overlay
    overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    overlay.fill((55, 48, 48, 100))
    screen.blit(overlay, (0, 0))

    # Message card
    card = pygame.Rect(65, 245, WIDTH - 130, 220)

    pygame.draw.rect(
        screen, PANEL, card, border_radius=22
    )

    title_surface = title_font.render(title, True, DARK)
    title_rect = title_surface.get_rect(
        center=(WIDTH // 2, 305)
    )
    screen.blit(title_surface, title_rect)

    message_surface = small_font.render(message, True, MUTED)
    message_rect = message_surface.get_rect(
        center=(WIDTH // 2, 355)
    )
    screen.blit(message_surface, message_rect)

    # Button
    button = pygame.Rect(170, 390, 260, 50)

    pygame.draw.rect(
        screen, ORANGE, button, border_radius=12
    )

    button_surface = font.render(button_text, True, WHITE)
    button_rect = button_surface.get_rect(
        center=button.center
    )
    screen.blit(button_surface, button_rect)


# Main game loop
def create_catch_effect(x, y):
    for _ in range(12):
        catch_particles.append({
            "x": x,
            "y": y,
            "dx": random.uniform(-3, 3),
            "dy": random.uniform(-4, 1),
            "life": 25
        })


def update_catch_effect():
    for particle in catch_particles[:]:

        particle["x"] += particle["dx"]
        particle["y"] += particle["dy"]
        particle["life"] -= 1

        if particle["life"] <= 0:
            catch_particles.remove(particle)


def draw_catch_effect():
    for particle in catch_particles:

        pygame.draw.circle(
            screen,
            ORANGE,
            (int(particle["x"]), int(particle["y"])),
            4
        )
def create_score_popup(x, y):
    score_popups.append({
        "x": x,
        "y": y,
        "life": 40
    })


def update_score_popups():
    for popup in score_popups[:]:
        popup["y"] -= 1
        popup["life"] -= 1

        if popup["life"] <= 0:
            score_popups.remove(popup)


def draw_score_popups():
    for popup in score_popups:

        text = font.render("+1", True, ORANGE)

        screen.blit(
            text,
            (int(popup["x"]), int(popup["y"]))
        )
running = True

while running:

    clock.tick(FPS)

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if game_state == "start":
                if event.key == pygame.K_SPACE:
                    reset_game()

            elif game_state == "game_over":
                if event.key == pygame.K_r:
                    reset_game()

    # Game logic
    if game_state == "playing":

        keys = pygame.key.get_pressed()

        if keys[pygame.K_LEFT]:
            basket_x -= basket_speed

        if keys[pygame.K_RIGHT]:
            basket_x += basket_speed

        # Keep basket inside screen
        basket_x = max(
            0,
            min(WIDTH - basket_width, basket_x)
        )

        # Move falling object
        object_y += object_speed

        # Collision detection
        basket_rect = pygame.Rect(
            basket_x, basket_y,
            basket_width, basket_height
        )

        object_rect = pygame.Rect(
            object_x, object_y,
            object_size, object_size
        )

        if basket_rect.colliderect(object_rect):

                score += 1
                create_score_popup(
                    basket_x + basket_width // 2,
                    basket_y - 35
                )

                # Create catch animation
                create_catch_effect(
                    object_x + object_size // 2,
                    basket_y
                )

                object_x = random.randint(
                    0, WIDTH - object_size
                )
                object_y = 0

        # Missed object
        if object_y > HEIGHT:

            missed += 1

            object_x = random.randint(
                0, WIDTH - object_size
            )
            object_y = 0

        # Game over
        if missed >= 5:
            game_state = "game_over"

    # Drawing
    draw_background()
    draw_hud()
    # Update catch animation
    update_catch_effect()
    update_score_popups()
    draw_catch_effect()
    draw_score_popups()
    
    if game_state == "playing":
        draw_object()
        draw_basket()

    elif game_state == "start":
        draw_basket()
        draw_center_message(
            "CATCH IT!",
            "Use LEFT and RIGHT arrow keys",
            "PRESS SPACE TO START"
        )

    elif game_state == "game_over":
        draw_basket()
        draw_center_message(
            "GAME OVER",
            f"Your final score: {score}",
            "PRESS R TO RESTART"
        )

    pygame.display.flip()

pygame.quit()
sys.exit()
