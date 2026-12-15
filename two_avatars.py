
import pygame
import math
import sys

pygame.init()

# Window
WIDTH = 1000
HEIGHT = 650
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI AVATAR DANCE WORKOUT")

clock = pygame.time.Clock()

# Fonts
title_font = pygame.font.SysFont("arial", 34, bold=True)
normal_font = pygame.font.SysFont("arial", 20)
small_font = pygame.font.SysFont("arial", 16)

# Colors
BACKGROUND = (255, 244, 232)
FLOOR = (238, 218, 201)
DARK = (65, 54, 51)
WHITE = (255, 255, 255)
PINK = (255, 190, 190)
BROWN = (105, 67, 45)


def draw_text(text, font, color, x, y):
    image = font.render(text, True, color)
    screen.blit(image, (x, y))


def draw_avatar(x, phase, hair_color, shirt_color, skin_color):
    """
    Draw one cartoon avatar.
    Both avatars receive the same phase, so they dance together.
    """

    # Dance movement
    bounce = math.sin(phase * 2) * 9
    arm_angle = math.sin(phase * 2) * 0.8
    leg_angle = math.sin(phase * 2) * 0.35

    center_y = 340 + bounce

    # Shadow
    pygame.draw.ellipse(
        screen, (210, 190, 175),
        (x - 65, 535, 130, 18)
    )

    # Legs
    hip_y = center_y + 85

    left_leg_angle = leg_angle
    right_leg_angle = -leg_angle

    left_knee = (
        x - 20 + math.sin(left_leg_angle) * 35,
        hip_y + 55
    )

    right_knee = (
        x + 20 + math.sin(right_leg_angle) * 35,
        hip_y + 55
    )

    left_foot = (
        left_knee[0] - 10,
        left_knee[1] + 48
    )

    right_foot = (
        right_knee[0] + 10,
        right_knee[1] + 48
    )

    pygame.draw.line(
        screen, DARK, (x - 17, hip_y), left_knee, 18
    )
    pygame.draw.line(
        screen, DARK, left_knee, left_foot, 16
    )

    pygame.draw.line(
        screen, DARK, (x + 17, hip_y), right_knee, 18
    )
    pygame.draw.line(
        screen, DARK, right_knee, right_foot, 16
    )

    # Shoes
    pygame.draw.ellipse(
        screen, WHITE,
        (left_foot[0] - 15, left_foot[1] - 5, 38, 19)
    )
    pygame.draw.ellipse(
        screen, WHITE,
        (right_foot[0] - 15, right_foot[1] - 5, 38, 19)
    )

    # Body
    body_rect = pygame.Rect(
        x - 35, center_y - 10, 70, 105
    )
    pygame.draw.rect(
        screen, shirt_color, body_rect, border_radius=18
    )

    # Neck
    pygame.draw.rect(
        screen, skin_color,
        (x - 10, center_y - 40, 20, 30)
    )

    # Arms
    shoulder_y = center_y + 5

    left_end = (
        x - 48 + math.sin(arm_angle) * 35,
        shoulder_y - math.cos(arm_angle) * 55
    )

    right_end = (
        x + 48 - math.sin(arm_angle) * 35,
        shoulder_y - math.cos(arm_angle) * 55
    )

    pygame.draw.line(
        screen, skin_color,
        (x - 30, shoulder_y), left_end, 15
    )

    pygame.draw.line(
        screen, skin_color,
        (x + 30, shoulder_y), right_end, 15
    )

    # Hands
    pygame.draw.circle(screen, skin_color, left_end, 9)
    pygame.draw.circle(screen, skin_color, right_end, 9)

    # Head
    head_y = center_y - 75

    pygame.draw.circle(
        screen, skin_color,
        (x, int(head_y)), 43
    )

    # Hair behind head
    pygame.draw.arc(
        screen, hair_color,
        (x - 48, head_y - 48, 96, 105),
        math.pi, math.pi * 2, 18
    )

    # Long hair
    pygame.draw.ellipse(
        screen, hair_color,
        (x - 47, head_y - 15, 18, 100)
    )
    pygame.draw.ellipse(
        screen, hair_color,
        (x + 29, head_y - 15, 18, 100)
    )

    # Hair top
    pygame.draw.ellipse(
        screen, hair_color,
        (x - 43, head_y - 47, 86, 35)
    )

    # Face
    pygame.draw.circle(
        screen, DARK, (x - 14, int(head_y - 2)), 3
    )
    pygame.draw.circle(
        screen, DARK, (x + 14, int(head_y - 2)), 3
    )

    # Smile
    pygame.draw.arc(
        screen, DARK,
        (x - 12, head_y + 3, 24, 17),
        0, math.pi, 2
    )

    # Cheeks
    pygame.draw.circle(
        screen, PINK, (x - 25, int(head_y + 12)), 7
    )
    pygame.draw.circle(
        screen, PINK, (x + 25, int(head_y + 12)), 7
    )


# Main loop
running = True
dance_phase = 0

while running:

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    dance_phase += 0.055

    # Background
    screen.fill(BACKGROUND)

    # Header
    draw_text(
        "AI AVATAR DANCE WORKOUT",
        title_font, DARK, 250, 35
    )

    draw_text(
        "Follow the movement and dance together!",
        normal_font, DARK, 315, 85
    )

    # Floor
    pygame.draw.rect(
        screen, FLOOR,
        (0, 550, WIDTH, 100)
    )

    # Avatar cards
    pygame.draw.rect(
        screen, WHITE,
        (180, 145, 260, 420),
        border_radius=25
    )

    pygame.draw.rect(
        screen, WHITE,
        (560, 145, 260, 420),
        border_radius=25
    )

    # Two avatars dancing together
    draw_avatar(
        310, dance_phase,
        (95, 55, 35),
        (255, 220, 220),
        (255, 210, 180)
    )

    draw_avatar(
        690, dance_phase,
        (55, 38, 30),
        (220, 225, 245),
        (245, 195, 160)
    )

    # Names
    draw_text(
        "AVATAR 1", normal_font, DARK, 265, 510
    )

    draw_text(
        "AVATAR 2", normal_font, DARK, 645, 510
    )

    draw_text(
        "BOTH AVATARS DANCE TOGETHER",
        small_font, DARK, 360, 600
    )

    pygame.display.flip()
    clock.tick(60)

pygame.quit()
sys.exit()
