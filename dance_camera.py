import sys
import math
from pathlib import Path

import cv2
import numpy as np
import pygame
import mediapipe as mp

# ==========================================
# 1. SETTINGS
# ==========================================

WIDTH = 1100
HEIGHT = 700
FPS = 30
CAMERA_INDEX = 0
TORSO_SIZE = 130  # ความยาวลำตัวของ Avatar (พิกเซล)
HEAD_R = int(TORSO_SIZE * 0.32)  # รัศมีหัว

MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_lite.task"
if not MODEL_PATH.exists():
    MODEL_PATH = Path.cwd() / "pose_landmarker_lite.task"
if not MODEL_PATH.exists():
    raise FileNotFoundError("Cannot find pose_landmarker_lite.task")

# ==========================================
# 2. PYGAME
# ==========================================

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("AI AVATAR DANCE WORKOUT")
clock = pygame.time.Clock()

title_font = pygame.font.SysFont("arial", 30, bold=True)
font = pygame.font.SysFont("arial", 20, bold=True)
small_font = pygame.font.SysFont("arial", 16)

BACKGROUND = (255, 244, 232)
PANEL_COLORS = [(255, 236, 232), (232, 240, 255)]
WHITE = (255, 255, 255)
DARK = (65, 48, 43)
SKIN = (255, 211, 180)
HAIR = (100, 61, 40)
PANTS = (55, 55, 65)
SHIRT_COLORS = [(246, 177, 180), (170, 195, 235)]

# ==========================================
# 3. MEDIAPIPE
# ==========================================

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=RunningMode.IMAGE,
    num_poses=2,
    min_pose_detection_confidence=0.5,
    min_pose_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)

# index ของจุดที่ใช้
NOSE = 0
L_SH, R_SH = 11, 12
L_EL, R_EL = 13, 14
L_WR, R_WR = 15, 16
L_HIP, R_HIP = 23, 24
L_KN, R_KN = 25, 26
L_AN, R_AN = 27, 28
USED = [NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR,
        L_HIP, R_HIP, L_KN, R_KN, L_AN, R_AN,
        17, 18, 19, 20, 21, 22]  # 17-22 = นิ้วก้อย/นิ้วชี้/นิ้วโป้ง

# ==========================================
# 4. HELPER FUNCTIONS
# ==========================================


def mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def default_pose(cx, cy):
    """ท่ายืนปกติ ใช้ตอนยังไม่เจอคน"""
    pose = {
        NOSE: (cx, cy - 195),
        L_SH: (cx - 52, cy - 130), R_SH: (cx + 52, cy - 130),
        L_EL: (cx - 62, cy - 55), R_EL: (cx + 62, cy - 55),
        L_WR: (cx - 66, cy + 12), R_WR: (cx + 66, cy + 12),
        L_HIP: (cx - 32, cy), R_HIP: (cx + 32, cy),
        L_KN: (cx - 36, cy + 110), R_KN: (cx + 36, cy + 110),
        L_AN: (cx - 36, cy + 220), R_AN: (cx + 36, cy + 220),
    }
    for sg, (pk, ix, th) in ((-1, (17, 19, 21)), (1, (18, 20, 22))):
        pose[pk] = (cx + sg * 71, cy + 34)
        pose[ix] = (cx + sg * 63, cy + 37)
        pose[th] = (cx + sg * 58, cy + 28)
    return pose


def person_center_x(lms):
    xs = [lms[i].x for i in (L_SH, R_SH, L_HIP, R_HIP)]
    return sum(xs) / len(xs)


def landmarks_to_avatar(lms, fw, fh, cx, cy):
    """แปลงจุดของคนในเฟรมกล้อง ให้มาอยู่กลางแผงของ Avatar"""
    pts = {i: (lms[i].x * fw, lms[i].y * fh) for i in USED}
    sh = mid(pts[L_SH], pts[R_SH])
    hp = mid(pts[L_HIP], pts[R_HIP])
    torso = max(dist(sh, hp), 20)
    s = TORSO_SIZE / torso
    return {
        i: (cx + (p[0] - hp[0]) * s, cy + (p[1] - hp[1]) * s)
        for i, p in pts.items()
    }


def smooth(old, new, a=0.5):
    if old is None:
        return dict(new)
    return {
        i: (old[i][0] * (1 - a) + new[i][0] * a,
            old[i][1] * (1 - a) + new[i][1] * a)
        for i in new
    }


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def unit(v):
    d = math.hypot(v[0], v[1])
    if d < 1e-6:
        return (0.0, 1.0)
    return (v[0] / d, v[1] / d)


def ipt(p):
    return (int(p[0]), int(p[1]))


def limb(surface, color, a, b, width):
    pygame.draw.line(surface, color, ipt(a), ipt(b), width)
    pygame.draw.circle(surface, color, ipt(a), width // 2)
    pygame.draw.circle(surface, color, ipt(b), width // 2)


def taper(surface, color, a, b, w1, w2):
    """แขน/ขาแบบเรียวลง กว้างที่ต้น แคบที่ปลาย"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    nx, ny = -dy / length, dx / length
    poly = [
        (a[0] + nx * w1 / 2, a[1] + ny * w1 / 2),
        (b[0] + nx * w2 / 2, b[1] + ny * w2 / 2),
        (b[0] - nx * w2 / 2, b[1] - ny * w2 / 2),
        (a[0] - nx * w1 / 2, a[1] - ny * w1 / 2),
    ]
    pygame.draw.polygon(surface, color, [ipt(q) for q in poly])
    pygame.draw.circle(surface, color, ipt(a), int(w1 / 2))
    pygame.draw.circle(surface, color, ipt(b), int(w2 / 2))


LIGHT = (-0.6, -0.8)  # แสงมาจากซ้ายบน


def shade(color, f):
    return tuple(min(255, max(0, int(c * f))) for c in color)


def taper3d(surface, color, a, b, w1, w2):
    """แขน/ขาทรงกระบอก มีเงาและไฮไลต์ ให้ดูเป็น 3 มิติ"""
    taper(surface, shade(color, 0.70), a, b, w1, w2)
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if length < 1e-3:
        return
    nx, ny = -dy / length, dx / length
    if nx * LIGHT[0] + ny * LIGHT[1] < 0:
        nx, ny = -nx, -ny
    for scale, off, k in ((0.74, 0.12, 1.0), (0.30, 0.26, 1.22)):
        a2 = (a[0] + nx * w1 * off, a[1] + ny * w1 * off)
        b2 = (b[0] + nx * w2 * off, b[1] + ny * w2 * off)
        taper(surface, shade(color, k), a2, b2,
              max(2, w1 * scale), max(2, w2 * scale))


def shaded_ball(surface, color, c, r):
    """ทรงกลมมีเงา ใช้กับหัว ข้อต่อ ฝ่ามือ"""
    r = max(2, int(r))
    pygame.draw.circle(surface, shade(color, 0.70), ipt(c), r)
    pygame.draw.circle(surface, color,
                       ipt((c[0] - r * 0.14, c[1] - r * 0.14)), max(1, int(r * 0.86)))
    pygame.draw.circle(surface, shade(color, 1.22),
                       ipt((c[0] - r * 0.30, c[1] - r * 0.32)), max(2, int(r * 0.38)))


def shaded_polygon(surface, color, pts):
    """ลำตัวมีมิติ: ชั้นเงา ชั้นสีหลัก และชั้นไฮไลต์"""
    cx = sum(q[0] for q in pts) / len(pts)
    cy = sum(q[1] for q in pts) / len(pts)
    pygame.draw.polygon(surface, shade(color, 0.70), [ipt(q) for q in pts])
    for f, k, dx, dy in ((0.88, 1.0, -3, -2), (0.58, 1.16, -6, -4)):
        poly = [(cx + (q[0] - cx) * f + dx, cy + (q[1] - cy) * f + dy)
                for q in pts]
        pygame.draw.polygon(surface, shade(color, k), [ipt(q) for q in poly])


def floor_shadow(surface, cx, y, w):
    sh = pygame.Surface((int(w), max(4, int(w * 0.22))), pygame.SRCALPHA)
    pygame.draw.ellipse(sh, (0, 0, 0, 55), sh.get_rect())
    surface.blit(sh, (int(cx - w / 2), int(y)))


def draw_hand(surface, wrist, elbow, pinky, index, thumb):
    """มือ 5 นิ้ว จากจุดมือของ MediaPipe Pose"""
    d = unit((wrist[0] - elbow[0], wrist[1] - elbow[1]))
    palm = (wrist[0] + d[0] * 11, wrist[1] + d[1] * 11)

    middle = lerp(index, pinky, 0.33)
    ring = lerp(index, pinky, 0.66)
    fingers = [  # (จุดอ้างอิง, ตัวคูณความยาว, ความหนา)
        (thumb, 1.15, 8),
        (index, 1.4, 6),
        (middle, 1.5, 6),
        (ring, 1.4, 6),
        (pinky, 1.3, 5),
    ]
    for pt, k, w in fingers:
        base = lerp(palm, pt, 0.35)
        tip = (wrist[0] + (pt[0] - wrist[0]) * k,
               wrist[1] + (pt[1] - wrist[1]) * k)
        v = (tip[0] - wrist[0], tip[1] - wrist[1])
        ln = math.hypot(v[0], v[1])
        if ln > 46:  # กันนิ้วยาวผิดปกติ
            tip = (wrist[0] + v[0] / ln * 46, wrist[1] + v[1] / ln * 46)
        # นิ้วงอเล็กน้อยให้ดูเป็นธรรมชาติ
        knuckle = lerp(base, tip, 0.55)
        limb(surface, SKIN, base, knuckle, w)
        limb(surface, SKIN, knuckle, tip, w - 1)
        pygame.draw.circle(surface, (235, 185, 155), ipt(tip), max(2, (w - 1) // 2), 1)
    shaded_ball(surface, SKIN, palm, 11)


def draw_avatar(surface, p, shirt, face=None):
    SHOE = (45, 38, 40)
    SHIRT_DARK = tuple(max(0, c - 28) for c in shirt)
    SKIN_DARK = (235, 185, 155)

    sh_a, sh_b = p[L_SH], p[R_SH]
    hip_a, hip_b = p[L_HIP], p[R_HIP]
    sh_c = mid(sh_a, sh_b)
    hip_c = mid(hip_a, hip_b)
    u = unit((hip_c[0] - sh_c[0], hip_c[1] - sh_c[1]))  # ทิศลงตามลำตัว

    # ---------- ขา (กางเกงขายาว เรียวลง) ----------
    floor_shadow(surface, hip_c[0],
                 max(p[L_AN][1], p[R_AN][1]) + 4,
                 abs(p[L_AN][0] - p[R_AN][0]) + 150)
    taper3d(surface, PANTS, hip_a, p[L_KN], 36, 25)
    taper3d(surface, PANTS, p[L_KN], p[L_AN], 24, 17)
    taper3d(surface, PANTS, hip_b, p[R_KN], 36, 25)
    taper3d(surface, PANTS, p[R_KN], p[R_AN], 24, 17)

    # ---------- รองเท้า ----------
    for ank in (L_AN, R_AN):
        s = 1 if p[ank][0] >= hip_c[0] else -1
        x, y = p[ank]
        pygame.draw.ellipse(surface, SHOE, (int(x - 13 + s * 9), int(y - 4), 32, 15))
        pygame.draw.circle(surface, SHOE, (int(x), int(y)), 9)

    # ---------- สะโพก/กางเกง ----------
    pel = [
        lerp(sh_a, hip_a, 0.8), lerp(sh_b, hip_b, 0.8),
        (hip_b[0] + u[0] * 30 + (hip_b[0] - hip_c[0]) * 0.3,
         hip_b[1] + u[1] * 30),
        (hip_a[0] + u[0] * 30 + (hip_a[0] - hip_c[0]) * 0.3,
         hip_a[1] + u[1] * 30),
    ]
    shaded_polygon(surface, PANTS, pel)

    # ---------- ลำตัว (ไหล่กว้าง เอวคอด สะโพกผาย) ----------
    wa = lerp(sh_a, hip_a, 0.62)
    wb = lerp(sh_b, hip_b, 0.62)
    wc = mid(wa, wb)
    wa = lerp(wa, wc, 0.16)
    wb = lerp(wb, wc, 0.16)
    ha = (hip_a[0] + (hip_a[0] - hip_c[0]) * 0.22, hip_a[1] + u[1] * 6)
    hb = (hip_b[0] + (hip_b[0] - hip_c[0]) * 0.22, hip_b[1] + u[1] * 6)
    sa = (sh_a[0] + (sh_a[0] - sh_c[0]) * 0.06, sh_a[1])
    sb = (sh_b[0] + (sh_b[0] - sh_c[0]) * 0.06, sh_b[1])
    torso = [sa, sb, wb, hb, ha, wa]
    shaded_polygon(surface, shirt, torso)
    shaded_ball(surface, shirt, sa, 13)  # หัวไหล่
    shaded_ball(surface, shirt, sb, 13)
    # ขอบชายเสื้อ + เข็มขัด
    pygame.draw.line(surface, SHIRT_DARK, ipt(ha), ipt(hb), 4)
    pygame.draw.line(surface, (35, 32, 38),
                     ipt((ha[0], ha[1] + u[1] * 7)),
                     ipt((hb[0], hb[1] + u[1] * 7)), 5)

    # ---------- แขน (แขนเสื้อ + แขนเปลือย + มือ 5 นิ้ว) ----------
    for sh, el, wr, tips in (
        (L_SH, L_EL, L_WR, (17, 19, 21)),
        (R_SH, R_EL, R_WR, (18, 20, 22)),
    ):
        el_p = p[el]
        wr_p = p[wr]
        sleeve_end = lerp(p[sh], el_p, 0.85)
        taper3d(surface, SKIN, el_p, wr_p, 17, 12)          # แขนท่อนล่าง
        taper3d(surface, shirt, p[sh], sleeve_end, 24, 20)  # แขนเสื้อ
        shaded_ball(surface, SKIN, el_p, 9)
        draw_hand(surface, wr_p, el_p, p[tips[0]], p[tips[1]], p[tips[2]])

    # ---------- คอ + คอเสื้อ ----------
    head_r = HEAD_R
    hx, hy = p[NOSE]
    if dist((hx, hy), sh_c) > head_r * 2.4:
        hx, hy = sh_c[0], sh_c[1] - head_r * 1.7
    taper3d(surface, SKIN, sh_c, (hx, hy + head_r * 0.6), 20, 17)
    collar = [lerp(sh_a, sh_b, 0.36), lerp(sh_a, sh_b, 0.64),
              (sh_c[0] + u[0] * 24, sh_c[1] + u[1] * 24)]
    pygame.draw.polygon(surface, SKIN, [ipt(q) for q in collar])

    # ---------- หัว ----------
    shaded_ball(surface, HAIR, (hx, hy - 4), head_r + 4)
    if face is not None:
        # ใส่หน้าจริงจากกล้องแทนหน้าการ์ตูน
        surface.blit(face, (int(hx - head_r), int(hy - head_r)))
        pygame.draw.circle(surface, SKIN, (int(hx), int(hy)), head_r, 3)
    else:
        shaded_ball(surface, SKIN, (hx, hy), head_r)
    # ผมหน้าม้า
    pygame.draw.arc(
        surface, HAIR,
        (hx - head_r, hy - head_r, head_r * 2, head_r * 2),
        math.radians(20), math.radians(160), 8)
    # ตา ปาก แก้ม (ใช้เฉพาะตอนไม่มีหน้าจริง)
    if face is None:
        eye_dx = head_r * 0.38
        for sx in (-1, 1):
            pygame.draw.circle(surface, DARK,
                               (int(hx + sx * eye_dx), int(hy - 2)), 4)
            pygame.draw.circle(surface, (255, 160, 160),
                               (int(hx + sx * eye_dx * 1.6), int(hy + 9)), 5)
        pygame.draw.arc(
            surface, DARK,
            (hx - 9, hy + 2, 18, 14),
            math.radians(200), math.radians(340), 2)


FACE_OUT = HEAD_R * 2
FACE_MASK = np.zeros((FACE_OUT, FACE_OUT), np.uint8)
cv2.circle(FACE_MASK, (FACE_OUT // 2, FACE_OUT // 2),
           FACE_OUT // 2 - 1, 255, -1, cv2.LINE_AA)


def make_face(frame, lms, state):
    """ตัดหน้าจริงจากกล้อง ปรับให้ตรง แล้วทำเป็นวงกลมสำหรับใส่ใน Avatar"""
    fh, fw = frame.shape[:2]

    def P(i):
        return (lms[i].x * fw, lms[i].y * fh)

    vis = (lms[0].visibility + lms[2].visibility + lms[5].visibility) / 3
    if vis < 0.5:
        return None, state

    e1, e2 = P(2), P(5)
    if e1[0] > e2[0]:
        e1, e2 = e2, e1  # e1 = ตาซ้ายของภาพ
    eye_mid = mid(e1, e2)
    mouth_mid = mid(P(9), P(10))

    cx = (eye_mid[0] + mouth_mid[0]) / 2
    cy = (eye_mid[1] + mouth_mid[1]) / 2
    eye_d = dist(e1, e2)
    size = max(eye_d * 3.2, 40.0)
    if lms[7].visibility > 0.5 and lms[8].visibility > 0.5:
        size = max(size, dist(P(7), P(8)) * 1.3)
    cy -= size * 0.05
    angle = math.degrees(math.atan2(e2[1] - e1[1], e2[0] - e1[0]))

    new = (cx, cy, size, angle)
    if state is None:
        state = new
    else:
        state = tuple(o * 0.5 + n * 0.5 for o, n in zip(state, new))
    cx, cy, size, angle = state

    M = cv2.getRotationMatrix2D((cx, cy), angle, FACE_OUT / size)
    M[0, 2] += FACE_OUT / 2 - cx
    M[1, 2] += FACE_OUT / 2 - cy
    crop = cv2.warpAffine(frame, M, (FACE_OUT, FACE_OUT),
                          flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = FACE_MASK
    surf = pygame.image.frombuffer(rgba.tobytes(), (FACE_OUT, FACE_OUT), "RGBA")
    return surf, state


def frame_to_surface(frame_bgr, size):
    small = cv2.resize(frame_bgr, size)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    return pygame.image.frombuffer(rgb.tobytes(), size, "RGB")


# ==========================================
# 5. POSE BATTLE (ทำท่าตามภาพ แล้วแข่งกัน)
# ==========================================

import random
import time

ROUNDS = 6          # จำนวนรอบต่อเกม
PREP_TIME = 3.5     # เวลาเตรียมตัว (วินาที)
MATCH_TIME = 5.0    # เวลาทำท่า (วินาที)
RESULT_TIME = 3.5   # เวลาโชว์ผลแต่ละรอบ

big_font = pygame.font.SysFont("arial", 56, bold=True)
mid_font = pygame.font.SysFont("arial", 28, bold=True)
thai_font = pygame.font.SysFont("leelawadeeui,tahoma,arial", 20, bold=True)
thai_small = pygame.font.SysFont("leelawadeeui,tahoma,arial", 16)

GOLD = (255, 196, 64)
GOLD_DARK = (150, 100, 30)
GREEN = (80, 190, 110)
ORANGE = (245, 170, 70)
RED = (230, 100, 100)

# มุมของแต่ละท่อน ตามพิกัดหน้าจอ: 0 = ขวา, 90 = ลง, 180 = ซ้าย, -90 = ขึ้น
# sl = ฝั่งซ้ายของจอ, sr = ฝั่งขวาของจอ
# u = ต้นแขน, f = ท่อนแขนล่าง, t = ต้นขา, s = หน้าแข้ง
POSES = [
    dict(name="HANDS UP", th="ยกมือขึ้นสองข้าง",
         slu=-112, slf=-105, sru=-68, srf=-75, slt=98, sls=95, srt=82, srs=85),
    dict(name="T-POSE", th="กางแขนสองข้างเป็นตัว T",
         slu=180, slf=180, sru=0, srf=0, slt=98, sls=95, srt=82, srs=85),
    dict(name="LEFT ARM UP", th="ยกแขนฝั่งซ้ายของภาพขึ้น",
         slu=-100, slf=-95, sru=78, srf=82, slt=98, sls=95, srt=82, srs=85),
    dict(name="RIGHT ARM UP", th="ยกแขนฝั่งขวาของภาพขึ้น",
         slu=102, slf=98, sru=-80, srf=-85, slt=98, sls=95, srt=82, srs=85),
    dict(name="STAR JUMP", th="กางแขนกางขาเป็นดาว",
         slu=-140, slf=-140, sru=-40, srf=-40, slt=120, sls=115, srt=60, srs=65),
    dict(name="HANDS ON HIPS", th="เอามือเท้าเอว",
         slu=125, slf=55, sru=55, srf=125, slt=98, sls=95, srt=82, srs=85),
    dict(name="WARRIOR", th="กางแขน ย่อเข่าข้างหนึ่ง",
         slu=180, slf=180, sru=0, srf=0, slt=135, sls=95, srt=62, srs=62),
    dict(name="VICTORY", th="ชูแขนข้างหนึ่ง กางอีกข้าง",
         slu=-130, slf=-130, sru=0, srf=0, slt=98, sls=95, srt=82, srs=85),
]


def seg_angle(a, b):
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))


def ang_diff(a, b):
    return abs((a - b + 180) % 360 - 180)


def similarity(p, spec):
    """เทียบท่าของผู้เล่นกับท่าเป้าหมาย คืนค่า 0-100"""
    if p[L_SH][0] <= p[R_SH][0]:
        left = (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN)
        right = (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN)
    else:
        left = (R_SH, R_EL, R_WR, R_HIP, R_KN, R_AN)
        right = (L_SH, L_EL, L_WR, L_HIP, L_KN, L_AN)

    checks = []  # (จุดเริ่ม, จุดปลาย, มุมเป้าหมาย, น้ำหนัก)
    for side, key in ((left, "sl"), (right, "sr")):
        sh, el, wr, hip, kn, an = side
        checks.append((p[sh], p[el], spec[key + "u"], 1.5))
        checks.append((p[el], p[wr], spec[key + "f"], 1.5))
        checks.append((p[hip], p[kn], spec[key + "t"], 1.0))
        checks.append((p[kn], p[an], spec[key + "s"], 1.0))

    total = 0.0
    weight = 0.0
    for a, b, target, w in checks:
        diff = ang_diff(seg_angle(a, b), target)
        total += max(0.0, 1.0 - diff / 45.0) * w
        weight += w
    raw = total / weight
    return 100.0 * (raw ** 1.5)  # ยกกำลัง: ยืนเฉยๆ ไม่ควรได้คะแนนสูง


def build_target(spec, cx, cy, sc):
    """สร้างจุดร่างกายของท่าเป้าหมาย (cx, cy = กลางสะโพก)"""
    torso, hw, hh = 120 * sc, 48 * sc, 30 * sc
    ua, fa, th, sh = 70 * sc, 62 * sc, 100 * sc, 100 * sc

    def adv(pt, ang, ln):
        r = math.radians(ang)
        return (pt[0] + math.cos(r) * ln, pt[1] + math.sin(r) * ln)

    t = {
        "shl": (cx - hw, cy - torso), "shr": (cx + hw, cy - torso),
        "hpl": (cx - hh, cy), "hpr": (cx + hh, cy),
    }
    t["ell"] = adv(t["shl"], spec["slu"], ua)
    t["wrl"] = adv(t["ell"], spec["slf"], fa)
    t["elr"] = adv(t["shr"], spec["sru"], ua)
    t["wrr"] = adv(t["elr"], spec["srf"], fa)
    t["knl"] = adv(t["hpl"], spec["slt"], th)
    t["anl"] = adv(t["knl"], spec["sls"], sh)
    t["knr"] = adv(t["hpr"], spec["srt"], th)
    t["anr"] = adv(t["knr"], spec["srs"], sh)
    t["head"] = (cx, cy - torso - 20 * sc * 1.3)
    t["head_r"] = 26 * sc
    return t


def draw_target(surface, spec, cx, cy, sc=0.5):
    """ภาพท่าเป้าหมาย: หุ่นคน 3 มิติ (ใส่เงา ไฮไลต์ และเงาพื้น)"""
    t = build_target(spec, cx, cy, sc)
    k = sc * 1.1  # ตัวคูณความหนา
    shirt = (110, 150, 225)
    pants = (70, 75, 105)

    floor_shadow(surface, cx, max(t["anl"][1], t["anr"][1]) + 2,
                 abs(t["anl"][0] - t["anr"][0]) + 90 * sc * 2)

    # ขา + รองเท้า
    taper3d(surface, pants, t["hpl"], t["knl"], 36 * k, 25 * k)
    taper3d(surface, pants, t["knl"], t["anl"], 24 * k, 17 * k)
    taper3d(surface, pants, t["hpr"], t["knr"], 36 * k, 25 * k)
    taper3d(surface, pants, t["knr"], t["anr"], 24 * k, 17 * k)
    for key in ("anl", "anr"):
        shaded_ball(surface, (60, 52, 56), t[key], 9 * k)

    # สะโพก + ลำตัว
    pel = [t["shl"], t["shr"], (t["hpr"][0] + 4 * k, t["hpr"][1] + 22 * k),
           (t["hpl"][0] - 4 * k, t["hpl"][1] + 22 * k)]
    shaded_polygon(surface, pants, pel)
    torso = [(t["shl"][0] - 3 * k, t["shl"][1]), (t["shr"][0] + 3 * k, t["shr"][1]),
             (t["hpr"][0] + 4 * k, t["hpr"][1]), (t["hpl"][0] - 4 * k, t["hpl"][1])]
    shaded_polygon(surface, shirt, torso)
    shaded_ball(surface, shirt, t["shl"], 13 * k)
    shaded_ball(surface, shirt, t["shr"], 13 * k)

    # แขน + มือ
    for sh, el, wr in (("shl", "ell", "wrl"), ("shr", "elr", "wrr")):
        taper3d(surface, SKIN, t[el], t[wr], 17 * k, 12 * k)
        taper3d(surface, shirt, t[sh], lerp(t[sh], t[el], 0.85), 24 * k, 20 * k)
        shaded_ball(surface, SKIN, t[el], 9 * k)
        shaded_ball(surface, SKIN, t[wr], 10 * k)

    # คอ + หัว + ผม + หน้า
    neck = mid(t["shl"], t["shr"])
    hx, hy = t["head"]
    taper3d(surface, SKIN, neck, (hx, hy + 8 * k), 20 * k, 17 * k)
    hr = t["head_r"] * 1.25
    shaded_ball(surface, HAIR, (hx, hy - 2), hr + 2)
    shaded_ball(surface, SKIN, (hx, hy + 1), hr)
    pygame.draw.arc(surface, HAIR, (hx - hr, hy - hr, hr * 2, hr * 2),
                    math.radians(20), math.radians(160), 5)
    pygame.draw.circle(surface, DARK, (int(hx - hr * 0.38), int(hy)), 2)
    pygame.draw.circle(surface, DARK, (int(hx + hr * 0.38), int(hy)), 2)
    pygame.draw.arc(surface, DARK, (hx - 5, hy + 3, 10, 7),
                    math.radians(200), math.radians(340), 2)


def new_game():
    return dict(phase="idle", t0=0.0, round=0, order=[],
                total=[0.0, 0.0], best=[0.0, 0.0], sim=[0.0, 0.0],
                last=[0.0, 0.0])


def begin_prep(g, now):
    g["phase"] = "prep"
    g["t0"] = now
    g["best"] = [0.0, 0.0]


def start_game(g, now):
    g["order"] = random.sample(range(len(POSES)), ROUNDS)
    g["round"] = 0
    g["total"] = [0.0, 0.0]
    begin_prep(g, now)


def current_spec(g):
    return POSES[g["order"][g["round"]]]


def update_game(g, poses, active, now):
    ph = g["phase"]
    if ph in ("prep", "match"):
        spec = current_spec(g)
        for i in range(2):
            s = similarity(poses[i], spec) if active[i] else 0.0
            g["sim"][i] = g["sim"][i] * 0.6 + s * 0.4
        elapsed = now - g["t0"]
        if ph == "prep" and elapsed >= PREP_TIME:
            g["phase"] = "match"
            g["t0"] = now
            g["best"] = [0.0, 0.0]
        elif ph == "match":
            for i in range(2):
                if active[i]:
                    g["best"][i] = max(g["best"][i], g["sim"][i])
            if elapsed >= MATCH_TIME:
                g["last"] = list(g["best"])
                for i in range(2):
                    g["total"][i] += g["best"][i]
                g["phase"] = "result"
                g["t0"] = now
    elif ph == "result":
        if now - g["t0"] >= RESULT_TIME:
            g["round"] += 1
            if g["round"] >= ROUNDS:
                g["phase"] = "final"
                g["t0"] = now
            else:
                begin_prep(g, now)


def text_center(surface, font, text, color, cx, y):
    img = font.render(text, True, color)
    surface.blit(img, (cx - img.get_width() // 2, y))


def draw_game_ui(surface, g, active, now):
    ph = g["phase"]
    cx = WIDTH // 2
    card = pygame.Rect(cx - 115, 58, 230, 385)
    pygame.draw.rect(surface, WHITE, card, border_radius=20)
    pygame.draw.rect(surface, GOLD, card, 4, border_radius=20)

    if ph == "idle":
        text_center(surface, mid_font, "POSE BATTLE", DARK, cx, card.y + 90)
        text_center(surface, thai_font, "ทำท่าตามภาพ", DARK, cx, card.y + 140)
        text_center(surface, thai_font, "ใครคะแนนสูงกว่าชนะ!", DARK, cx, card.y + 170)
        text_center(surface, mid_font, "PRESS SPACE", (60, 150, 80), cx, card.y + 260)
        text_center(surface, thai_small, "ยืนให้เห็นตัวเต็ม คนละฝั่งจอ", (120, 110, 105), cx, card.y + 310)
    elif ph == "final":
        text_center(surface, mid_font, "FINAL", DARK, cx, card.y + 20)
        for i in range(2):
            text_center(surface, mid_font, f"P{i + 1}: {int(g['total'][i])}",
                        DARK, cx, card.y + 90 + i * 50)
        text_center(surface, thai_small, "กด SPACE เล่นอีกครั้ง", (120, 110, 105), cx, card.y + 330)
    else:
        spec = current_spec(g)
        text_center(surface, font, f"ROUND {g['round'] + 1}/{ROUNDS}", DARK, cx, card.y + 8)
        draw_target(surface, spec, cx, card.y + 195, 0.5)
        text_center(surface, mid_font, spec["name"], DARK, cx, card.y + 292)
        text_center(surface, thai_font, spec["th"], DARK, cx, card.y + 326)
        pill = pygame.Rect(card.x + 25, card.y + 352, card.w - 50, 26)
        elapsed = now - g["t0"]
        if ph == "prep":
            left = max(0, math.ceil(PREP_TIME - elapsed))
            label, color = f"GET READY  {left}", ORANGE
        elif ph == "match":
            left = max(0.0, MATCH_TIME - elapsed)
            label, color = f"GO!  {left:.1f}s", GREEN
        else:
            label, color = "RESULT", RED
        pygame.draw.rect(surface, color, pill, border_radius=13)
        text_center(surface, small_font, label, WHITE, cx, pill.y + 4)

    # คะแนนและแถบความเหมือน ใต้ Avatar แต่ละฝั่ง
    for i in range(2):
        panel = pygame.Rect(i * WIDTH // 2 + 10, 60, WIDTH // 2 - 20, HEIGHT - 80)
        surface.blit(font.render(f"SCORE  {int(g['total'][i])}", True, DARK),
                     (panel.x + 20, panel.y + 62))

        if ph in ("prep", "match"):
            sim = g["sim"][i] if active[i] else 0.0
            bar = pygame.Rect(panel.x + 40, 652, panel.w - 80, 18)
            pygame.draw.rect(surface, (225, 215, 205), bar, border_radius=9)
            fill = bar.copy()
            fill.w = int(bar.w * max(0.0, min(1.0, sim / 100)))
            col = GREEN if sim >= 75 else ORANGE if sim >= 45 else RED
            if fill.w > 0:
                pygame.draw.rect(surface, col, fill, border_radius=9)
            msg = f"MATCH {int(sim)}%"
            if ph == "match":
                msg += f"   BEST {int(g['best'][i])}"
            text_center(surface, small_font, msg, DARK, panel.centerx, 631)
        elif ph == "result":
            a, b = g["last"]
            win = (i == 0 and a > b + 1) or (i == 1 and b > a + 1)
            draw = abs(a - b) <= 1
            txt = f"+{int(g['last'][i])}"
            text_center(surface, mid_font, txt, DARK, panel.centerx - 60, 640)
            if draw:
                text_center(surface, mid_font, "DRAW", ORANGE, panel.centerx + 50, 640)
            elif win:
                text_center(surface, mid_font, "WINNER!", GREEN, panel.centerx + 50, 640)

    if ph == "final":
        a, b = g["total"]
        if abs(a - b) < 1:
            headline = "DRAW!"
        else:
            headline = "PLAYER 1 WINS!" if a > b else "PLAYER 2 WINS!"
        banner = pygame.Rect(cx - 270, 250, 540, 170)
        pygame.draw.rect(surface, (255, 255, 255), banner, border_radius=24)
        pygame.draw.rect(surface, GOLD, banner, 5, border_radius=24)
        text_center(surface, big_font, headline, DARK, cx, banner.y + 18)
        text_center(surface, mid_font, f"P1  {int(a)}   vs   P2  {int(b)}",
                    DARK, cx, banner.y + 92)
        text_center(surface, small_font, "PRESS SPACE TO PLAY AGAIN",
                    (60, 150, 80), cx, banner.y + 135)


# ==========================================
# 6. MAIN
# ==========================================


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("เปิดกล้องไม่ได้")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    centers = [(WIDTH * 0.25, 400), (WIDTH * 0.75, 400)]
    current = [default_pose(*centers[0]), default_pose(*centers[1])]
    active = [False, False]
    faces = [None, None]
    face_state = [None, None]
    game = new_game()

    with PoseLandmarker.create_from_options(options) as landmarker:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE and game["phase"] in ("idle", "final"):
                        start_game(game, time.time())

            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.flip(frame, 1)  # กลับซ้ายขวาแบบกระจก
            fh, fw = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            people = list(result.pose_landmarks or [])
            people.sort(key=person_center_x)  # เรียงจากซ้ายไปขวา
            people = people[:2]

            slots = [None, None]
            if len(people) == 2:
                slots = [people[0], people[1]]
            elif len(people) == 1:
                idx = 0 if person_center_x(people[0]) < 0.5 else 1
                slots[idx] = people[0]

            for i in range(2):
                cx, cy = centers[i]
                if slots[i] is not None:
                    target = landmarks_to_avatar(slots[i], fw, fh, cx, cy)
                    active[i] = True
                    faces[i], face_state[i] = make_face(
                        frame, slots[i], face_state[i])
                else:
                    faces[i] = None
                    face_state[i] = None
                    target = default_pose(cx, cy)
                    active[i] = False
                current[i] = smooth(current[i], target, 0.5)

            now = time.time()
            update_game(game, current, active, now)

            # ---------- วาด ----------
            screen.fill(BACKGROUND)
            for i in range(2):
                panel = pygame.Rect(i * WIDTH // 2 + 10, 60,
                                    WIDTH // 2 - 20, HEIGHT - 80)
                pygame.draw.rect(screen, PANEL_COLORS[i], panel,
                                 border_radius=24)
                draw_avatar(screen, current[i], SHIRT_COLORS[i], faces[i])

                label = f"AVATAR {i + 1}"
                status = "TRACKING" if active[i] else "WAITING..."
                screen.blit(font.render(label, True, DARK),
                            (panel.x + 20, panel.y + 12))
                screen.blit(small_font.render(status, True,
                                              (60, 150, 80) if active[i]
                                              else (150, 150, 150)),
                            (panel.x + 20, panel.y + 40))

            title = title_font.render("AI AVATAR DANCE WORKOUT", True, DARK)
            screen.blit(title, (WIDTH // 2 - title.get_width() // 2, 12))

            draw_game_ui(screen, game, active, now)

            # ภาพกล้องย่อ
            cam = frame_to_surface(frame, (240, 180))
            cam_pos = (WIDTH // 2 - 120, HEIGHT - 190)
            screen.blit(cam, cam_pos)
            pygame.draw.rect(screen, WHITE, (*cam_pos, 240, 180), 3)

            count = sum(active)
            txt = font.render(f"PEOPLE DETECTED: {count}/2", True, DARK)
            screen.blit(txt, (WIDTH // 2 - txt.get_width() // 2, HEIGHT - 28))

            pygame.display.flip()
            clock.tick(FPS)

    cap.release()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()