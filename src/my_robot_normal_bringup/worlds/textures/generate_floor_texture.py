#!/usr/bin/env python3
"""
Genera una textura de suelo de alta frecuencia para odometría visual (flujo óptico)
y la aplica a las baldosas del mundo warehouse_world.sdf como albedo_map PBR.

Uso:
  python3 generate_floor_texture.py            # genera PNG y parchea el SDF
  python3 generate_floor_texture.py --no-patch # solo genera el PNG
"""
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PNG_NAME = 'floor_speckle.png'
PNG_PATH = os.path.join(HERE, PNG_NAME)
WORLD_PATH = os.path.join(os.path.dirname(HERE), 'warehouse_world.sdf')
TEXTURE_URI = f'model://my_robot_normal_bringup/worlds/textures/{PNG_NAME}'


def generate_texture(size=1024, seed=7):
    """Ruido multiescala tipo concreto + motas oscuras: esquinas aisladas, sin problema de apertura."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), np.float32)
    # Escalas en texels (0.96 m / 1024 px ~ 0.94 mm por texel): ~3 mm, ~8 mm, ~2 cm, ~5 cm
    for sigma, weight in [(1.5, 0.35), (4.0, 0.30), (10.0, 0.25), (24.0, 0.20)]:
        layer = cv2.GaussianBlur(rng.standard_normal((size, size)).astype(np.float32), (0, 0), sigma)
        layer /= (layer.std() + 1e-9)
        img += weight * layer
    img = (img - img.min()) / (img.max() - img.min())
    img = 0.30 + 0.70 * img  # contraste alto pero sin saturar

    # Motas oscuras y claras (piedras/manchas) para esquinas fuertes a todas las distancias
    for _ in range(2500):
        x, y = rng.integers(0, size, 2)
        r = int(rng.integers(2, 9))
        val = float(rng.choice([0.08, 0.15, 0.95]))
        cv2.circle(img, (int(x), int(y)), r, val, -1, lineType=cv2.LINE_AA)

    img8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)


def patch_world():
    with open(WORLD_PATH, 'r') as f:
        sdf = f.read()

    pattern = re.compile(
        r'(<visual name="tile_[^"]+">.*?<material>)(<ambient>[^<]*</ambient><diffuse>[^<]*</diffuse>)(</material>)',
        re.DOTALL)
    pbr = (f'<pbr><metal><albedo_map>{TEXTURE_URI}</albedo_map>'
           f'<roughness>0.9</roughness><metalness>0.0</metalness></metal></pbr>')

    def repl(m):
        return m.group(1) + m.group(2) + pbr + m.group(3)

    if TEXTURE_URI in sdf:
        print('El SDF ya contiene la textura; no se modifica.')
        return
    new_sdf, n = pattern.subn(repl, sdf)
    with open(WORLD_PATH, 'w') as f:
        f.write(new_sdf)
    print(f'Baldosas parcheadas con albedo_map: {n}')


if __name__ == '__main__':
    tex = generate_texture()
    cv2.imwrite(PNG_PATH, tex)
    print(f'Textura generada: {PNG_PATH}')
    if '--no-patch' not in sys.argv:
        patch_world()
