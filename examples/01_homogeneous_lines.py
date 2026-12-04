"""Example 1: points and lines in homogeneous coordinates (Lecture 2).

Run from the repo folder:   python examples/01_homogeneous_lines.py

It solves the lecture's question "Find the line through (5, 25) and (20, 10)"
and shows that parallel lines meet at a point at infinity.
"""
from _setup import RESULTS  # noqa: F401  (also makes `cvgeom` importable)

import numpy as np
from cvgeom import homogeneous as hg

# --- 1. The line through two points is a cross product -----------------------
p1, p2 = (5, 25), (20, 10)
line = hg.line_through(p1, p2)
print("Line through", p1, "and", p2, "as (a, b, c):", line)
a, b, c = line / -line[1]          # rescale so that b = -1, i.e.  y = a*x + c
print(f"  which is the line  y = {a:.0f} * x + {c:.0f}")

# Check: both points satisfy a*x + b*y + c = 0
for p in (p1, p2):
    print("  check", p, "->", np.dot(line, hg.to_homogeneous(p)))

# --- 2. Two lines meet where their cross product says ------------------------
other = hg.line_through((0, 0), (30, 30))          # the line y = x
meet = hg.intersect(line, other)
print("\nIntersection with y = x:", hg.from_homogeneous(meet))

# --- 3. Parallel lines meet "at infinity" (w = 0) ----------------------------
l1 = hg.line_through((0, 0), (1, 1))
l2 = hg.line_through((0, 5), (1, 6))                # also slope 1, shifted up
inf_point = hg.intersect(l1, l2)
print("\nParallel lines meet at", inf_point, "<- last number is 0: a point at infinity")
print("Its first two numbers give the shared direction of the lines.")

# --- 4. Normalized (n^, d) form: unit normal and distance to origin ----------
n = hg.normalize_line(line)
print("\nNormalized line:", n.round(3), " distance from origin =", round(abs(n[2]), 3))
