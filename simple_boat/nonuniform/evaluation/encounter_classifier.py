"""Observable COLREGs shaping proxy, not legal compliance certification.

World axes are Cartesian, heading CCW (starboard is negative). Inputs contain
only current ownship state and current target (x,y,vx,vy), with stable track IDs.
No commands, truth trajectory, target acceleration or future samples are used.
CPA uses constant CURRENT velocity: t=-r.dot(v)/|v|², d=|r+t*v|.
Enter at range<=40 m, 0<t<=12 s, d<4 m; keep the original role/heading/speed
until 3 consecutive receding, missing, or range>50 m samples. Target course
change >=30deg for5 samples triggers reclassification and fresh references.
Heading sectors:
head-on both bearings <=15 deg and courses reciprocal within20 deg;
overtaking ownship abaft target beam by112.5 deg, faster by0.1 m/s;
otherwise starboard bearing (-112.5,0) gives way, port (0,112.5) stands on.
Stationary targets (<0.1m/s) are handled by original collision reward only.

g=clip((4-d)/4)*clip((12-t)/10), zero unless closing inside40m and horizon.
Safe predicted clearance d>=3m zeros all give-way penalties. Otherwise head-on
c=1-clip(starboard course change/15deg); crossing give-way c=1-max(turn credit,
clip(speed reduction/(0.3*initial speed))). Projected crossing ahead of target
within 3m restores c to >=clip(1-|crossing separation|/3). Overtaking c=1 while
CPA remains unsafe (either passing side accepted). Stand-on c is max of
absolute heading change/15deg and speed change/(0.3*initial speed), clipped.
Motion is measured against frozen encounter reference; no yaw-command penalty.
Emergency actual overlap range<1.6m or (0<t<2s and d<2.5m) exempts all duties;
simultaneous active give-way duty with g>=0.2 exempts stand-on duty only.
Exemptions are separate from effective samples; violation means g*c>0.05.
Episode counts include first violation per encounter. C=max(g*c) stays [0,1]
for any target density. Environment reward is original minus weight*C (3).
"""

import math
from dataclasses import dataclass
from typing import Mapping

import numpy as np

ROLES = ("head_on", "crossing_give_way", "crossing_stand_on", "overtaking")


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def clip(value):
    return float(np.clip(value, 0.0, 1.0))


@dataclass(frozen=True)
class Ownship:
    x: float
    y: float
    heading: float
    vx: float
    vy: float

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)


@dataclass
class Encounter:
    role: str
    heading: float
    speed: float
    target_course: float
    release_samples: int = 0
    violated: bool = False
    maneuver_samples: int = 0


class ColregsEngine:
    """Stateful encounter audit; call once per observed sample, reset per episode."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.encounters = {}
        self.counts = {
            role: dict(
                encounters=0,
                violated_encounters=0,
                effective_samples=0,
                violations=0,
                emergency_exemptions=0,
                conflict_exemptions=0,
            )
            for role in ROLES
        }

    @staticmethod
    def _geometry(own, target):
        r = np.asarray(target[:2]) - [own.x, own.y]
        v = np.asarray(target[2:4]) - [own.vx, own.vy]
        vv = float(v @ v)
        t = -float(r @ v) / vv if vv > 1e-8 else math.inf
        distance = float(np.linalg.norm(r))
        d = float(np.linalg.norm(r + t * v)) if math.isfinite(t) else distance
        g = (
            clip((4.0 - d) / 4.0) * clip((12.0 - t) / 10.0)
            if 0 < t <= 12 and distance <= 40
            else 0.0
        )
        return r, t, d, distance, g

    @staticmethod
    def _classify(own, target, r):
        speed = math.hypot(target[2], target[3])
        if speed < 0.1:
            return None
        course = math.atan2(target[3], target[2])
        bearing = wrap(math.atan2(r[1], r[0]) - own.heading)
        target_bearing = wrap(math.atan2(-r[1], -r[0]) - course)
        if (
            abs(bearing) <= math.radians(15)
            and abs(target_bearing) <= math.radians(15)
            and abs(abs(wrap(course - own.heading)) - math.pi) <= math.radians(20)
        ):
            return "head_on"
        if abs(target_bearing) > math.radians(112.5) and own.speed > speed + 0.1:
            return "overtaking"
        if -math.radians(112.5) < bearing < 0:
            return "crossing_give_way"
        if 0 <= bearing < math.radians(112.5):
            return "crossing_stand_on"
        return None

    @staticmethod
    def _penalty(own, target, encounter, d):
        heading_change = wrap(own.heading - encounter.heading)
        turn = clip(-heading_change / math.radians(15))
        speed_scale = max(0.3 * encounter.speed, 0.15)
        if encounter.role == "crossing_stand_on":
            return max(
                clip(abs(heading_change) / math.radians(15)),
                clip(abs(own.speed - encounter.speed) / speed_scale),
            )
        if d >= 3.0:
            return 0.0
        if encounter.role == "head_on":
            return 1.0 - turn
        if encounter.role == "overtaking":
            return 1.0
        slow = clip((encounter.speed - own.speed) / speed_scale)
        c = 1.0 - max(turn, slow)
        # Intersection of present velocity rays, measured in seconds. At the
        # instant ownship crosses target's track, positive longitudinal gap
        # means crossing ahead. Parallel paths cannot have a track crossing.
        a = np.column_stack(([own.vx, own.vy], -np.asarray(target[2:4])))
        if abs(float(np.linalg.det(a))) > 1e-6:
            to, tt = np.linalg.solve(a, np.asarray(target[:2]) - [own.x, own.y])
            if 0 < to <= 12 and tt > to:
                separation = (tt - to) * math.hypot(target[2], target[3])
                c = max(c, clip(1.0 - separation / 3.0))
        return c

    def update(self, own: Ownship, targets: Mapping[int, tuple]):
        if not all(
            math.isfinite(v) for v in (own.x, own.y, own.heading, own.vx, own.vy)
        ):
            raise ValueError("Ownship state must be finite")
        clean = {}
        for key, value in targets.items():
            arr = np.asarray(value, dtype=float)
            if arr.shape != (4,) or not np.all(np.isfinite(arr)):
                raise ValueError("Targets must be finite (x,y,vx,vy) current samples")
            clean[key] = arr
        events, geometry = [], {}
        for key, target in clean.items():
            geometry[key] = self._geometry(own, target)
            r, t, d, distance, g = geometry[key]
            if key not in self.encounters and g > 0:
                role = self._classify(own, target, r)
                if role:
                    self.encounters[key] = Encounter(
                        role, own.heading, own.speed, math.atan2(target[3], target[2])
                    )
                    self.counts[role]["encounters"] += 1
                    events.append(dict(target_id=key, role=role, event="started"))
        for key, encounter in list(self.encounters.items()):
            geo = geometry.get(key)
            if geo is not None:
                target = clean[key]
                course = math.atan2(target[3], target[2])
                maneuver = math.hypot(target[2], target[3]) >= 0.1 and abs(
                    wrap(course - encounter.target_course)
                ) >= math.radians(30)
                encounter.maneuver_samples = (
                    encounter.maneuver_samples + 1 if maneuver else 0
                )
                if encounter.maneuver_samples >= 5:
                    role = self._classify(own, target, geo[0]) if geo[4] > 0 else None
                    events.append(
                        dict(
                            target_id=key,
                            role=encounter.role,
                            event="ended",
                            reason="target_maneuver",
                        )
                    )
                    if role is None:
                        del self.encounters[key]
                        continue
                    events.append(
                        dict(
                            target_id=key,
                            role=role,
                            previous_role=encounter.role,
                            event="reclassified",
                        )
                    )
                    self.counts[role]["encounters"] += 1
                    encounter = Encounter(role, own.heading, own.speed, course)
                    self.encounters[key] = encounter
            clear = geo is None or geo[1] <= 0 or geo[3] > 50
            encounter.release_samples = encounter.release_samples + 1 if clear else 0
            if encounter.release_samples >= 3:
                events.append(dict(target_id=key, role=encounter.role, event="ended"))
                del self.encounters[key]
        emergency = any(
            distance < 1.6 or (0 < t < 2 and d < 2.5)
            for _, t, d, distance, _ in geometry.values()
        )
        give_way = any(
            e.role != "crossing_stand_on" and geometry[k][4] >= 0.2
            for k, e in self.encounters.items()
            if k in geometry
        )
        samples, cost = {}, 0.0
        for key, encounter in self.encounters.items():
            if key not in geometry:
                continue
            _, t, d, distance, g = geometry[key]
            c = self._penalty(own, clean[key], encounter, d)
            exempt = (
                "emergency"
                if emergency
                else "conflict"
                if give_way and encounter.role == "crossing_stand_on"
                else None
            )
            effective = g > 0 and exempt is None
            violation = effective and g * c > 0.05
            counts = self.counts[encounter.role]
            if g > 0:
                if exempt:
                    counts[exempt + "_exemptions"] += 1
                else:
                    counts["effective_samples"] += 1
                    counts["violations"] += int(violation)
                    if violation and not encounter.violated:
                        encounter.violated = True
                        counts["violated_encounters"] += 1
                        events.append(
                            dict(
                                target_id=key,
                                role=encounter.role,
                                event="first_violation",
                            )
                        )
            contribution = g * c if effective else 0.0
            cost = max(cost, contribution)
            samples[key] = dict(
                role=encounter.role,
                gate=g,
                penalty=c,
                cost=contribution,
                tcpa=t,
                dcpa=d,
                distance=distance,
                exempt=exempt,
                effective=effective,
                violation=violation,
            )
        metrics = {
            role: {
                **count,
                "violation_rate": count["violations"] / count["effective_samples"]
                if count["effective_samples"]
                else None,
            }
            for role, count in self.counts.items()
        }
        return dict(cost=clip(cost), samples=samples, events=events, metrics=metrics)
