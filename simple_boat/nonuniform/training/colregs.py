"""Estimated-state COLREGs shaping. World axes are x-east/y-north; starboard is clockwise.

Target-time samples and distinct encounters are counted separately. This is a
navigation heuristic, not a legal compliance classifier. No action commands or
truth enter it.
"""
from dataclasses import dataclass
import math
import numpy as np

KINDS = ('head_on', 'give_way', 'stand_on', 'overtaking', 'being_overtaken')


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


@dataclass(frozen=True)
class ColregsConfig:
    safe_distance: float = 3.0
    horizon: float = 15.0
    emergency_distance: float = 1.6
    emergency_tcpa: float = 1.0
    confirmation_steps: int = 3
    release_steps: int = 5
    response_time: float = 1.0
    course_change: float = math.radians(15)
    hold_course_tolerance: float = math.radians(10)
    speed_reduction: float = .2
    stationary_speed: float = .05
    reclassification_angle: float = math.radians(35)

    def __post_init__(self):
        for key, value in vars(self).items():
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'{key} must be finite and nonnegative')
        for key in ('safe_distance','horizon','course_change','speed_reduction','confirmation_steps','release_steps'):
            if getattr(self,key) <= 0:
                raise ValueError(f'{key} must be positive')
        for key in ('confirmation_steps','release_steps'):
            if not isinstance(getattr(self,key),int) or isinstance(getattr(self,key),bool):
                raise ValueError(f'{key} must be an integer')
        if self.emergency_distance >= self.safe_distance:
            raise ValueError('emergency_distance must be smaller than safe_distance')


class EncounterReward:
    def __init__(self, config=None):
        self.config = config or ColregsConfig()
        self.reset()

    def reset(self):
        self.states = {}
        self.counts = {k:[0,0] for k in KINDS}
        self.events = {k:dict(encounter_count=0, eligible_encounter_count=0, violated_encounter_count=0, emergency_event_count=0, conflict_event_count=0) for k in KINDS}

    def update(self, own, targets, dt):
        cfg = self.config
        own = np.asarray(own, dtype=float)
        if own.shape != (5,) or not np.isfinite(own).all() or not math.isfinite(dt) or dt <= 0:
            raise ValueError('own must be finite [x,y,heading,u,v], dt positive')
        h = own[2]
        rot = np.array([[math.cos(h),-math.sin(h)],[math.sin(h),math.cos(h)]])
        vel = rot @ own[3:5]
        speed = np.linalg.norm(vel)
        course = math.atan2(vel[1],vel[0]) if speed > cfg.stationary_speed else h
        records = []
        for key in list(self.states):
            if key not in targets:
                del self.states[key]
        for key, value in targets.items():
            target = np.asarray(value, dtype=float)
            if target.shape != (4,) or not np.isfinite(target).all():
                raise ValueError('targets must contain finite [x,y,vx,vy]')
            tv = target[2:]
            ts = np.linalg.norm(tv)
            if ts <= cfg.stationary_speed:
                self.states.pop(key,None)
                continue
            p = target[:2]-own[:2]
            rv = tv-vel
            vv = float(rv@rv)
            tcpa = -float(p@rv)/vv if vv > 1e-9 else -1.
            dcpa = float(np.linalg.norm(p+max(0,tcpa)*rv))
            distance = float(np.linalg.norm(p))
            risk = max(0.,1-dcpa/cfg.safe_distance)*max(0.,1-tcpa/cfg.horizon) if 0 < tcpa < cfg.horizon else 0.
            bearing = wrap(math.atan2(p[1],p[0])-course)
            th = math.atan2(tv[1],tv[0])
            target_bearing = wrap(math.atan2(-p[1],-p[0])-th)
            diff = abs(wrap(th-course))
            if abs(target_bearing) > math.radians(112.5) and speed > ts and diff < math.pi/2:
                kind = 'overtaking'
            elif abs(bearing) > math.radians(112.5) and ts > speed and diff < math.pi/2:
                kind = 'being_overtaken'
            elif abs(bearing) < math.radians(15) and abs(target_bearing) < math.radians(15) and diff > math.radians(150):
                kind = 'head_on'
            elif -math.radians(112.5) < bearing < 0 and diff > math.radians(22.5):
                kind = 'give_way'
            elif 0 < bearing < math.radians(112.5) and diff > math.radians(22.5):
                kind = 'stand_on'
            else:
                kind = None
            state = self.states.get(key)
            if risk <= 0:
                if state:
                    state['inactive'] += 1
                    if state['inactive'] >= cfg.release_steps:
                        del self.states[key]
                continue
            # A candidate needs consistent classifications before its duty is frozen.
            if state is not None and state['confirmations'] < cfg.confirmation_steps and kind != state['kind']:
                self.states.pop(key)
                state = None
            if state is None and (kind is None or speed <= cfg.stationary_speed):
                continue
            if state is None:
                state = dict(kind=kind, confirmations=0, inactive=0, course=course, speed=float(speed), target_course=th, age=0., reclass_count=0, reclass_kind=None, counted=False, eligible_seen=False, violated_seen=False, emergency_seen=False, conflict_seen=False)
                self.states[key] = state
            # Only target manoeuvres may reclassify an established duty; own avoidance must not erase it.
            if kind is not None and abs(wrap(th-state['target_course'])) > cfg.reclassification_angle:
                state['reclass_count'] = state['reclass_count']+1 if state['reclass_kind'] == kind else 1
                state['reclass_kind'] = kind
                if state['reclass_count'] >= cfg.confirmation_steps:
                    state.update(kind=kind, confirmations=0, course=course, speed=float(speed), target_course=th, age=0., reclass_count=0, counted=False, eligible_seen=False, violated_seen=False, emergency_seen=False, conflict_seen=False)
            else:
                state['reclass_count'] = 0
                state['reclass_kind'] = None
            state['inactive'] = 0
            state['confirmations'] += 1
            if state['confirmations'] < cfg.confirmation_steps:
                continue
            if state['confirmations'] == cfg.confirmation_steps:
                state.update(course=course,speed=float(speed),age=0.)
            state['age'] += dt
            emergency = distance <= cfg.emergency_distance or (tcpa <= cfg.emergency_tcpa and dcpa < cfg.emergency_distance)
            records.append(dict(id=key, kind=state['kind'], risk=risk, tcpa=tcpa, dcpa=dcpa, emergency=emergency, state=state, p=p, tv=tv, rv=rv))
        duties = {r['kind'] for r in records if not r['emergency']}
        conflict = bool(duties & {'head_on','give_way','overtaking'} and duties & {'stand_on','being_overtaken'})
        result = dict(penalty=0., confirmed_count=len(records),eligible_count=0,violation_count=0,emergency_count=0,conflict_count=0,encounters=[])
        current = {k:[0,0] for k in KINDS}
        for r in records:
            state, kind = r['state'], r['kind']
            turn = wrap(course-state['course'])
            slowed = max(0.,(state['speed']-speed)/max(state['speed'],cfg.stationary_speed))
            # A give-way duty takes priority over holding course for another target.
            # Coexisting obligations do not waive the give-way target's safety constraints.
            relaxed_hold = conflict and kind in ('stand_on','being_overtaken')
            exempt = r['emergency'] or relaxed_hold
            if kind == 'head_on':
                severity = np.clip(1+turn/cfg.course_change,0,1)
            elif kind == 'give_way':
                # Positive projected own position along target course means crossing ahead.
                own_minus_target_cpa = -(r['p']+r['tcpa']*r['rv'])
                ahead = float(own_minus_target_cpa @ r['tv']) >= -1e-8
                severity = max(float(np.clip(1+turn/cfg.course_change,0,1))*(1-min(1,slowed/cfg.speed_reduction)), float(ahead))
            elif kind in ('stand_on','being_overtaken'):
                severity = max(np.clip((abs(turn)-cfg.hold_course_tolerance)/cfg.course_change,0,1), np.clip((abs(speed-state['speed'])/max(state['speed'],cfg.stationary_speed)-cfg.speed_reduction)/cfg.speed_reduction,0,1))
            else:
                severity = max(0.,1-r['dcpa']/cfg.safe_distance)
            eligible = not exempt and state['age'] >= cfg.response_time
            severity = float(severity) if eligible else 0.
            violation = int(severity > 1e-6)
            result['emergency_count'] += int(r['emergency'])
            result['conflict_count'] += int(relaxed_hold and not r['emergency'])
            result['eligible_count'] += int(eligible)
            result['violation_count'] += violation
            events = self.events[kind]
            for flag, event, active in (('counted','encounter_count',True),('eligible_seen','eligible_encounter_count',eligible),('violated_seen','violated_encounter_count',bool(violation)),('emergency_seen','emergency_event_count',r['emergency']),('conflict_seen','conflict_event_count',relaxed_hold and not r['emergency'])):
                if active and not state[flag]:
                    events[event] += 1
                    state[flag] = True
            current[kind][0] += int(eligible)
            current[kind][1] += violation
            result['penalty'] = max(result['penalty'],r['risk']*severity)
            result['encounters'].append(dict(id=r['id'],kind=kind,risk=r['risk'],severity=severity,eligible=eligible))
        for kind in KINDS:
            self.counts[kind] = [a+b for a,b in zip(self.counts[kind],current[kind])]
            for prefix, pair in (('',current[kind]),('episode_',self.counts[kind])):
                result[kind+'_'+prefix+'eligible_count'] = pair[0]
                result[kind+'_'+prefix+'violation_count'] = pair[1]
                result[kind+'_'+prefix+'violation_rate'] = pair[1]/pair[0] if pair[0] else None
        for kind in KINDS:
            result.update({kind+'_episode_'+k:v for k,v in self.events[kind].items()})
            denom = self.events[kind]['eligible_encounter_count']
            result[kind+'_episode_encounter_violation_rate'] = self.events[kind]['violated_encounter_count']/denom if denom else None
        for name in next(iter(self.events.values())):
            result['episode_'+name] = sum(v[name] for v in self.events.values())
        denominator = result['episode_eligible_encounter_count']
        result['episode_encounter_violation_rate'] = result['episode_violated_encounter_count']/denominator if denominator else None
        result['violation_rate'] = result['violation_count']/result['eligible_count'] if result['eligible_count'] else None
        result['episode_eligible_count'] = sum(v[0] for v in self.counts.values())
        result['episode_violation_count'] = sum(v[1] for v in self.counts.values())
        result['episode_violation_rate'] = result['episode_violation_count']/result['episode_eligible_count'] if result['episode_eligible_count'] else None
        return result
