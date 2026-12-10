"""Where a point of an arc or trace is at a given time, along its real curve."""
import math

X_EASE = dict(s='s', b='b', si='i', so='o', sisi='i', siso='i', sosi='o', soso='o')
Y_EASE = dict(s='s', b='b', si='s', so='s', sisi='i', siso='o', sosi='i', soso='o')


def ease(kind, u):
    if kind == 's': return u
    if kind == 'b': return u * u * (3 - 2 * u)
    if kind == 'i': return math.sin(math.pi / 2 * u)
    return 1 - math.cos(math.pi / 2 * u)


def curve_point(e, t):
    """Position on an arc or trace (typed parser event) at time t."""
    t0, t1 = e['t'], e['end']
    u = min(1., max(0., (t - t0) / max(1, t1 - t0))); c = e.get('curve', 's')
    return e['x0'] + ease(X_EASE[c], u) * (e['x1'] - e['x0']), e['y0'] + ease(Y_EASE[c], u) * (e['y1'] - e['y0'])
