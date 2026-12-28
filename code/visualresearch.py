"""Exact finite-population experiment for the multimodal chapters."""
from math import acos, atan2, cos, pi, sin, sqrt
import numpy as np

X = np.array([[-1., -1.], [1., -1.], [-1., 1.], [1., 1.]])

def teachers(rho):
    return np.array([[1., 0.], [rho, sqrt(1-rho*rho)]])

def probe(theta, rho):
    # Refit the two scalar output weights at every angle.
    z = X @ np.array([cos(theta), sin(theta)])
    y = X @ teachers(rho).T
    a = (z @ y) / (z @ z)
    return ((y - z[:, None] * a)**2).mean(axis=0)

def grad(theta, rho):
    return np.sin(2 * (theta - np.array([0., acos(rho)])))

def optimum(p, rho):
    U = teachers(rho)
    w, v = np.linalg.eigh(U.T @ np.diag([1-p, p]) @ U)
    theta = atan2(v[1, -1], v[0, -1])
    losses = probe(theta, rho)
    np.testing.assert_allclose([1-p, p] @ losses, 1-w[-1],
                               atol=1e-12)
    return losses

def train(weights, rho, project=False, eta=.1):
    theta = pi/6
    for p in weights:
        a, b = grad(theta, rho)
        if project and a*b < 0 and 0 < p < 1:
            a = b = 0.
        theta -= eta * ((1-p)*a + p*b)
    return probe(theta, rho)

def check():
    eps = 1e-6
    for rho in [0., .2, .8, 1.]:
        for t in [-.3, .4, 1.4]:
            delta = probe(t+eps, rho) - probe(t-eps, rho)
            np.testing.assert_allclose(delta/(2*eps), grad(t, rho),
                                       atol=1e-8)
        for p in [.1, .4, .5, .6, .9]:
            observed = [1-p, p] @ optimum(p, rho)
            gap = sqrt(1-4*p*(1-p)*(1-rho**2))
            assert abs(observed - (1-gap)/2) < 1e-12
    assert abs(probe(pi/6, .2)[0] - .25) < 1e-12

if __name__ == '__main__':
    check()
    for p in [.4, .5, .6]:
        print('optimal', p, optimum(p, .2))
    schedules = {'mixed': [.5]*100,
                 'early': [.8]*50+[.2]*50,
                 'late': [.2]*50+[.8]*50,
                 'alternate': [.8, .2]*50,
                 'reverse': [.2, .8]*50}
    for name, weights in schedules.items():
        assert abs(sum(weights)-50) < 1e-10
        out = train(weights, .2)
        print(name, out, out.mean())
    out = train(schedules['mixed'], .2, project=True)
    np.testing.assert_allclose(out, probe(pi/6, .2))
    print('projected', out, out.mean())
