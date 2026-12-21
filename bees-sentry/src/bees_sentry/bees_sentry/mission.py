import numpy as np

TWO_PI = 2 * np.pi
SEARCH, COMMITTED, REFUSED = "search", "committed", "refused"


def levy_step(rng, scale=1.2, cap=6.0):
    u = max(rng.random(), 1e-6)
    return float(min(scale / np.sqrt(u), cap))


class Mission:
    def __init__(self, n, sites, truth, arena=6.0, sense_r=2.2, quorum=3,
                 give_up=60.0, speed=0.55, recruit=0.6, seed=0):
        self.n = n
        self.sites = np.asarray(sites, dtype=float)
        self.truth = np.asarray(truth, dtype=float)
        self.arena = arena
        self.sense_r = sense_r
        self.quorum = quorum
        self.give_up = give_up
        self.speed = speed
        self.recruit = recruit
        self.rng = np.random.default_rng(seed)

        self.phase = SEARCH
        self.choice = None
        self.t = 0.0
        self.min_looks = 15
        self.hold_needed = 1.5
        self.held = 0.0
        self.looks = np.zeros((n, len(self.sites)))
        self.total = np.zeros((n, len(self.sites)))
        self.vote = np.full(n, -1, dtype=int)
        self.goal = np.zeros((n, 2))
        self.has_goal = np.zeros(n, dtype=bool)
        self.heading = self.rng.uniform(0, TWO_PI, n)

    def _wander(self, i, xy):
        said = [s for s in range(len(self.sites)) if (self.vote == s).any()]
        if said and self.vote[i] < 0 and self.rng.random() < self.recruit:
            s = said[int(np.argmax([(self.vote == s).sum() for s in said]))]
            jitter = self.rng.normal(0, 0.6, 2)
            return np.clip(self.sites[s] + jitter, -self.arena, self.arena)
        self.heading[i] += self.rng.normal(0, 0.6)
        d = levy_step(self.rng)
        g = xy[i] + d * np.array([np.cos(self.heading[i]),
                                  np.sin(self.heading[i])])
        if np.any(np.abs(g) > self.arena):
            self.heading[i] += np.pi
            g = xy[i] + d * np.array([np.cos(self.heading[i]),
                                      np.sin(self.heading[i])])
        return np.clip(g, -self.arena, self.arena)

    def _look(self, i, xy):
        for s in range(len(self.sites)):
            if np.hypot(*(xy[i] - self.sites[s])) < self.sense_r:
                self.looks[i, s] += 1
                self.total[i, s] += self.truth[s] + self.rng.normal(0, 0.12)

        best, score = -1, 0.5
        for s in range(len(self.sites)):
            if self.looks[i, s] >= self.min_looks:
                mean = self.total[i, s] / self.looks[i, s]
                if mean > score:
                    best, score = s, mean
        self.vote[i] = best

    def _tally(self):
        counts = [int((self.vote == s).sum()) for s in range(len(self.sites))]
        best = int(np.argmax(counts))
        if counts[best] >= self.quorum:
            return best
        return None

    def votes(self):
        return [int((self.vote == s).sum()) for s in range(len(self.sites))]

    def found(self):
        return [int((self.looks[:, s] > 0).sum())
                for s in range(len(self.sites))]

    def step(self, xy, dt, contacts=None):
        if contacts is not None:
            self.sites = np.asarray(contacts, dtype=float)
        self.t += dt
        vel = np.zeros((self.n, 2))
        if self.phase != SEARCH:
            return vel

        for i in range(self.n):
            self._look(i, xy)
            if not self.has_goal[i] or np.hypot(*(self.goal[i] - xy[i])) < 0.35:
                self.goal[i] = self._wander(i, xy)
                self.has_goal[i] = True
            d = self.goal[i] - xy[i]
            dist = float(np.hypot(d[0], d[1]))
            if dist > 1e-6:
                vel[i] = self.speed * d / dist

        picked = self._tally()
        self.held = self.held + dt if picked is not None else 0.0
        if picked is not None and self.held >= self.hold_needed:
            self.phase = COMMITTED
            self.choice = picked
        elif self.t > self.give_up:
            self.phase = REFUSED
        return vel

    def centre(self):
        return None if self.choice is None else self.sites[self.choice]
