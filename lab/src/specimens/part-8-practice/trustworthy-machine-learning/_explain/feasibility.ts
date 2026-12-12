/**
 * The counterfactual specimen's data: a class-0 blob at (−1.6, 0.6) (35%), a class-1 blob at (1.6, 0.9) (25%) and a
 * corridor (40%) along the lower arc (−1.6 cos πt, 0.6 − 2 sin πt), t ~ U(0, 1), labelled 1 where the jittered x₁ > 0;
 * Gaussian jitter of standard deviation `noise` on the corridor and 0.3 on the blobs. The space between the blobs near
 * (0, 0.7) is empty, so the shortest move across the boundary from a class-0 point lands where there are no data.
 * Drawn from omai-engine/random.
 */
import { keyFromPath, normal, uniform } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'

export function feasibilityTask(seed: number, o: { n: number; noise?: number }): { x: number[][]; y: number[] } {
  const noise = o.noise ?? 0.15
  const u = toFlat(uniform(keyFromPath(seed, 'lab/feasibility', 'uniform'), [o.n, 2]))
  const e = toFlat(normal(keyFromPath(seed, 'lab/feasibility', 'normal'), [o.n, 2]))
  const x: number[][] = []
  const y: number[] = []
  for (let i = 0; i < o.n; i++) {
    const [part, t] = [u[2 * i], u[2 * i + 1]]
    const [e1, e2] = [e[2 * i], e[2 * i + 1]]
    if (part < 0.35) {
      x.push([-1.6 + 0.3 * e1, 0.6 + 0.3 * e2])
      y.push(0)
    } else if (part < 0.6) {
      x.push([1.6 + 0.3 * e1, 0.9 + 0.3 * e2])
      y.push(1)
    } else {
      const p = [-1.6 * Math.cos(Math.PI * t) + noise * e1, 0.6 - 2 * Math.sin(Math.PI * t) + noise * e2]
      x.push(p)
      y.push(p[0] > 0 ? 1 : 0)
    }
  }
  return { x, y }
}
