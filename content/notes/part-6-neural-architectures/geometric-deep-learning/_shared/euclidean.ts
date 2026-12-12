/**
 * Particle systems and two untrained networks for the E(n)-equivariant graph network figure: the engine's EGNN, and a
 * message-passing network built from engine layers that reads the coordinates as plain numbers. Both return one 2-D
 * vector per particle, so the figure can compare f(g · x) with g · f(x) for a rotation, reflection and translation g.
 */
import { EGNN } from 'omai-engine/nn/blocks'
import { aggregate, edgeList, mlp, SiLU } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { concat, fromStorage, sub, take, tensor, toArray, type Value } from 'omai-engine/tensor'

/** A point or vector of the plane. */
export type Vec2 = [number, number]

/** A particle system: positions and a charge of +1 or -1 per particle, one-hot encoded as the node features. */
export interface ParticleSystem {
  readonly positions: Vec2[]
  readonly charges: number[]
}

/**
 * A seeded system of `count` particles: positions standard normal scaled by `spread` and centred on the origin, charges
 * alternating +1, -1.
 */
export function particleSystem(seed: number, count: number, spread = 1.1): ParticleSystem {
  const raw = toArray(new Generator(keyFromPath(0, 'egnn/positions', seed)).normal([count, 2], 0, spread)) as Vec2[]
  const centre: Vec2 = [0, 1].map((d) => raw.reduce((s, p) => s + p[d], 0) / count) as Vec2
  return {
    positions: raw.map((p) => [p[0] - centre[0], p[1] - centre[1]]),
    charges: raw.map((_, i) => (i % 2 === 0 ? 1 : -1)),
  }
}

/** Every ordered pair of distinct nodes as an edge index [2, n(n - 1)] (source row, target row). */
export function fullyConnected(n: number): Value {
  const source: number[] = []
  const target: number[] = []
  for (let i = 0; i < n; i++)
    for (let j = 0; j < n; j++)
      if (i !== j) {
        source.push(j)
        target.push(i)
      }
  return fromStorage(Int32Array.from([...source, ...target]), [2, source.length], 'int32')
}

const features = (charges: readonly number[]): Value => tensor(charges.map((q) => (q > 0 ? [1, 0] : [0, 1])))

/** A network from particle positions to one vector per particle. */
export type VectorNetwork = (system: ParticleSystem) => Vec2[]

/**
 * The engine's EGNN (two layers of width `width`, coordinate weights squashed by tanh), untrained with seeded weights,
 * on the fully connected graph. Its output vector for particle i is the coordinate update x_i' - x_i.
 */
export function egnnNetwork(seed: number, width = 16, layers = 2): VectorNetwork {
  const net = new EGNN(2, width, { layers, tanh: true, key: keyFromPath(0, 'egnn/egnn', seed) })
  return ({ positions, charges }) => {
    const x = tensor(positions)
    const out = net.forward({ h: features(charges), x, edgeIndex: fullyConnected(positions.length) })
    return toArray(sub(out.x, x)) as Vec2[]
  }
}

/**
 * A message-passing network of the same size that feeds the raw coordinates of both ends of an edge into its message
 * function and reads its output vector off a final linear layer: m_ij = phi_e(h_i, h_j, x_i, x_j), m_i = sum_j m_ij,
 * f_i = phi_v(h_i, m_i). Untrained with seeded weights. It is permutation-equivariant but not E(n)-equivariant.
 */
export function coordinateMpnn(seed: number, width = 16): VectorNetwork {
  const key = keyFromPath(0, 'egnn/mpnn', seed)
  const silu = () => new SiLU()
  const edge = mlp([8, width, width], { activation: silu, key })
  const node = mlp([2 + width, width, 2], { activation: silu, key: keyFromPath(0, 'egnn/mpnn-node', seed) })
  return ({ positions, charges }) => {
    const n = positions.length
    const { source, target } = edgeList(fullyConnected(n))
    const h = features(charges)
    const x = tensor(positions)
    const at = (v: Value, rows: readonly number[]) =>
      take(v, fromStorage(Int32Array.from(rows), [rows.length], 'int32'), 0)
    const messages = edge.forward(concat([at(h, target), at(h, source), at(x, target), at(x, source)], -1)) as Value
    const pooled = aggregate(messages, target, n, 'sum')
    return toArray(node.forward(concat([h, pooled], -1)) as Value) as Vec2[]
  }
}

/** A rigid motion of the plane: rotate by `angle` (radians) about the origin, after reflecting x if `reflect`, then shift. */
export interface Motion {
  readonly angle: number
  readonly reflect: boolean
  readonly shift: Vec2
}

/** The orthogonal part Q of a motion applied to a vector. */
export function turn(m: Motion, v: Vec2): Vec2 {
  const [c, s] = [Math.cos(m.angle), Math.sin(m.angle)]
  const x = m.reflect ? -v[0] : v[0]
  return [c * x - s * v[1], s * x + c * v[1]]
}

/** The motion applied to a point: Q p + shift. */
export function move(m: Motion, p: Vec2): Vec2 {
  const q = turn(m, p)
  return [q[0] + m.shift[0], q[1] + m.shift[1]]
}

/**
 * The equivariance check of a network under a motion g: the outputs on the moved system, f(g · x), the turned outputs
 * on the original, Q f(x), and the largest distance between them over the particles.
 */
export function equivarianceCheck(net: VectorNetwork, system: ParticleSystem, m: Motion) {
  const moved = system.positions.map((p) => move(m, p))
  const onMoved = net({ positions: moved, charges: system.charges })
  const turned = net(system).map((v) => turn(m, v))
  const error = Math.max(...onMoved.map((v, i) => Math.hypot(v[0] - turned[i][0], v[1] - turned[i][1])))
  return { moved, onMoved, turned, error }
}
