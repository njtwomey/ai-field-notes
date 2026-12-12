/**
 * Features of rotation order l = 0, 1, 2 in Cartesian form, their Clebsch-Gordan products, and three small untrained
 * networks on 3-D atoms, for the SE(3)-equivariant networks figure. The engine has the real spherical harmonics,
 * Wigner-D matrices, Clebsch-Gordan tensors and irrep tensor products (omai-engine/numerics/geometry), but no
 * tensor-field layer (OMAI_ENGINE_GAPS.md, "Irreducible representations of SO(3) and O(3)"), so the two-layer network
 * here is composed by hand. It keeps the Cartesian forms of orders 0, 1 and 2 (a number, a 3-vector, a traceless
 * symmetric 3 x 3 matrix), which match the note's worked example: the Clebsch-Gordan products of two vectors are then
 * the dot product, the cross product and the traceless symmetric part, equal to the engine's real-basis products up to
 * a scale and the order of the basis. Radial networks, weights and rotations come from the engine.
 */
import { axisAngleToMatrix } from 'omai-engine/foundations'
import { mlp, SiLU } from 'omai-engine/nn'
import { Generator, keyFromPath } from 'omai-engine/random'
import { tensor, toArray, toFlat, type Value } from 'omai-engine/tensor'

export type Vec3 = [number, number, number]
export type Mat3 = [Vec3, Vec3, Vec3]

export const dot = (u: Vec3, w: Vec3): number => u[0] * w[0] + u[1] * w[1] + u[2] * w[2]
export const cross = (u: Vec3, w: Vec3): Vec3 => [
  u[1] * w[2] - u[2] * w[1],
  u[2] * w[0] - u[0] * w[2],
  u[0] * w[1] - u[1] * w[0],
]
export const norm = (u: Vec3): number => Math.sqrt(dot(u, u))
const sub3 = (u: Vec3, w: Vec3): Vec3 => [u[0] - w[0], u[1] - w[1], u[2] - w[2]]

/** The order-2 (traceless symmetric) part of the product of two vectors: (u w^T + w u^T) / 2 - (u . w) I / 3. */
export function tracelessPart(u: Vec3, w: Vec3): Mat3 {
  const d = dot(u, w) / 3
  return [0, 1, 2].map((i) => [0, 1, 2].map((j) => (u[i] * w[j] + w[i] * u[j]) / 2 - (i === j ? d : 0))) as Mat3
}

/**
 * The product of two vectors (order 1 times order 1) split into orders 0, 1 and 2: 3 x 3 = 9 numbers become
 * 1 + 3 + 5. The dot product is invariant, the cross product rotates as a vector, the traceless part as R M R^T.
 */
export function vectorProduct(u: Vec3, w: Vec3) {
  return { l0: dot(u, w), l1: cross(u, w), l2: tracelessPart(u, w) }
}

/** The rotation matrix about `axis` by `angle` radians (anticlockwise looking down the axis), from the engine. */
export function rotationMatrix(axis: Vec3, angle: number): Mat3 {
  return toArray(axisAngleToMatrix(axis, angle)) as Mat3
}

export const rotate = (R: Mat3, v: Vec3): Vec3 => [dot(R[0], v), dot(R[1], v), dot(R[2], v)]

/** Element names, indexed by species: one-hot features of length 4. */
export const ELEMENTS = ['H', 'C', 'N', 'O'] as const

/** A molecule: a species index into ELEMENTS and a position in angstroms per atom. */
export interface Molecule {
  readonly species: number[]
  readonly positions: Vec3[]
}

/** Water: O at the origin, the two H atoms 0.957 angstroms away at 104.5 degrees, in the xy plane. */
export const WATER: Molecule = {
  species: [3, 0, 0],
  positions: [
    [0, 0, 0],
    [0.757, 0.586, 0],
    [-0.757, 0.586, 0],
  ],
}

/** Ammonia: N at the origin, three H atoms 1.012 angstroms away at 106.7 degrees, below it. */
export const AMMONIA: Molecule = {
  species: [2, 0, 0, 0],
  positions: [
    [0, 0, 0],
    ...[0, 1, 2].map((k): Vec3 => [
      0.938 * Math.cos((2 * Math.PI * k) / 3),
      0.938 * Math.sin((2 * Math.PI * k) / 3),
      -0.381,
    ]),
  ],
}

/** A seeded cloud of `count` atoms: positions standard normal, centred, species drawn from C, N, O and H. */
export function randomMolecule(seed: number, count = 6): Molecule {
  const g = new Generator(keyFromPath(0, 'se3/molecule', seed))
  const raw = toArray(g.normal([count, 3])) as Vec3[]
  const centre = [0, 1, 2].map((d) => raw.reduce((s, p) => s + p[d], 0) / count) as Vec3
  const kinds = Array.from(toFlat(g.uniform([count])))
  return { species: kinds.map((u) => Math.min(3, Math.floor(4 * u))), positions: raw.map((p) => sub3(p, centre)) }
}

/** A network from a molecule to one 3-vector per atom and, when it has one, one invariant number (an energy). */
export type AtomNetwork = (m: Molecule) => { vectors: Vec3[]; energy?: number }

const CHANNELS = 8
const BASIS = 8
/** Gaussian radial basis of the distance, centres 0 to 3 angstroms, times a cosine envelope that vanishes at 5. */
function radialBasis(d: number): number[] {
  const envelope = d < 5 ? 0.5 * (Math.cos((Math.PI * d) / 5) + 1) : 0
  return Array.from({ length: BASIS }, (_, k) => Math.exp(-(((d - (3 * k) / (BASIS - 1)) / 0.4) ** 2)) * envelope)
}

interface Edge {
  readonly i: number
  readonly j: number
  /** The unit vector from atom i to atom j. */
  readonly unit: Vec3
  readonly basis: number[]
}
function edges(m: Molecule): Edge[] {
  const out: Edge[] = []
  m.positions.forEach((xi, i) =>
    m.positions.forEach((xj, j) => {
      if (i === j) return
      const r = sub3(xj, xi)
      const d = norm(r)
      out.push({ i, j, unit: [r[0] / d, r[1] / d, r[2] / d], basis: radialBasis(d) })
    }),
  )
  return out
}

/** A radial network: the radial basis of every edge to `paths` x CHANNELS weights per edge, rows of the result. */
function radialNetwork(seed: number, name: string, paths: number) {
  const net = mlp([BASIS, 16, paths * CHANNELS], {
    activation: () => new SiLU(),
    key: keyFromPath(0, `se3/${name}`, seed),
  })
  return (es: readonly Edge[]) => toArray(net.forward(tensor(es.map((e) => e.basis))) as Value) as number[][]
}

function matrix(seed: number, name: string, rows: number, cols: number): number[][] {
  const g = new Generator(keyFromPath(0, `se3/${name}`, seed))
  return toArray(g.normal([rows, cols], 0, 1 / Math.sqrt(cols))) as number[][]
}
const mix = (W: number[][], x: number[]) => W.map((row) => row.reduce((s, w, k) => s + w * x[k], 0))
/** The same channel mixing applied to each Cartesian component of a list of vector channels. */
const mixVectors = (W: number[][], v: Vec3[]): Vec3[] =>
  W.map((row) => [0, 1, 2].map((a) => row.reduce((s, w, k) => s + w * v[k][a], 0)) as Vec3)
const silu = (z: number) => z / (1 + Math.exp(-z))
const sigmoid = (z: number) => 1 / (1 + Math.exp(-z))
const oneHot = (s: number) => ELEMENTS.map((_, k) => (k === s ? 1 : 0))
const zeros = (): Vec3[] => Array.from({ length: CHANNELS }, (): Vec3 => [0, 0, 0])

/**
 * A two-layer tensor-field network with scalar (l = 0) and vector (l = 1) channels, untrained with seeded weights.
 * Every filter is a learned radial function times a spherical harmonic of order 0 (a constant) or 1 (the unit vector
 * r_hat); products of orders use the l <= 1 Clebsch-Gordan products (scalar times vector, dot and cross product); the
 * channel mixing uses one matrix for all three components of a vector; vectors pass through a gate, a sigmoid of a
 * scalar. Its outputs are a vector per atom (order 1) and a total energy (order 0).
 */
export function tensorFieldNetwork(seed: number): AtomNetwork {
  const embed = matrix(seed, 'tfn/embed', CHANNELS, ELEMENTS.length)
  const radial1 = radialNetwork(seed, 'tfn/radial1', 2)
  const radial2 = radialNetwork(seed, 'tfn/radial2', 5)
  const [selfS, selfV, gate] = ['tfn/self-s', 'tfn/self-v', 'tfn/gate'].map((n) => matrix(seed, n, CHANNELS, CHANNELS))
  const [outV, outS] = [matrix(seed, 'tfn/out-v', 1, CHANNELS), matrix(seed, 'tfn/out-s', 1, CHANNELS)]
  return (m) => {
    const n = m.species.length
    const es = edges(m)
    const a = m.species.map((s) => mix(embed, oneHot(s)))
    // Layer 1: scalars in, scalars (0 x 0 -> 0) and vectors (0 x 1 -> 1) out.
    const w1 = radial1(es)
    const s1 = Array.from({ length: n }, () => new Array<number>(CHANNELS).fill(0))
    const v1 = Array.from({ length: n }, zeros)
    es.forEach((e, k) => {
      for (let c = 0; c < CHANNELS; c++) {
        s1[e.i][c] += w1[k][c] * a[e.j][c]
        for (let d = 0; d < 3; d++) v1[e.i][c][d] += w1[k][CHANNELS + c] * a[e.j][c] * e.unit[d]
      }
    })
    // Self-interaction and gate: scalars through SiLU, each vector channel scaled by a sigmoid of a scalar.
    const s = s1.map((x) => mix(selfS, x))
    const h = s.map((x) => x.map(silu))
    const v = v1.map((x, i) => {
      const g = mix(gate, s[i]).map(sigmoid)
      return mixVectors(selfV, x).map((u, c): Vec3 => [u[0] * g[c], u[1] * g[c], u[2] * g[c]])
    })
    // Layer 2: every product of orders 0 and 1 with the filter of order 0 or 1.
    const w2 = radial2(es)
    const s2 = h.map((x) => [...x])
    const v2 = v.map((x) => x.map((u): Vec3 => [...u]))
    es.forEach((e, k) => {
      const w = (p: number, c: number) => w2[k][p * CHANNELS + c]
      for (let c = 0; c < CHANNELS; c++) {
        const vj = v[e.j][c]
        s2[e.i][c] += w(0, c) * h[e.j][c] + w(1, c) * dot(vj, e.unit)
        const x = cross(vj, e.unit)
        for (let d = 0; d < 3; d++) v2[e.i][c][d] += w(2, c) * h[e.j][c] * e.unit[d] + w(3, c) * vj[d] + w(4, c) * x[d]
      }
    })
    const vectors = v2.map((x) => mixVectors(outV, x)[0])
    const energy = s2.reduce((tot, x) => tot + mix(outS, x.map(silu))[0], 0)
    return { vectors, energy }
  }
}

/**
 * An invariant network of the same size: the same messages with scalar channels only, so it sees distances and
 * species and nothing else, and reads three numbers per atom off a final linear layer. They do not turn with the
 * molecule.
 */
export function invariantNetwork(seed: number): AtomNetwork {
  const embed = matrix(seed, 'inv/embed', CHANNELS, ELEMENTS.length)
  const radial1 = radialNetwork(seed, 'inv/radial1', 1)
  const radial2 = radialNetwork(seed, 'inv/radial2', 1)
  const selfS = matrix(seed, 'inv/self', CHANNELS, CHANNELS)
  const out = matrix(seed, 'inv/out', 3, CHANNELS)
  return (m) => {
    const es = edges(m)
    const pass = (x: number[][], w: number[][]) => {
      const y = x.map((r) => [...r])
      es.forEach((e, k) => {
        for (let c = 0; c < CHANNELS; c++) y[e.i][c] += w[k][c] * x[e.j][c]
      })
      return y
    }
    const h = pass(
      m.species.map((s) => mix(embed, oneHot(s))),
      radial1(es),
    ).map((x) => mix(selfS, x).map(silu))
    return { vectors: pass(h, radial2(es)).map((x) => mix(out, x.map(silu)) as Vec3) }
  }
}

/**
 * A message-passing network of the same size that feeds the relative position x_j - x_i of every edge into its message
 * function as three plain numbers: m_ij = phi_e(h_i, h_j, x_j - x_i), f_i = phi_v(h_i, sum_j m_ij). It is invariant to
 * translations but not equivariant to rotations.
 */
export function rawVectorNetwork(seed: number): AtomNetwork {
  const edge = mlp([2 * ELEMENTS.length + 3, 16, CHANNELS], {
    activation: () => new SiLU(),
    key: keyFromPath(0, 'se3/raw/edge', seed),
  })
  const node = mlp([ELEMENTS.length + CHANNELS, 16, 3], {
    activation: () => new SiLU(),
    key: keyFromPath(0, 'se3/raw/node', seed),
  })
  return (m) => {
    const n = m.species.length
    const rows: number[][] = []
    const targets: number[] = []
    m.positions.forEach((xi, i) =>
      m.positions.forEach((xj, j) => {
        if (i === j) return
        rows.push([...oneHot(m.species[i]), ...oneHot(m.species[j]), ...sub3(xj, xi)])
        targets.push(i)
      }),
    )
    const messages = toArray(edge.forward(tensor(rows)) as Value) as number[][]
    const pooled = Array.from({ length: n }, () => new Array<number>(CHANNELS).fill(0))
    messages.forEach((msg, k) => msg.forEach((v, c) => (pooled[targets[k]][c] += v)))
    const out = toArray(node.forward(tensor(m.species.map((s, i) => [...oneHot(s), ...pooled[i]]))) as Value)
    return { vectors: out as Vec3[] }
  }
}

/**
 * The equivariance check under a rotation R: outputs on the rotated molecule f(R x), rotated outputs R f(x), and the
 * largest distance between them relative to the largest output.
 */
export function rotationCheck(net: AtomNetwork, m: Molecule, R: Mat3) {
  const rotated: Molecule = { species: m.species, positions: m.positions.map((p) => rotate(R, p)) }
  const before = net(m)
  const after = net(rotated)
  const turned = before.vectors.map((v) => rotate(R, v))
  const scale = Math.max(1e-12, ...before.vectors.map(norm))
  const error = Math.max(...after.vectors.map((v, i) => norm(sub3(v, turned[i])))) / scale
  return { rotated, onRotated: after.vectors, turned, error, energy: [before.energy, after.energy] as const, scale }
}
