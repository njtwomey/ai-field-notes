/**
 * Features of rotation order l = 0, 1, 2 in Cartesian form, their Clebsch-Gordan products, and three small untrained
 * networks on 3-D atoms, for the SE(3)-equivariant networks figure. The Cartesian forms of orders 0, 1 and 2 (a number,
 * a 3-vector, a traceless symmetric 3 x 3 matrix) match the note's worked example: the Clebsch-Gordan products of two
 * vectors are the dot product, the cross product and the traceless symmetric part. The tensor-field network is two of
 * the engine's `blocks.TensorFieldLayer`; the two comparison networks are composed from engine `mlp`s and seeded
 * matrices. Rotations come from the engine.
 */
import { axisAngleToMatrix } from 'omai-engine/foundations'
import { blocks, mlp, SiLU } from 'omai-engine/nn'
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
const silu = (z: number) => z / (1 + Math.exp(-z))
const oneHot = (s: number) => ELEMENTS.map((_, k) => (k === s ? 1 : 0))

/**
 * A two-layer tensor-field network (the engine's `blocks.TensorFieldLayer`), untrained with seeded weights. Layer 1 takes
 * the one-hot species (4 scalars) to 8 scalar and 8 vector channels, layer 2 those to one scalar and one vector per
 * atom. Each message is the Clebsch-Gordan product of the sender's features with the spherical harmonics of order 0
 * and 1 of the edge direction, weighted by a radial network of the distance (8 basis functions, cutoff 5 angstroms).
 * Its outputs are a vector per atom (order 1) and a total energy, the sum of the scalars (order 0).
 */
export function tensorFieldNetwork(seed: number): AtomNetwork {
  const first = new blocks.TensorFieldLayer(`${ELEMENTS.length}x0e`, `${CHANNELS}x0e + ${CHANNELS}x1o`, {
    lMax: 1,
    radialBasis: BASIS,
    key: keyFromPath(0, 'se3/tfn/layer1', seed),
  })
  const second = new blocks.TensorFieldLayer(`${CHANNELS}x0e + ${CHANNELS}x1o`, '1x0e + 1x1o', {
    lMax: 1,
    radialBasis: BASIS,
    gate: 'none',
    key: keyFromPath(0, 'se3/tfn/layer2', seed),
  })
  return (m) => {
    const n = m.species.length
    // Every ordered pair of atoms, as (source, target) rows.
    const pairs = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => [j, i])).flat()
    const edgeIndex = [
      pairs.filter(([j, i]) => i !== j).map(([j]) => j),
      pairs.filter(([j, i]) => i !== j).map(([, i]) => i),
    ]
    const x = tensor(m.positions.map((p) => [...p]))
    const h = tensor(m.species.map(oneHot))
    const out = toArray(second.forward({ h: first.forward({ h, x, edgeIndex }), x, edgeIndex })) as number[][]
    // Degree 1 is stored in the (y, z, x) order of the real spherical harmonics.
    return {
      vectors: out.map((r): Vec3 => [r[3] ?? 0, r[1] ?? 0, r[2] ?? 0]),
      energy: out.reduce((total, r) => total + (r[0] ?? 0), 0),
    }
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
