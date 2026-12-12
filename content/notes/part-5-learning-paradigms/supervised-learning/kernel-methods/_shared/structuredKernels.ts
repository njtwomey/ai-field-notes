/**
 * The studies of the kernels-for-structured-data note, composed from engine calls: Gram matrices of the k-spectrum and
 * gap-weighted subsequence string kernels (`spectrumKernel`, `subsequenceKernel`) on eight short DNA-like strings,
 * a kernel ridge classifier on that Gram matrix scored by its exact leave-one-out predictions (`looPredictions`), and
 * the Weisfeiler-Lehman subtree kernel (`weisfeilerLehmanJoint`, `wlSubtreeKernel`) on pairs of small molecules.
 */
import { graph, weisfeilerLehmanJoint } from 'omai-engine/graph'
import { looPredictions } from 'omai-engine/kernel-methods'
import { spectrumKernel, subsequenceKernel, wlSubtreeKernel } from 'omai-engine/kernels'
import { toArray, toFlat } from 'omai-engine/tensor'

// ---------------------------------------------------------------- strings

/** Eight strings in two families: four variants of GATTACA and four GC-rich strings. */
export const STRINGS = ['GATTACA', 'GATTAGA', 'GATCACA', 'AGATTAC', 'CCGGCCG', 'CCGGACG', 'CGGCCGC', 'CCGCCGG']
/** The family of each string, +1 or −1. */
export const FAMILY = [1, 1, 1, 1, -1, -1, -1, -1]

export type StringKernelName = 'spectrum' | 'subsequence'

/** The settings of one string Gram matrix. */
export interface StringSetting {
  readonly kernel: StringKernelName
  /** The substring length k (spectrum) or the subsequence length n (subsequence). */
  readonly length: number
  /** The gap decay λ in (0, 1] of the subsequence kernel. */
  readonly decay: number
  /** The ridge of the leave-one-out classifier. */
  readonly ridge: number
}

/** The normalised Gram matrix (unit diagonal), the family averages and the leave-one-out ridge classifier. */
export function stringStudy(s: StringSetting) {
  const K = (
    s.kernel === 'spectrum'
      ? toArray(spectrumKernel(STRINGS, undefined, { k: s.length, normalise: true }))
      : toArray(subsequenceKernel(STRINGS, undefined, { n: s.length, lambda: s.decay, normalise: true }))
  ) as number[][]
  // A string shorter than the substring length has no features; its self-similarity is 0 / 0.
  const clean = K.map((row) => row.map((v) => (Number.isFinite(v) ? v : 0)))
  let within = 0
  let between = 0
  let nw = 0
  let nb = 0
  clean.forEach((row, i) =>
    row.forEach((v, j) => {
      if (i === j) return
      if (FAMILY[i] === FAMILY[j]) {
        within += v
        nw += 1
      } else {
        between += v
        nb += 1
      }
    }),
  )
  const loo = toFlat(looPredictions(clean, FAMILY, s.ridge))
  const correct = loo.filter((v, i) => Math.sign(v) === FAMILY[i]).length
  return { K: clean, within: within / nw, between: between / nb, loo, correct }
}

// ---------------------------------------------------------------- molecules

/** A molecule's heavy-atom graph with a drawing. */
export interface Molecule {
  readonly name: string
  readonly edges: [number, number][]
  readonly atoms: string[]
  readonly pos: [number, number][]
}

/** A pair of molecules compared by the Weisfeiler-Lehman kernel. */
export interface MoleculePair {
  readonly id: string
  readonly label: string
  readonly left: Molecule
  readonly right: Molecule
}

const hexagon = (cx: number, cy: number, start: number): [number, number][] =>
  Array.from({ length: 6 }, (_, k): [number, number] => {
    const a = start + (k * Math.PI) / 3
    return [cx + Math.cos(a), cy + Math.sin(a)]
  })

const pentagon = (cx: number, cy: number, start: number, r: number): [number, number][] =>
  Array.from({ length: 5 }, (_, k): [number, number] => {
    const a = start + (k * 2 * Math.PI) / 5
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)]
  })

// Decalin: two hexagons sharing the bond 0–1; nodes 2–5 close the left ring, 6–9 the right one.
const decalinLeft = hexagon(-Math.sqrt(3) / 2, 0, Math.PI / 6)
const decalinRight = hexagon(Math.sqrt(3) / 2, 0, (7 * Math.PI) / 6)
// Bicyclopentyl: two pentagons joined by the bond 0–5.
const R5 = 0.85
const leftRing = pentagon(-0.5 - R5, 0, 0, R5)
const rightRing = pentagon(0.5 + R5, 0, Math.PI, R5)

export const PAIRS: MoleculePair[] = [
  {
    id: 'ethanol',
    label: 'ethanol and dimethyl ether',
    left: {
      name: 'ethanol',
      edges: [
        [0, 1],
        [1, 2],
      ],
      atoms: ['C', 'C', 'O'],
      pos: [
        [-1, 0],
        [0, 0.6],
        [1, 0],
      ],
    },
    right: {
      name: 'dimethyl ether',
      edges: [
        [0, 1],
        [1, 2],
      ],
      atoms: ['C', 'O', 'C'],
      pos: [
        [-1, 0],
        [0, 0.6],
        [1, 0],
      ],
    },
  },
  {
    id: 'propanol',
    label: 'propan-1-ol and propan-2-ol',
    left: {
      name: 'propan-1-ol',
      edges: [
        [0, 1],
        [1, 2],
        [2, 3],
      ],
      atoms: ['C', 'C', 'C', 'O'],
      pos: [
        [-1.5, 0],
        [-0.5, 0.6],
        [0.5, 0],
        [1.5, 0.6],
      ],
    },
    right: {
      name: 'propan-2-ol',
      edges: [
        [0, 1],
        [0, 2],
        [0, 3],
      ],
      atoms: ['C', 'C', 'C', 'O'],
      pos: [
        [0, 0],
        [-1, -0.6],
        [1, -0.6],
        [0, 1.1],
      ],
    },
  },
  {
    id: 'decalin',
    label: 'decalin and bicyclopentyl',
    left: {
      name: 'decalin',
      edges: [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 5],
        [5, 0],
        [1, 6],
        [6, 7],
        [7, 8],
        [8, 9],
        [9, 0],
      ],
      atoms: Array<string>(10).fill('C'),
      // Atoms 0 (top) and 1 (bottom) are shared; 2–5 run round the left ring from the bottom, 6–9 round the right one.
      pos: [
        decalinLeft[0],
        decalinLeft[5],
        decalinLeft[4],
        decalinLeft[3],
        decalinLeft[2],
        decalinLeft[1],
        decalinRight[1],
        decalinRight[2],
        decalinRight[3],
        decalinRight[4],
      ],
    },
    right: {
      name: 'bicyclopentyl',
      edges: [
        [0, 1],
        [1, 2],
        [2, 3],
        [3, 4],
        [4, 0],
        [0, 5],
        [5, 6],
        [6, 7],
        [7, 8],
        [8, 9],
        [9, 5],
      ],
      atoms: Array<string>(10).fill('C'),
      pos: [...leftRing, ...rightRing],
    },
  },
]

export const pairById = (id: string): MoleculePair => PAIRS.find((p) => p.id === id) ?? PAIRS[0]

/** One feature of the WL subtree kernel: a colour of one round, with its count in each molecule. */
export interface WlFeature {
  readonly round: number
  readonly colour: number
  readonly left: number
  readonly right: number
}

/**
 * Weisfeiler-Lehman refinement of a pair for h rounds with atom labels as the initial colours: the shared colours per
 * round, the colour-count features, the kernel contribution of each round, and the kernel matrix of the pair from
 * `wlSubtreeKernel` (which agrees with the features: k = Σ over features of left × right).
 */
export function wlStudy(pair: MoleculePair, rounds: number) {
  const graphs = [graph(pair.left.edges), graph(pair.right.edges)]
  const nodeLabels = [pair.left.atoms, pair.right.atoms]
  const joint = weisfeilerLehmanJoint(graphs, { nodeLabels, rounds })
  const features: WlFeature[] = []
  const perRound: number[] = []
  joint.histograms.forEach((h, round) => {
    let k = 0
    const [hl, hr] = h
    const colours = Math.max(hl.length, hr.length)
    for (let c = 0; c < colours; c++) {
      const l = hl[c] ?? 0
      const r = hr[c] ?? 0
      if (l + r > 0) features.push({ round, colour: c, left: l, right: r })
      k += l * r
    }
    perRound.push(k)
  })
  const K = toArray(wlSubtreeKernel(graphs, undefined, { iterations: rounds, nodeLabels })) as number[][]
  const normalised = K[0][1] / Math.sqrt(K[0][0] * K[1][1])
  return { colours: joint.colours, features, perRound, K, normalised }
}
