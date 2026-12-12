/**
 * Synthetic molecules with a property whose parts are known, for graph regression. Each molecule is a carbon scaffold,
 * a six-ring, a five-ring or a four-carbon chain, with one to four substituent groups (methyl, ethyl, hydroxyl,
 * methoxy, amine, carbonyl) on distinct scaffold atoms. Atoms are carbon, nitrogen and oxygen with valences 4, 3 and 2;
 * hydrogens are implicit, the valence minus the bond orders.
 *
 * The property imitates an atom-additive partition coefficient in the style of Wildman and Crippen (1999), with
 * invented values: every heavy atom contributes a value fixed by its element, its hydrogen count and whether it carries
 * a double bond, and every pair of polar atoms (N or O) exactly three bonds apart (engine `floydWarshall` hop
 * distances) adds `POLAR_PAIR` more, split equally between the two atoms. Measurement noise is added to the total.
 *
 * `countFingerprints` is an unhashed count version of the extended-connectivity (Morgan) fingerprint of Rogers and
 * Hahn (2010): round 0 names each atom by element, hydrogen count, ring membership and double bond; round r appends the
 * sorted multiset of (bond order, neighbour name at round r − 1), kept as readable strings; the fingerprint counts
 * identifiers over a vocabulary learned from a set of molecules.
 */
import { floydWarshall, graph } from 'omai-engine/graph'
import { Generator, keyFromPath } from 'omai-engine/random'
import { item, toArray, toFlat } from 'omai-engine/tensor'

export type Scaffold = 'ring6' | 'ring5' | 'chain'
export type Element = 'C' | 'N' | 'O'
/** A bond: two atoms and the bond order (1 or 2). */
export type Bond = readonly [number, number, number]

export type Molecule = {
  scaffold: Scaffold
  atoms: Element[]
  bonds: Bond[]
  hydrogens: number[]
  ring: boolean[]
  double: boolean[]
  pos: [number, number][]
  /** Each atom's share of the noiseless property. */
  contributions: number[]
  property: number
}

const SCAFFOLDS: readonly Scaffold[] = ['ring6', 'ring5', 'chain']
const VALENCE: Record<Element, number> = { C: 4, N: 3, O: 2 }
/** The extra property of each pair of polar atoms three bonds apart, split equally between them. */
const POLAR_PAIR = 0.5
const GROUPS: { atoms: Element[]; first: number }[] = [
  { atoms: ['C'], first: 1 }, // methyl
  { atoms: ['C', 'C'], first: 1 }, // ethyl
  { atoms: ['O'], first: 1 }, // hydroxyl
  { atoms: ['O', 'C'], first: 1 }, // methoxy
  { atoms: ['N'], first: 1 }, // amine
  { atoms: ['O'], first: 2 }, // carbonyl
]

/** An atom's contribution by element, hydrogen count and double bond (Crippen-like signs, invented values). */
function atomContribution(element: Element, hydrogens: number, double: boolean): number {
  if (element === 'C') return [0.1, 0.25, 0.4, 0.55][hydrogens] ?? 0
  if (element === 'N') return [-0.5, -0.75, -1][hydrogens] ?? 0
  return hydrogens === 1 ? -0.9 : double ? -0.6 : -0.35
}

/** One molecule: the scaffold, the number of groups, the sites (a permutation), a group per site, then the noise. */
function molecule(rng: Generator, maxGroups: number, noise: number): Molecule {
  const scaffold = SCAFFOLDS[item(rng.integers(0, SCAFFOLDS.length, [1]))]
  const size = scaffold === 'ring6' ? 6 : scaffold === 'ring5' ? 5 : 4
  const ringScaffold = scaffold !== 'chain'
  const atoms: Element[] = new Array<Element>(size).fill('C')
  const bonds: Bond[] = []
  for (let i = 0; i + 1 < size; i++) bonds.push([i, i + 1, 1])
  if (ringScaffold) bonds.push([size - 1, 0, 1])
  const pos: [number, number][] = ringScaffold
    ? Array.from({ length: size }, (_, i) => {
        const a = Math.PI / 2 - (2 * Math.PI * i) / size
        const r = 0.5 / Math.sin(Math.PI / size)
        return [r * Math.cos(a), r * Math.sin(a)]
      })
    : Array.from({ length: size }, (_, i) => [(i - (size - 1) / 2) * 0.87, i % 2 === 0 ? -0.25 : 0.25])
  const groups = 1 + item(rng.integers(0, maxGroups, [1]))
  const sites = toFlat(rng.permutation(size))
  for (const site of sites.slice(0, Math.min(groups, size))) {
    const g = GROUPS[item(rng.integers(0, GROUPS.length, [1]))]
    const [px, py] = pos[site]
    const len = Math.hypot(px, py)
    const out = ringScaffold ? [px / len, py / len] : [0, site % 2 === 0 ? -1 : 1]
    let previous = site
    g.atoms.forEach((el, k) => {
      const v = atoms.length
      atoms.push(el)
      bonds.push([previous, v, k === 0 ? g.first : 1])
      const wiggle = k === 0 ? 0 : 0.5 * (site % 2 === 0 ? 1 : -1)
      pos.push([px + out[0] * (k + 1) - out[1] * wiggle * k, py + out[1] * (k + 1) + out[0] * wiggle * k])
      previous = v
    })
  }
  const n = atoms.length
  const used = new Array<number>(n).fill(0)
  const double = new Array<boolean>(n).fill(false)
  for (const [a, b, o] of bonds) {
    used[a] += o
    used[b] += o
    if (o === 2) double[a] = double[b] = true
  }
  const hydrogens = atoms.map((el, v) => VALENCE[el] - used[v])
  if (hydrogens.some((h) => h < 0)) throw new Error('smallMolecules: valence exceeded')
  const ring = atoms.map((_, v) => ringScaffold && v < size)
  const contributions = atoms.map((el, v) => atomContribution(el, hydrogens[v], double[v]))
  const hops = toArray(
    floydWarshall(
      graph(
        bonds.map(([a, b]) => [a, b] as const),
        { nodes: n },
      ),
      { weighted: false },
    ).distance,
  ) as number[][]
  for (let u = 0; u < n; u++)
    for (let v = u + 1; v < n; v++)
      if (atoms[u] !== 'C' && atoms[v] !== 'C' && hops[u][v] === 3) {
        contributions[u] += POLAR_PAIR / 2
        contributions[v] += POLAR_PAIR / 2
      }
  const total = contributions.reduce((a, b) => a + b, 0)
  return {
    scaffold,
    atoms,
    bonds,
    hydrogens,
    ring,
    double,
    pos,
    contributions,
    property: total + noise * item(rng.normal([1])),
  }
}

/** `count` molecules; molecule i draws from its own key, so the first ones do not change when more are drawn. */
export function smallMolecules(
  name: string,
  options: { count: number; maxGroups?: number; noise?: number },
): Molecule[] {
  const { count, maxGroups = 4, noise = 0.05 } = options
  return Array.from({ length: count }, (_, i) => molecule(new Generator(keyFromPath(0, name, i)), maxGroups, noise))
}

/** The width of an atom's feature row: element (3), hydrogen count 0 to 3 (4), ring, double bond. */
export const ATOM_FEATURES = 9

/** The one-hot atom features of a molecule, one row of `ATOM_FEATURES` per atom. */
export function atomFeatures(m: Molecule): number[][] {
  return m.atoms.map((el, v) => {
    const row = new Array<number>(ATOM_FEATURES).fill(0)
    row[['C', 'N', 'O'].indexOf(el)] = 1
    row[3 + Math.min(3, m.hydrogens[v])] = 1
    row[7] = m.ring[v] ? 1 : 0
    row[8] = m.double[v] ? 1 : 0
    return row
  })
}

/** Each atom's identifier at rounds 0 to `radius`: `ids[r][v]`. */
export function atomIdentifiers(m: Molecule, radius: number): string[][] {
  const near: [number, number][][] = m.atoms.map(() => [])
  for (const [a, b, o] of m.bonds) {
    near[a].push([b, o])
    near[b].push([a, o])
  }
  let current = m.atoms.map((el, v) => `${el}H${m.hydrogens[v]}${m.ring[v] ? 'r' : ''}${m.double[v] ? '=' : ''}`)
  const rounds = [current]
  for (let r = 1; r <= radius; r++) {
    const prev = current
    current = prev.map(
      (id, v) =>
        `${id}(${near[v]
          .map(([u, o]) => `${o}${prev[u]}`)
          .sort()
          .join(',')})`,
    )
    rounds.push(current)
  }
  return rounds
}

/**
 * Count fingerprints over a vocabulary: the identifiers of every round up to `radius` seen in `vocabularyFrom`
 * (default the molecules themselves), sorted; identifiers outside it are dropped.
 */
export function countFingerprints(
  mols: readonly Molecule[],
  radius: number,
  vocabularyFrom: readonly Molecule[] = mols,
): { vocabulary: string[]; counts: number[][] } {
  const ids = (m: Molecule) => atomIdentifiers(m, radius).flat()
  const vocabulary = [...new Set(vocabularyFrom.flatMap(ids))].sort()
  const index = new Map(vocabulary.map((id, k) => [id, k]))
  const counts = mols.map((m) => {
    const row = new Array<number>(vocabulary.length).fill(0)
    for (const id of ids(m)) {
      const k = index.get(id)
      if (k !== undefined) row[k]++
    }
    return row
  })
  return { vocabulary, counts }
}
