import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, vectorField } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  AMMONIA,
  type AtomNetwork,
  ELEMENTS,
  invariantNetwork,
  type Molecule,
  norm,
  randomMolecule,
  rawVectorNetwork,
  rotationCheck,
  rotationMatrix,
  tensorFieldNetwork,
  type Vec3,
  WATER,
} from '../_shared/irreps'

type MoleculeName = 'random' | 'water' | 'ammonia'
type NetworkName = 'tfn' | 'raw' | 'invariant'
type AxisName = 'z' | 'x' | 'diagonal'

const MOLECULES: { value: MoleculeName; label: string }[] = [
  { value: 'random', label: 'random cloud of 6 atoms (seed)' },
  { value: 'water', label: 'water' },
  { value: 'ammonia', label: 'ammonia' },
]
const NETWORKS: { value: NetworkName; label: string }[] = [
  { value: 'tfn', label: 'tensor-field network (orders 0 and 1)' },
  { value: 'raw', label: 'message passing on raw relative positions' },
  { value: 'invariant', label: 'invariant network (distances only)' },
]
const AXES: { value: AxisName; label: string; axis: Vec3 }[] = [
  { value: 'z', label: '$z$ (out of the page)', axis: [0, 0, 1] },
  { value: 'x', label: '$x$ (horizontal)', axis: [1, 0, 0] },
  { value: 'diagonal', label: '(1, 1, 1)', axis: [1, 1, 1] },
]
/** Round-off (an exactly equivariant network's error is about 1e-15) shown as zero. */
const snap = (v: number) => (Math.abs(v) < 1e-9 ? 0 : v)
/** Angles of the error curve, every 5 degrees. */
const ANGLES = Array.from({ length: 73 }, (_, k) => 5 * k)
const DEG = Math.PI / 180
/** Longest drawn arrow in angstroms. */
const CAP = 2

/** An arrow from the projection of p along the projection of v scaled by k, its drawn length capped. */
function arrow(p: Vec3, v: Vec3, k: number) {
  const len = Math.hypot(v[0], v[1]) * k
  const s = len > CAP ? (CAP / len) * k : k
  return {
    from: [p[0], p[1]] as [number, number],
    to: [p[0] + s * v[0], p[1] + s * v[1]] as [number, number],
    magnitude: len,
  }
}

/** Pairs of atoms closer than 1.3 angstroms, drawn as bonds. */
const bonds = (m: Molecule) =>
  m.positions.flatMap((p, i) =>
    m.positions.flatMap((q, j) => (j > i && norm([p[0] - q[0], p[1] - q[1], p[2] - q[2]]) < 1.3 ? [[i, j]] : [])),
  )

/**
 * A molecule through three untrained networks with one 3-vector output per atom: a tensor-field network with scalar and
 * vector channels, a message-passing network that reads relative positions as plain numbers, and an invariant network.
 * Rotate the molecule about an axis and compare f(R x) with R f(x).
 */
export function Se3Equivariance() {
  const { values: state, set } = useParams({
    molecule: 'random' as MoleculeName,
    network: 'tfn' as NetworkName,
    axis: 'diagonal' as AxisName,
    angle: 60,
    seed: 1,
  })
  const { molecule, network, axis, angle, seed } = state
  const t = useTokens()

  const mol = useMemo(
    () => (molecule === 'water' ? WATER : molecule === 'ammonia' ? AMMONIA : randomMolecule(seed)),
    [molecule, seed],
  )
  const nets = useMemo<Record<NetworkName, AtomNetwork>>(
    () => ({ tfn: tensorFieldNetwork(seed), raw: rawVectorNetwork(seed), invariant: invariantNetwork(seed) }),
    [seed],
  )
  const axisVec = (AXES.find((a) => a.value === axis) ?? AXES[0]).axis
  const colours = useMemo<Record<NetworkName, string>>(
    () => ({ tfn: t.tab0, raw: t.tab1, invariant: t.tab2 }),
    [t.tab0, t.tab1, t.tab2],
  )

  const curves = useMemo(() => {
    const Rs = ANGLES.map((d) => rotationMatrix(axisVec, d * DEG))
    const of = (name: NetworkName) => Rs.map((R) => rotationCheck(nets[name], mol, R).error)
    return { tfn: of('tfn'), raw: of('raw'), invariant: of('invariant') }
  }, [nets, mol, axisVec])
  const now = useMemo(() => {
    const R = rotationMatrix(axisVec, angle * DEG)
    return {
      tfn: rotationCheck(nets.tfn, mol, R),
      raw: rotationCheck(nets.raw, mol, R),
      invariant: rotationCheck(nets.invariant, mol, R),
    }
  }, [nets, mol, axisVec, angle])

  const limit = useMemo(() => Math.max(2.5, ...mol.positions.map(norm)) + 1.2, [mol])
  const buildMolecule = useCallback(
    (fig: Figure) => {
      const c = now[network]
      const k = 1 / c.scale
      const at = (idx: number[]) => ({
        x: idx.map((i) => c.rotated.positions[i][0]),
        y: idx.map((i) => c.rotated.positions[i][1]),
      })
      const heavy = mol.species.flatMap((s, i) => (s > 0 ? [i] : []))
      const hydrogen = mol.species.flatMap((s, i) => (s === 0 ? [i] : []))
      const label = (idx: number[]) => idx.map((i) => ELEMENTS[mol.species[i]])
      const pairs = bonds(c.rotated)
      return cartesian(
        [
          ...(pairs.length === 0
            ? []
            : [
                lines(
                  pairs.map(([i, j]) => ({
                    name: 'bond',
                    x: [c.rotated.positions[i][0], c.rotated.positions[j][0]],
                    y: [c.rotated.positions[i][1], c.rotated.positions[j][1]],
                    colour: t.muted,
                  })),
                ),
              ]),
          points(
            [
              { name: 'heavy atoms', ...at(heavy), labels: label(heavy), size: 20 },
              { name: 'hydrogen', ...at(hydrogen), labels: label(hydrogen), size: 14 },
            ]
              .filter((s) => s.x.length > 0)
              .map((s) => ({
                ...s,
                colour: t.muted,
                opacity: 0.45,
                labelPosition: 'inside' as const,
                labelColour: t.fg,
              })),
          ),
          vectorField(
            c.turned.map((v, i) => arrow(c.rotated.positions[i], v, k)),
            { colour: colours[network], width: 6, head: 12 },
          ),
          vectorField(
            c.onRotated.map((v, i) => arrow(c.rotated.positions[i], v, k)),
            { colour: t.fg, width: 1.6, head: 8 },
          ),
        ],
        {
          figure: fig,
          title: 'rotated molecule, seen down $z$',
          aspect: 'equal',
          legend: false,
          x: { label: '$x$ (Å)', limits: [-limit, limit], splitLine: false },
          y: { label: '$y$ (Å)', limits: [-limit, limit], splitLine: false },
        },
      )
    },
    [now, network, mol, limit, t, colours],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            NETWORKS.map((n) => ({
              name: n.label,
              x: ANGLES,
              y: curves[n.value],
              colour: colours[n.value],
            })),
          ),
        ],
        {
          figure: fig,
          title: 'equivariance error against rotation angle',
          legend: true,
          x: { label: 'rotation angle (degrees)', limits: [0, 360], ticks: { interval: 90 } },
          y: {
            label: 'relative equivariance error',
            limits: { kind: 'auto', includeZero: true, nice: true },
          },
        },
      ),
    [curves, colours],
  )

  const energy = now.tfn.energy
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Vector outputs that rotate with the molecule"
      controls={
        <>
          <Select label="molecule" value={molecule} options={MOLECULES} onChange={(v) => set({ molecule: v })} />
          <Select label="arrows from" value={network} options={NETWORKS} onChange={(v) => set({ network: v })} />
          <Select label="rotation axis" value={axis} options={AXES} onChange={(v) => set({ axis: v })} />
          <NumberField
            label="seed (weights, random cloud)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'rotation', value: `${angle}° about ${(AXES.find((a) => a.value === axis) ?? AXES[0]).label}` },
        { label: 'tensor-field network error', value: formatNumber(snap(now.tfn.error)) },
        { label: 'raw relative positions error', value: formatNumber(snap(now.raw.error)) },
        { label: 'invariant network error', value: formatNumber(snap(now.invariant.error)) },
        {
          label: 'tensor-field network energy $E(x)$, $E(Rx)$',
          value: `${formatNumber(energy[0] ?? 0)}, ${formatNumber(energy[1] ?? 0)}`,
        },
      ]}
      caption="Three untrained networks with seeded random weights read a molecule (atom species and 3-D positions) and output one 3-vector per atom, as a force field does. The tensor-field network carries 8 scalar and 8 vector channels per atom through two layers; its filters are learned radial functions of the distance times a constant or the unit vector between atoms (spherical harmonics of order 0 and 1), and it combines orders with scalar-times-vector and dot products. The cross product of two vectors is a pseudovector, which flips sign differently under reflection, so a network with ordinary vector outputs leaves it out. The second network feeds each relative position $x_j - x_i$ into its message function as three plain numbers. The invariant network sees only distances and species and reads three numbers per atom off a linear layer. Drag the vertical line on the right to rotate the molecule about the chosen axis. Left: the rotated molecule, seen down the $z$ axis, with the chosen network's output on the rotated molecule, $f(Rx)$, as thin ink arrows and its rotated output on the original, $R f(x)$, as wide arrows in the network's colour (blue, orange, green); arrows are scaled so the longest output is 1 Å. Right: the largest mismatch over the atoms at every angle, relative to the largest output, $\max |f(Rx) - R f(x)| / \max |f(x)|$. The tensor-field network's curve stays at zero, and its scalar energy is the same before and after. The raw network's arrows point elsewhere. The invariant network's three numbers do not turn at all, so its error is zero at 0° and 360° and largest near 180°. On water and ammonia the tensor-field network's vector on the central atom lies on the molecule's symmetry axis ($y$ for water, $z$ for ammonia, out of the page), as the symmetry forces on every equivariant network."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" square build={buildMolecule} />
        <ResponsiveChart
          className="min-w-0"
          aspect={1}
          build={buildCurves}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={angle}
              onChange={(v) => set({ angle: Math.round(Math.min(360, Math.max(0, v))) })}
              min={0}
              max={360}
              step={1}
              label={`${angle}°`}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
