import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  NumberField,
  onGraph,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import {
  CUTOFF,
  fitPairPotential,
  ljEnergy,
  ljForce,
  N_BASIS,
  pairErrors,
  predictPair,
  R_MIN,
} from '../_shared/pair-potential'

const GRID = Array.from({ length: 241 }, (_, i) => R_MIN + ((CUTOFF - R_MIN) * i) / 240)
/** Errors are measured where the potential matters for a simulation at moderate temperature. */
const ERROR_GRID = Array.from({ length: 141 }, (_, i) => 1.05 + (1.4 * i) / 140)
/** The training distances, in the order they are added as N grows. */
const POOL = [1.08, 1.45, 1.2, 1.9, 1.3, 2.2, 1.6, 1.12]
const DRAG_RANGE: [number, number] = [1.02, 2.45]

/** A learned pair potential against the Lennard-Jones truth: energy above, force below. */
export function LennardJonesFit() {
  const t = useTokens()
  const [pool, setPool] = useState(POOL)
  const { values: p, set } = useParams({ n: 4, forces: true as boolean })
  const train = useMemo(() => pool.slice(0, p.n), [pool, p.n])

  const fit = useMemo(() => {
    const weights = fitPairPotential(train, p.forces)
    const curve = GRID.map((r) => predictPair(weights, r))
    return {
      energy: curve.map((c) => c.energy),
      force: curve.map((c) => c.force),
      errors: pairErrors(weights, ERROR_GRID),
    }
  }, [train, p.forces])

  const handles = useMemo(() => train.map((r): [number, number] => [r, ljEnergy(r)]), [train])

  const buildEnergy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Lennard-Jones energy', x: GRID, y: GRID.map(ljEnergy), colour: t.fg, dash: 'dashed', width: 2 },
            { name: 'learned energy', x: GRID, y: fit.energy, colour: t.tab0 },
          ]),
          points([{ name: 'training energies', x: train, y: train.map(ljEnergy), colour: t.tab1 }]),
        ],
        {
          figure: fig,
          x: { label: 'distance $r / \\sigma$', limits: [R_MIN, CUTOFF] },
          y: { label: '$E / \\varepsilon$', limits: [-1.3, 1] },
        },
      ),
    [fit, train, t],
  )

  const buildForce = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'Lennard-Jones force', x: GRID, y: GRID.map(ljForce), colour: t.fg, dash: 'dashed', width: 2 },
            { name: 'learned force $-dE/dr$', x: GRID, y: fit.force, colour: t.tab0 },
          ]),
          ...(p.forces ? [points([{ name: 'training forces', x: train, y: train.map(ljForce), colour: t.tab1 }])] : []),
        ],
        {
          figure: fig,
          x: { label: 'distance $r / \\sigma$', limits: [R_MIN, CUTOFF] },
          y: { label: '$F \\sigma / \\varepsilon$', limits: [-4, 10] },
        },
      ),
    [fit, train, p.forces, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Learning a pair potential from energies and forces"
      caption={`The dashed curves are the Lennard-Jones dimer, $E(r) = 4\\varepsilon((\\sigma/r)^{12} - (\\sigma/r)^6)$, shifted to zero at the cut-off $r_c$ = ${CUTOFF}$\\sigma$, and its force $-dE/dr$. The learned pair energy is a weighted sum of ${N_BASIS} Gaussian basis functions of $1/r$, each multiplied by a cosine cut-off; its force is minus the derivative of the same sum, so energy and force share one set of weights. The weights solve a ridge-regularised least-squares problem on the training energies, and also on the training forces when that switch is on: each configuration then gives two labels instead of one. Drag the orange training points along the curve; the field sets how many there are. With no training point below about $1.2\\sigma$ the learned repulsive wall is far too weak, and two atoms in a simulation would come much closer than they should.`}
      controls={
        <>
          <NumberField
            label="training distances $N$"
            value={p.n}
            onChange={(n) => set({ n })}
            min={1}
            max={POOL.length}
            step={1}
            integer
            ladder={[2, 4, 8]}
          />
          <Toggle label="train on forces" value={p.forces} onChange={(forces) => set({ forces })} />
        </>
      }
      readouts={[
        { label: 'labels', value: String(p.forces ? 2 * p.n : p.n) },
        { label: 'weights', value: String(N_BASIS) },
        { label: 'energy RMSE on $[1.05\\sigma, 2.45\\sigma]$ ($\\varepsilon$)', value: fit.errors.energy.toFixed(3) },
        {
          label: 'force RMSE on $[1.05\\sigma, 2.45\\sigma]$ ($\\varepsilon/\\sigma$)',
          value: fit.errors.force.toFixed(3),
        },
      ]}
    >
      <ResponsiveChart
        aspect={720 / 260}
        narrowAspect={1.3}
        build={buildEnergy}
        overlay={
          <DraggablePoints
            points={handles}
            constrain={onGraph(ljEnergy, DRAG_RANGE)}
            colour={t.tab1}
            labels={handles.map((_, i) => `training distance ${i + 1}`)}
            onChange={(next) => setPool((prev) => prev.map((r, j) => (j < next.length ? (next[j]?.[0] ?? r) : r)))}
          />
        }
      />
      <ResponsiveChart aspect={720 / 220} narrowAspect={1.4} build={buildForce} />
    </FigureFrame>
  )
}
