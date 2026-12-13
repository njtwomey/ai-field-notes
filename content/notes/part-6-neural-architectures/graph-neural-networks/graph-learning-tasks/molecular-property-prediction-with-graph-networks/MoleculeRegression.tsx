import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Select } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { bareChart, colouredNodes, divergingColour, segmentsCurve, slotColour } from '../../_shared/graph-drawing'
import { drawingRange, useSlicedRun } from '../_shared/figure-helpers'
import {
  fingerprintModel,
  gnnRun,
  MOLECULES,
  splitOf,
  type Checkpoint,
  type Setup,
  type SplitKind,
} from './molecule-run'
import type { Molecule } from './molecules'

/** Panels 250 px high at a half-page width. */
const ASPECT = 352 / 250
const SPLITS: { value: SplitKind; label: string }[] = [
  { value: 'scaffold', label: 'scaffold: test on five-rings' },
  { value: 'random', label: 'random, same test size' },
]
/** Contributions beyond ±LIMIT take the ends of the colour scale. */
const LIMIT = 1

/** One molecule drawn with its atoms coloured by a value each and labelled with the value. */
function moleculeChart(fig: Figure, mol: Molecule, values: readonly number[], title: string, t: Tokens) {
  const segments = (order: number) =>
    mol.bonds.filter((b) => b[2] === order).map(([a, b]) => ({ from: mol.pos[a], to: mol.pos[b] }))
  const singles = segments(1)
  const doubles = segments(2)
  const tone = (v: number) => divergingColour(t.mode, 0.5 + Math.max(-1, Math.min(1, v / LIMIT)) / 2)
  const label = (v: number, value: number) =>
    `${mol.atoms[v]}${mol.hydrogens[v] ? `H${mol.hydrogens[v] > 1 ? mol.hydrogens[v] : ''}` : ''} ${formatNumber(value, { digits: 2 })}`
  // Labels point away from the molecule's middle, so two atoms side by side do not write over each other.
  const cx = mol.pos.reduce((a, p) => a + p[0], 0) / Math.max(1, mol.pos.length)
  const atoms = colouredNodes(mol.pos, values.map(tone), {
    name: 'atoms',
    size: 16,
    labels: values.map((v, i) => label(i, v)),
    labelColour: t.fg,
  }).map((set, i) => ({ ...set, labelPosition: mol.pos[i][0] < cx - 0.1 ? ('left' as const) : ('right' as const) }))
  return bareChart(
    fig,
    [
      lines([
        { name: 'single bond', ...segmentsCurve(singles), colour: t.muted, width: 1.5 },
        ...(doubles.length > 0 ? [{ name: 'double bond', ...segmentsCurve(doubles), colour: t.muted, width: 4 }] : []),
      ]),
      points(atoms),
    ],
    drawingRange([{ pos: mol.pos, edges: [] }], 0.7),
    { title },
  )
}

/** Message passing against fingerprints on synthetic molecules with an additive property. */
export function MoleculeRegression() {
  const { values: state, set } = useParams({
    split: 'scaffold' as SplitKind,
    radius: 2,
    steps: 150,
    rate: 0.02,
    seed: 1,
    molecule: 1,
  })
  const { split, radius, steps, rate, seed } = state
  const t = useTokens()
  const setup = useMemo<Setup>(() => ({ split, steps, rate, seed }), [split, steps, rate, seed])
  const run = useSlicedRun(setup, gnnRun)
  const cps = run.checkpoints
  const last: Checkpoint | undefined = cps.at(-1)
  const fp = useMemo(() => fingerprintModel(split, radius), [split, radius])
  const test = useMemo(() => splitOf(split).test, [split])
  const truth = useMemo(() => test.map((i) => MOLECULES[i].property), [test])
  const pick = Math.min(state.molecule, test.length) - 1
  const mol = MOLECULES[test[pick]]
  const gnnAtoms = last?.atomsTest[pick]

  const buildScatter = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'perfect prediction', x: [-1.5, 4.5], y: [-1.5, 4.5], colour: t.muted, dash: 'dashed' }]),
          points([
            { name: `fingerprint, radius ${radius}`, x: truth, y: fp.predictTest, colour: slotColour(t, 1), size: 5 },
            ...(last
              ? [{ name: 'message passing network', x: truth, y: last.predictTest, colour: slotColour(t, 0), size: 5 }]
              : []),
          ]),
        ],
        {
          figure: fig,
          title: 'test molecules',
          aspect: 'equal',
          x: { label: 'true property', limits: [-1.5, 4.5] },
          y: { label: 'predicted', limits: [-1.5, 4.5] },
        },
      ),
    [truth, fp, last, radius, t],
  )
  const buildError = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(cps.length > 0
              ? [
                  {
                    name: 'message passing network',
                    x: cps.map((c) => c.step),
                    y: cps.map((c) => Math.min(3, Math.max(0.03, c.testRmse))),
                    colour: slotColour(t, 0),
                  },
                ]
              : []),
            {
              name: `fingerprint, radius ${radius}`,
              x: [0, steps],
              y: [fp.testRmse, fp.testRmse],
              colour: slotColour(t, 1),
              dash: 'dashed' as const,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'error on the test molecules',
          x: { label: 'Adam step', limits: [0, steps] },
          y: { label: 'test RMSE', scale: 'log', limits: [0.03, 3] },
        },
      ),
    [cps, steps, fp, radius, t],
  )
  const buildTrue = useCallback(
    (fig: Figure) => moleculeChart(fig, mol, mol.contributions, 'true contribution per atom', t),
    [mol, t],
  )
  const buildNetwork = useCallback(
    (fig: Figure) => moleculeChart(fig, mol, gnnAtoms ?? [], 'network output per atom', t),
    [mol, gnnAtoms, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A message passing network against fingerprints"
      controls={
        <>
          <Select label="split" value={split} options={SPLITS} onChange={(v) => set({ split: v })} />
          <NumberField
            label="fingerprint radius"
            value={radius}
            onChange={(v) => set({ radius: v })}
            min={0}
            max={3}
            step={1}
            integer
          />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={3000}
            step={1}
            integer
            ladder={[50, 150, 1000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={0.0001}
            max={0.5}
            ladder={[0.005, 0.02, 0.05]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            step={1}
            integer
          />
          <NumberField
            label="test molecule"
            value={state.molecule}
            onChange={(v) => set({ molecule: v })}
            min={1}
            max={50}
            step={1}
            integer
          />
        </>
      }
      caption={`${MOLECULES.length} synthetic molecules: a six-ring, five-ring or four-carbon chain of carbons with one to four groups (methyl, ethyl, hydroxyl, methoxy, amine, carbonyl). The property is a sum of per-atom contributions fixed by element, hydrogen count and double bond, plus 0.5 for every pair of N or O atoms three bonds apart, plus noise of standard deviation 0.05. The scaffold split tests on the five-ring molecules, a scaffold never seen in training. The message passing network has three layers of width 12 with one weight matrix per bond order, a linear output per atom and a sum readout, trained by full-batch Adam. The fingerprint model is ridge regression on unhashed Morgan-style counts of every atom environment up to the chosen radius. Top left: predicted against true property on the test molecules. Top right: the network's test error during training against the fingerprint model's (dashed). Bottom: one test molecule, coloured by each atom's true contribution (left) and by the network's per-atom output (right), which sum to the true and the predicted property. Bond lines are thick for double bonds.`}
      readouts={[
        { label: 'GNN test RMSE', value: last ? formatNumber(last.testRmse) : '…' },
        { label: `fingerprint (radius ${radius}) test RMSE`, value: formatNumber(fp.testRmse) },
        { label: 'fingerprint identifiers', value: String(fp.vocabulary) },
        {
          label: `molecule ${pick + 1}: true, GNN, fingerprint`,
          value: `${formatNumber(mol.property)}, ${last ? formatNumber(last.predictTest[pick]) : '…'}, ${formatNumber(fp.predictTest[pick])}`,
        },
        { label: 'step', value: last ? `${last.step}${run.done ? '' : ', training…'}` : '…' },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildScatter} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildError} />
        <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildTrue} />
        {gnnAtoms ? (
          <ResponsiveChart className="min-w-0" aspect={ASPECT} build={buildNetwork} />
        ) : (
          <div className="p-4 text-sm text-muted-foreground">Training…</div>
        )}
      </div>
    </FigureFrame>
  )
}
