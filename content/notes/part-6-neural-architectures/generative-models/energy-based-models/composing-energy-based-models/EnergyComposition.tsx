import { useCallback, useMemo, useState } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  AXIS,
  BOX,
  composedEnergy,
  densityGrid,
  exactMean,
  type Experts,
  expertA,
  expertB,
  NEGATION_LIMIT,
  type Operation,
  type Vec,
} from '../_shared/energy-composition'
import type { CompositionInput, CompositionSamples } from '../_shared/energy-composition.stage'

const OPERATIONS: { value: Operation; label: string }[] = [
  { value: 'and', label: 'AND: $E_A + w E_B$' },
  { value: 'not', label: 'NOT: $E_A - w E_B$' },
  { value: 'or', label: 'OR: $-\\log(e^{-E_A} + w e^{-E_B})$' },
]
const CHAINS = 300
const NO_SAMPLES: CompositionSamples = { x: [], y: [] }
const HANDLE_BOX = inBox([-BOX + 0.3, BOX - 0.3], [-BOX + 0.3, BOX - 0.3])
const snap = (v: number) => Math.round(Math.min(BOX - 0.3, Math.max(-BOX + 0.3, v)) * 20) / 20
const mean = (v: readonly number[]) => (v.length === 0 ? Number.NaN : v.reduce((s, x) => s + x, 0) / v.length)
const formatPair = (p: readonly number[]) => `(${formatNumber(p[0])}, ${formatNumber(p[1])})`

/**
 * Two experts on the plane, a two-mode mixture A and a Gaussian B, combined by adding, subtracting or
 * log-sum-exp-ing their energies. The composed density is computed on a grid; Langevin chains in the worker sample
 * it from its gradient alone.
 */
export function EnergyComposition() {
  const t = useTokens()
  const { values, set } = useParams({
    op: 'and' as Operation,
    w: 1,
    steps: 500,
    stepSize: 0.02,
    seed: 1,
    m1x: -1.2,
    m1y: 0.6,
    m2x: 1.2,
    m2y: 0.6,
    cx: 1,
    cy: -0.8,
  })
  const { op, w, steps, stepSize, seed } = values
  const experts = useMemo(
    (): Experts => ({
      modes: [
        [values.m1x, values.m1y],
        [values.m2x, values.m2y],
      ],
      centre: [values.cx, values.cy],
    }),
    [values.m1x, values.m1y, values.m2x, values.m2y, values.cx, values.cy],
  )

  // The grids and the exact mean are cheap; they follow every drag at once.
  const pA = useMemo(() => densityGrid((x, y) => expertA(x, y, experts.modes).e), [experts])
  const pB = useMemo(() => densityGrid((x, y) => expertB(x, y, experts.centre).e), [experts])
  const pC = useMemo(() => densityGrid((x, y) => composedEnergy(op, w, experts, x, y).e), [op, w, experts])
  const truth = useMemo(() => exactMean(op, w, experts), [op, w, experts])

  // The Langevin chains run in the worker; the last samples stay on screen while the next run computes.
  const input = useMemo(
    (): CompositionInput => ({ op, w, experts, steps, stepSize, chains: CHAINS, seed }),
    [op, w, experts, steps, stepSize, seed],
  )
  const stages = useMemo(
    () => [
      contentStage<undefined, CompositionSamples>({
        name: 'running Langevin chains',
        module: 'energy-based-models/_shared/energy-composition',
        fn: 'composeSamples',
        input: () => input,
      }),
    ],
    [input],
  )
  const job = useJob<CompositionSamples>({ stages, inputs: [input] })
  const fresh = job.phase === 'done' ? job.result : undefined
  const [held, setHeld] = useState<CompositionSamples | undefined>(undefined)
  if (fresh !== undefined && fresh !== held) setHeld(fresh)
  const samples = fresh ?? held ?? NO_SAMPLES
  const sampleMean: Vec = [mean(samples.x), mean(samples.y)]

  const expertLayers = useMemo(
    () => [
      contours(pA, { x: AXIS, y: AXIS, levels: 4, colour: t.tab0, labels: false, name: 'expert A' }),
      contours(pB, { x: AXIS, y: AXIS, levels: 4, colour: t.tab1, labels: false, name: 'expert B' }),
    ],
    [pA, pB, t],
  )
  const buildExperts = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...expertLayers,
          points([
            {
              name: 'labels',
              x: [experts.modes[0][0], experts.modes[1][0], experts.centre[0]],
              y: [experts.modes[0][1], experts.modes[1][1], experts.centre[1]],
              labels: ['A', 'A', 'B'],
              labelPosition: 'top',
              labelOffset: [0, -10],
              symbol: 'none',
            },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      ),
    [expertLayers, experts],
  )

  const surface = useMemo(
    () => heatmap(pC, { x: AXIS, y: AXIS, ramp: palette.sequential, label: 'composed density', opacity: 0.9 }),
    [pC],
  )
  const buildComposed = useCallback(
    (fig: Figure) => {
      // Chains that left the square are not drawn; they still count in the sample mean.
      const shown = samples.x.flatMap((x, i) =>
        Math.abs(x) <= BOX && Math.abs(samples.y[i]) <= BOX ? [[x, samples.y[i]] as Vec] : [],
      )
      return cartesian(
        [
          surface,
          ...(shown.length > 0
            ? [
                points([
                  {
                    name: 'Langevin samples',
                    x: shown.map((p) => p[0]),
                    y: shown.map((p) => p[1]),
                    colour: t.tab2,
                    size: 4,
                  },
                ]),
              ]
            : []),
          ...(Math.abs(truth[0]) <= BOX && Math.abs(truth[1]) <= BOX
            ? [
                points([
                  { name: 'exact mean', x: [truth[0]], y: [truth[1]], colour: t.fg, symbol: 'diamond', size: 12 },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: '$x_1$', limits: [-BOX, BOX] },
          y: { label: '$x_2$', limits: [-BOX, BOX] },
        },
      )
    },
    [surface, samples, truth, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Composing two energies"
      caption={`Left: expert A, a mixture of two Gaussians (blue contours), and expert B, one broader Gaussian (orange contours). Drag the three handles to move A's two modes and B's centre. Right: the composed density on a grid, ${CHAINS} Langevin chains (green) that know only the gradient of the composed energy, and the exact mean (diamond). AND multiplies the densities: only the mode of A that B also favours survives, pulled towards B. NOT divides by B: the mode near B empties and the other is pushed away from B; the result stays normalisable only for $w$ < ${formatNumber(NEGATION_LIMIT)}, where the quadratic growth of $E_A$ still beats that of $w E_B$. OR adds the densities, with weight $w$ on B; because both experts are normalised, $w$ is exactly B's share of the mixture. Langevin chains rarely cross between well-separated modes, so the sample mean can differ from the exact one when the composition keeps two modes.`}
      controls={
        <>
          <Choice label="composition" value={op} onChange={(v) => set({ op: v })} options={OPERATIONS} width="auto" />
          <NumberField
            label="weight $w$ on B"
            value={w}
            onChange={(v) => set({ w: v })}
            min={0}
            max={2.5}
            step={0.05}
          />
          <NumberField
            label="Langevin steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={3000}
            step={10}
            integer
            ladder={[100, 500, 2000]}
          />
          <NumberField
            label="step size $h$"
            value={stepSize}
            onChange={(v) => set({ stepSize: v })}
            min={0.002}
            max={0.2}
            step={0.002}
            ladder={[0.005, 0.02, 0.1]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={99} step={1} integer />
        </>
      }
      readouts={[
        { label: 'exact mean', value: formatPair(truth) },
        { label: 'Langevin sample mean', value: samples.x.length > 0 ? formatPair(sampleMean) : '…' },
        { label: 'chains', value: job.phase === 'running' ? 'running…' : String(CHAINS) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          square
          build={buildExperts}
          overlay={
            <>
              <DraggablePoints
                points={[...experts.modes]}
                constrain={HANDLE_BOX}
                labels={['first mode of A', 'second mode of A']}
                colour={t.tab0}
                onChange={(pts) => {
                  const [p, q] = pts
                  if (p && q) set({ m1x: snap(p[0]), m1y: snap(p[1]), m2x: snap(q[0]), m2y: snap(q[1]) })
                }}
              />
              <DraggablePoints
                points={[experts.centre]}
                constrain={HANDLE_BOX}
                labels={['centre of B']}
                colour={t.tab1}
                onChange={(pts) => {
                  const p = pts[0]
                  if (p) set({ cx: snap(p[0]), cy: snap(p[1]) })
                }}
              />
            </>
          }
        />
        <ResponsiveChart className="min-w-0" square build={buildComposed} />
      </div>
    </FigureFrame>
  )
}
