import { useCallback, useMemo } from 'react'
import { cartesian, lines, points, type PointSet } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  usePlayback,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  energy,
  gcnSpectrum,
  LABELLED,
  plantedPartition,
  propagationStack,
  readoutAccuracy,
} from '../_shared/communities'

const DEPTH = 64
const LAYERS = Array.from({ length: DEPTH + 1 }, (_, k) => k)
type Variant = 'plain' | 'pairnorm'
const VARIANTS: { value: Variant; label: string }[] = [
  { value: 'plain', label: 'plain: $\\hat{A} H$' },
  { value: 'pairnorm', label: 'PairNorm after each $\\hat{A} H$' },
]
const COMMUNITIES = ['community 1', 'community 2']
const MARKER = ['circle', 'rect']

/** Whole decades around the positive values, for a log axis. */
function decades(vs: readonly number[]): [number, number] {
  const pos = vs.filter((v) => v > 0 && Number.isFinite(v))
  if (pos.length === 0) return [0.1, 1]
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}
const positive = (vs: readonly number[]) => vs.map((v) => (v > 0 ? v : NaN))

/** Weight-free GCN propagation on a planted partition: features, Dirichlet energy and readout accuracy by layer. */
export function SmoothingDepth() {
  const { values: state, set } = useParams({ shown: 'plain' as Variant, pOut: 0.04, seed: 1 })
  const t = useTokens()

  const run = useMemo(() => {
    const data = plantedPartition(state.seed, 0.25, state.pOut)
    const { values, contraction } = gcnSpectrum(data)
    const stacks = {
      plain: propagationStack(data, { depth: DEPTH, variant: 'plain' }),
      pairnorm: propagationStack(data, { depth: DEPTH, variant: 'pairnorm' }),
    }
    const energies = {
      plain: stacks.plain.map((h) => energy(data, h)),
      pairnorm: stacks.pairnorm.map((h) => energy(data, h)),
    }
    const accuracy = {
      plain: stacks.plain.map((h) => readoutAccuracy(h, data.y)),
      pairnorm: stacks.pairnorm.map((h) => readoutAccuracy(h, data.y)),
    }
    const bound = LAYERS.map((k) => energies.plain[0] * contraction ** (2 * k))
    return { data, mu2: values[1], contraction, stacks, energy: energies, accuracy, bound }
  }, [state.seed, state.pOut])

  const pb = usePlayback(DEPTH + 1, { fps: 60 })
  const k = Math.min(pb.frame, DEPTH)
  const h = run.stacks[state.shown][k]

  const buildFeatures = useCallback(
    (fig: Figure) => {
      const labelled = new Set(LABELLED)
      const ring: PointSet = {
        name: 'labelled',
        x: h.filter((_, i) => labelled.has(i)).map((r) => r[0]),
        y: h.filter((_, i) => labelled.has(i)).map((r) => r[1]),
        colour: t.fg,
        size: 16,
      }
      const groups: PointSet[] = [0, 1].map((c) => ({
        name: COMMUNITIES[c],
        x: h.filter((_, i) => run.data.y[i] === c).map((r) => r[0]),
        y: h.filter((_, i) => run.data.y[i] === c).map((r) => r[1]),
        colour: c === 0 ? t.tab0 : t.tab1,
        symbol: MARKER[c],
        size: 9,
      }))
      return cartesian([points([ring, ...groups].filter((s) => (s.x as number[]).length > 0))], {
        figure: fig,
        title: `features at layer ${k}`,
        x: { label: 'feature 1' },
        y: { label: 'feature 2' },
      })
    },
    [h, k, run, t],
  )
  const buildEnergy = useCallback(
    (fig: Figure) => {
      const [lo, hi] = decades([...run.energy.plain, ...run.energy.pairnorm, ...run.bound])
      return cartesian(
        [
          lines([
            { name: 'plain', x: LAYERS, y: positive(run.energy.plain), colour: t.tab0 },
            { name: 'PairNorm', x: LAYERS, y: positive(run.energy.pairnorm), colour: t.tab1 },
            { name: 'bound $E_0 \\lambda^{2k}$', x: LAYERS, y: positive(run.bound), colour: t.muted, dash: 'dashed' },
            { x: [k, k], y: [lo, hi], colour: t.fg, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'energy by layer',
          x: { label: 'layer', limits: [0, DEPTH] },
          y: { label: 'Dirichlet energy', scale: 'log', limits: [lo, hi] },
        },
      )
    },
    [run, k, t],
  )
  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'plain', x: LAYERS, y: run.accuracy.plain, colour: t.tab0 },
            { name: 'PairNorm', x: LAYERS, y: run.accuracy.pairnorm, colour: t.tab1 },
            { name: 'chance', x: [0, DEPTH], y: [0.5, 0.5], colour: t.muted, dash: 'dashed' },
            { x: [k, k], y: [0, 1], colour: t.fg, dash: 'dashed', width: 1 },
          ]),
        ],
        {
          figure: fig,
          title: 'readout accuracy',
          x: { label: 'layer', limits: [0, DEPTH] },
          y: { label: 'accuracy', limits: [0, 1] },
        },
      ),
    [run, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Oversmoothing on a planted partition"
      playback={pb}
      controls={
        <>
          <Select label="features drawn" value={state.shown} options={VARIANTS} onChange={(v) => set({ shown: v })} />
          <NumberField
            label="edge probability across communities"
            value={state.pOut}
            onChange={(v) => set({ pOut: v })}
            min={0}
            max={0.15}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={state.seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            step={1}
            integer
          />
          <div className="w-full">
            <Player controller={pb} stamp={(f) => `layer ${f}`} />
          </div>
        </>
      }
      readouts={[
        { label: '$\\mu_2$ of $\\hat{A}$', value: formatNumber(run.mu2) },
        { label: '$\\lambda = \\max(|\\mu_2|, |\\mu_N|)$', value: formatNumber(run.contraction) },
        { label: 'edges inside communities', value: formatNumber(run.data.homophily) },
        { label: `energy at layer ${k} (plain)`, value: formatNumber(run.energy.plain[k]) },
        { label: `accuracy at layer ${k} (plain)`, value: formatNumber(run.accuracy.plain[k]) },
        { label: `accuracy at layer ${k} (PairNorm)`, value: formatNumber(run.accuracy.pairnorm[k]) },
      ]}
      caption="Forty nodes in two communities of 20 (edge probability 0.25 inside a community), each with a 2-D feature whose mean depends on its community. Every layer multiplies the features by the GCN matrix $\hat{A}$, with no weights. Left: the features at the layer chosen with the player (axes refit at every layer; ringed nodes are the 8 labelled ones). Middle: the Dirichlet energy on a log scale, with the bound $E_0 \lambda^{2k}$ dashed. Right: accuracy on the 32 unlabelled nodes of a ridge readout fitted to the labelled ones (penalty 0.05, the analogue of weight decay). A few layers average away the noise inside each community and accuracy rises; the energy then falls geometrically, the features collapse onto one line through the origin and plain accuracy drops towards chance. PairNorm keeps the energy fixed, but its features also end on one line, here the community direction. Raise the cross-community edge probability to bring $\mu_2$ down and the collapse forward."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart className="min-w-0" aspect={300 / 320} build={buildFeatures} />
        <ResponsiveChart className="min-w-0" aspect={300 / 320} build={buildEnergy} />
        <ResponsiveChart className="min-w-0" aspect={300 / 320} build={buildAccuracy} />
      </div>
    </FigureFrame>
  )
}
