import { useCallback, useMemo } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import {
  energy,
  plantedPartition,
  type PropagationVariant,
  propagationStack,
  readoutAccuracy,
} from '../_shared/communities'

const DEPTH = 64
const LAYERS = Array.from({ length: DEPTH + 1 }, (_, k) => k)
/** The jumping-knowledge readout fits (layers + 1) times as many weights, so it takes a larger ridge penalty. */
const JK_L2 = 2

const SERIES: { key: Exclude<PropagationVariant, 'pairnorm'> | 'jk'; name: string; slot: number }[] = [
  { key: 'plain', name: 'plain $\\hat{A} H$', slot: 0 },
  { key: 'residual', name: 'residual $\\tfrac{1}{2}(H + \\hat{A} H)$', slot: 1 },
  { key: 'initial-residual', name: 'initial residual (GCNII, $W = I$)', slot: 2 },
  { key: 'dropedge', name: 'DropEdge', slot: 3 },
  { key: 'jk', name: 'jumping knowledge (concat)', slot: 4 },
]
const slotColour = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4][k] ?? t.fg

/** Whole decades around the positive values, for a log axis. */
function decades(vs: readonly number[]): [number, number] {
  const pos = vs.filter((v) => v > 0 && Number.isFinite(v))
  if (pos.length === 0) return [0.1, 1]
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}

/** Accuracy and Dirichlet energy against depth for weight-free stacks with each remedy for oversmoothing. */
export function DepthRemedies() {
  const { values: state, set } = useParams({ alpha: 0.1, drop: 0.3, pOut: 0.04, seed: 1 })
  const t = useTokens()

  const run = useMemo(() => {
    const data = plantedPartition(state.seed, 0.25, state.pOut)
    const stacks: Record<Exclude<PropagationVariant, 'pairnorm'>, number[][][]> = {
      plain: propagationStack(data, { depth: DEPTH }),
      residual: propagationStack(data, { depth: DEPTH, variant: 'residual' }),
      'initial-residual': propagationStack(data, { depth: DEPTH, variant: 'initial-residual', alpha: state.alpha }),
      dropedge: propagationStack(data, {
        depth: DEPTH,
        variant: 'dropedge',
        dropProbability: state.drop,
        key: keyFromPath(0, state.seed, 'dropedge'),
      }),
    }
    const accuracy: Record<string, number[]> = {}
    const energies: Record<string, number[]> = {}
    for (const s of SERIES) {
      if (s.key === 'jk') continue
      accuracy[s.key] = stacks[s.key].map((h) => readoutAccuracy(h, data.y))
      energies[s.key] = stacks[s.key].map((h) => energy(data, h))
    }
    // Jumping knowledge: the readout sees the concatenation of layers 0..K of the plain stack.
    accuracy.jk = LAYERS.map((K) => {
      const rows = data.x.map((_, i) => stacks.plain.slice(0, K + 1).flatMap((layer) => layer[i]))
      return readoutAccuracy(rows, data.y, JK_L2)
    })
    return { accuracy, energy: energies }
  }, [state.seed, state.pOut, state.alpha, state.drop])

  const buildAccuracy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...SERIES.map((s) => ({ name: s.name, x: LAYERS, y: run.accuracy[s.key], colour: slotColour(t, s.slot) })),
            { name: 'chance', x: [0, DEPTH], y: [0.5, 0.5], colour: t.muted, dash: 'dashed' as const },
          ]),
        ],
        {
          figure: fig,
          title: 'accuracy against depth',
          x: { label: 'depth L (layers)', limits: [0, DEPTH] },
          y: { label: 'accuracy on unlabelled nodes', limits: [0, 1] },
        },
      ),
    [run, t],
  )
  const buildEnergy = useCallback(
    (fig: Figure) => {
      const shown = SERIES.filter((s) => s.key !== 'jk')
      const limits = decades(shown.flatMap((s) => run.energy[s.key]))
      return cartesian(
        [
          lines(
            shown.map((s) => ({
              name: s.name,
              x: LAYERS,
              y: run.energy[s.key].map((v) => (v > 0 ? v : NaN)),
              colour: slotColour(t, s.slot),
            })),
          ),
        ],
        {
          figure: fig,
          title: 'energy of the last layer',
          x: { label: 'depth L (layers)', limits: [0, DEPTH] },
          y: { label: 'Dirichlet energy', scale: 'log', limits },
        },
      )
    },
    [run, t],
  )
  const at = (key: string, k: number) => formatNumber(run.accuracy[key][k])

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Remedies for oversmoothing against depth"
      controls={
        <>
          <NumberField
            label="initial-residual weight $\alpha$"
            value={state.alpha}
            onChange={(v) => set({ alpha: v })}
            min={0}
            max={1}
            step={0.05}
            ladder={[0.05, 0.1, 0.2, 0.5]}
          />
          <NumberField
            label="DropEdge probability"
            value={state.drop}
            onChange={(v) => set({ drop: v })}
            min={0}
            max={0.9}
            step={0.05}
          />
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
        </>
      }
      readouts={SERIES.map((s) => ({
        label: `${s.name}: accuracy at L = 4 / 64`,
        value: `${at(s.key, 4)} / ${at(s.key, 64)}`,
      }))}
      caption="The planted-partition graph of the oversmoothing note: 40 nodes in two communities, 2-D features, 8 labelled nodes. Each stack applies $L$ weight-free layers; a ridge readout fitted to the labelled nodes scores the last layer on the other 32 (penalty 0.05; the jumping-knowledge readout sees all $L + 1$ layers side by side and uses penalty 2, since it fits $L + 1$ times as many weights). Left: accuracy against depth. Right: the Dirichlet energy of the last layer on a log scale (jumping knowledge has no single last layer). The averaged residual and DropEdge decay more slowly than the plain stack but reach the same collapse. The initial residual converges to personalised PageRank features, whose energy levels off, so its accuracy stays flat at any depth. Set $\alpha$ to 0 to recover the plain stack and to 1 to ignore the graph."
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={360 / 320} build={buildEnergy} />
      </div>
    </FigureFrame>
  )
}
