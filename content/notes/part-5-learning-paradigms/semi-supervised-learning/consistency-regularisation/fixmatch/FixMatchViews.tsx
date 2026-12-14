import { useCallback, useMemo } from 'react'
import { histogram as binCounts } from 'omai-engine/stats'
import { fromStorage, max, tensor, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useParams,
  useTokens,
} from 'omai-render/react'
import { BoundaryMap, classColour, MOON_NAMES } from '../_shared/BoundaryMap'
import { probabilities } from '../_shared/consistency-training'
import {
  byClass,
  circle,
  classifier,
  consistencyRun,
  field,
  moonsProblem,
  MOONS_BOX,
  MOONS_GRID,
  percent,
  type RunSetup,
} from '../_shared/consistency-runs'
import { useCheckpointPlayer, useSlicedRun } from '../_shared/figure-helpers'

const EVERY = 10
const PANEL = 300
/** Histogram bins of the confidence max_k p_k, from ½ (two classes) to 1. */
const EDGES = Array.from({ length: 21 }, (_, k) => 0.5 + k * 0.025)
const CENTRES = EDGES.slice(1).map((e) => e - 0.0125)
const IN_BOX = inBox([MOONS_BOX.x[0], MOONS_BOX.x[1]], [MOONS_BOX.y[0], MOONS_BOX.y[1]])
const clampTo = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v))

/**
 * FixMatch on two moons with eight labels: the pseudo-labels that pass the threshold, the weak and strong
 * perturbation radii around a probe point, and the distribution of confidences against the threshold.
 */
export function FixMatchViews() {
  const t = useTokens()
  const { values, set } = useParams({
    tau: 0.95,
    weak: 0.05,
    strong: 0.3,
    steps: 400,
    rate: 0.01,
    seed: 2,
    px: 0.5,
    py: 0.25,
  })
  const { tau, weak, strong, steps, rate, seed, px, py } = values
  const problem = useMemo(() => moonsProblem(seed), [seed])
  const setup = useMemo<RunSetup>(
    () => ({
      problem,
      method: { kind: 'fixmatch', threshold: tau },
      steps,
      rate,
      weight: 1,
      weak,
      strong,
      seed,
      every: EVERY,
    }),
    [problem, tau, steps, rate, weak, strong, seed],
  )
  const run = useSlicedRun(setup, consistencyRun)
  const { playback, at } = useCheckpointPlayer(setup, run.checkpoints.length)
  const cp = run.checkpoints[at]
  const net = useMemo(() => classifier(2), [])

  const view = useMemo(() => {
    if (!cp) return null
    const values = field(net, cp.state.params, MOONS_GRID, 2)
    const p = probabilities(net, cp.state.params, problem.unlabelledX)
    const conf = max(fromStorage(p, [p.length / 2, 2], 'float64'), 1)
    const counts = toFlat(binCounts(conf, { bins: EDGES }).counts)
    // Points used by the last step, by pseudo-label; the rest drawn muted.
    const kept = Int32Array.from(cp.state.pseudo, (c, i) => (cp.state.mask[i] > 0 ? c : -1))
    const left = Int32Array.from(cp.state.pseudo, (_, i) => (cp.step > 0 && cp.state.mask[i] === 0 ? 0 : -1))
    const probe = probabilities(net, cp.state.params, tensor([[px, py]]))
    return { values, counts, kept, left, probe }
  }, [cp, net, problem, px, py])

  const top = view ? Math.max(...view.counts) : 1
  const probeConf = view ? Math.max(view.probe[0], view.probe[1]) : NaN

  const layers = useMemo(() => {
    const weakRim = circle([px, py], weak)
    const strongRim = circle([px, py], strong)
    return [
      ...(view && cp && cp.step > 0
        ? [
            points([
              {
                name: 'below $\\tau$',
                ...byClass(problem.unlabelled, view.left, 0),
                colour: t.muted,
                size: 4,
                opacity: 0.7,
              },
              ...[0, 1].map((c) => ({
                name: `pseudo-label: ${MOON_NAMES[c]}`,
                ...byClass(problem.unlabelled, view.kept, c),
                colour: classColour(t, c),
                size: 5,
              })),
            ]),
          ]
        : []),
      lines([
        { x: weakRim.x, y: weakRim.y, colour: t.fg, dash: 'dashed' },
        { x: strongRim.x, y: strongRim.y, colour: t.muted, dash: 'dashed' },
      ]),
    ]
  }, [view, cp, problem, px, py, weak, strong, t])

  const buildConfidence = useCallback(
    (fig: Figure) =>
      cartesian(
        view
          ? [histogram(CENTRES, { bins: EDGES, weights: view.counts, name: 'points', colour: t.tab2, opacity: 0.85 })]
          : [],
        {
          figure: fig,
          title: 'confidence on unlabelled points',
          x: { label: 'confidence $\\max_k p_k(x)$', limits: [0.5, 1] },
          y: { label: 'unlabelled points', limits: [0, 1.05 * top] },
        },
      ),
    [view, top, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="FixMatch: a confident weak view labels a strong view"
      caption={`Two moons with 8 labelled points (large marks) and 192 unlabelled ones; the network has two hidden layers of 32 tanh units and trains full batch with Adam, with unsupervised weight $\\lambda_u = 1$. At every step each unlabelled point gets a weak copy (Gaussian jitter of the weak sd) and a strong copy (jitter of the strong sd). Where the network's confidence on the weak copy reaches $\\tau$, its arg max becomes a pseudo-label, and the network is trained to predict that label on the strong copy. Left: the decision boundary (ink), the points used in the last step coloured by their pseudo-label, and the points below the threshold in grey. The two dashed circles around the probe mark (drag it) have the weak and strong sd as radii. Right: the confidences on the unperturbed unlabelled points; drag the vertical line to set $\\tau$. A strong sd equal to the weak sd turns FixMatch into pseudo-labelling of jittered copies: on the default seed the accuracy after 400 steps is then 86.5%, against 94.8% with a strong sd of 0.3 and 84.4% for the labelled points alone.`}
      playback={playback}
      controls={
        <>
          <NumberField
            label="weak jitter sd"
            value={weak}
            onChange={(v) => set({ weak: v })}
            min={0}
            max={0.5}
            ladder={[0, 0.05, 0.1]}
          />
          <NumberField
            label="strong jitter sd"
            value={strong}
            onChange={(v) => set({ strong: v })}
            min={0}
            max={0.8}
            ladder={[0.05, 0.3, 0.5]}
          />
          <NumberField
            label="training steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={10}
            max={2000}
            integer
            ladder={[100, 400, 800]}
          />
          <NumberField
            label="Adam step size"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.1}
            ladder={[0.003, 0.01, 0.03]}
          />
          <NumberField label="data seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
          <div className="w-full">
            <Player controller={playback} stamp={(a) => `step ${run.checkpoints[a]?.step ?? 0}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'step', value: cp ? `${cp.step}${run.done ? '' : ', training…'}` : '…' },
        { label: 'accuracy on unlabelled points', value: percent(cp?.accuracy) },
        { label: 'points above $\\tau$ (last step)', value: percent(cp?.state.maskRate) },
        { label: 'their pseudo-labels correct', value: percent(cp?.state.pseudoAccuracy) },
        {
          label: 'probe confidence',
          value: Number.isFinite(probeConf) ? `${probeConf.toFixed(3)} ${probeConf >= tau ? '≥' : '<'} τ` : '…',
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-[3fr_2fr]">
        <BoundaryMap
          problem={problem}
          grid={MOONS_GRID}
          box={MOONS_BOX}
          values={view?.values ?? null}
          hideUnlabelled={Boolean(view && cp && cp.step > 0)}
          title="pseudo-labels on the plane"
          layers={layers}
          overlay={
            <DraggablePoints
              points={[[px, py]]}
              labels={['probe']}
              colour={t.tab0}
              constrain={IN_BOX}
              onChange={(p) => {
                const q = p[0]
                if (q) set({ px: clampTo(q[0], -1.5, 2.5), py: clampTo(q[1], -1, 1.5) })
              }}
            />
          }
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={480 / PANEL}
          narrowAspect={350 / PANEL}
          build={buildConfidence}
          overlay={
            <DraggableLine
              axis="x"
              value={tau}
              onChange={(x) => set({ tau: Math.round(clampTo(x, 0.5, 0.999) * 1000) / 1000 })}
              min={0.5}
              max={0.999}
              step={0.001}
              label="$\tau$"
              colour={t.tab0}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
