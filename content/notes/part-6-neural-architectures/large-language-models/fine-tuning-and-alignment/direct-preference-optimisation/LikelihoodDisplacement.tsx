import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points, referenceLines, columns } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggablePoints,
  FigureFrame,
  inBox,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  Choice,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/hooks'
import type { PreferenceInput, PreferenceRun } from '../_shared/post-training.stage'

/** The unlabelled responses: fixed features φ_k in the plane. */
const OTHERS: readonly (readonly [number, number])[] = [
  [-1.5, 1.2],
  [0, 1.6],
  [-1.6, -0.6],
  [0.2, -1.4],
  [1.8, -1.0],
  [-0.6, 0.2],
]
const OTHER_NAMES = ['A', 'B', 'C', 'D', 'E', 'F']
const NAMES = ['W', 'L', ...OTHER_NAMES]
const K = NAMES.length
/** The reference policy is uniform: θ₀ = 0. */
const THETA0 = [0, 0]
const LOG_REF = Math.log(1 / K)
const SPAN = 2.5
const AT = NAMES.map((_, k) => k)
const LEFT = AT.map((k) => k - 0.2)
const RIGHT = AT.map((k) => k + 0.2)
const TOP = 280
const BOTTOM = 200

type Loss = 'dpo' | 'ipo' | 'simpo'
type Optimiser = 'adam' | 'sgd'
const LOSSES: { value: Loss; label: string }[] = [
  { value: 'dpo', label: 'DPO' },
  { value: 'ipo', label: 'IPO ($\\beta$ is $\\tau$)' },
  { value: 'simpo', label: 'SimPO ($\\gamma = 0$)' },
]
const OPTIMISERS: { value: Optimiser; label: string }[] = [
  { value: 'adam', label: 'Adam' },
  { value: 'sgd', label: 'SGD' },
]
const snap = (v: number) => Number((Math.round(v / 0.05) * 0.05).toFixed(2))

export function LikelihoodDisplacement() {
  const t = useTokens()
  const { values: state, set } = useParams({
    wx: 1.4,
    wy: 0.8,
    lx: 1.1,
    ly: 1.1,
    loss: 'dpo' as Loss,
    beta: 0.1,
    nllWeight: 0,
    optimiser: 'adam' as Optimiser,
    learningRate: 0.01,
    steps: 300,
  })
  const { wx, wy, lx, ly, loss, beta, nllWeight, optimiser, learningRate, steps } = state

  // The toy policy trains in the stage worker; the last finished run stays drawn (faded) while a new one trains.
  const features = useMemo(() => [[wx, wy], [lx, ly], ...OTHERS.map((p) => [p[0], p[1]])], [wx, wy, lx, ly])
  const stages = useMemo(
    () => [
      contentStage<undefined, PreferenceRun>({
        name: 'training',
        module: 'fine-tuning-and-alignment/_shared/post-training',
        fn: 'preference',
        input: (): PreferenceInput => ({
          features,
          theta0: THETA0,
          options: { chosen: 0, rejected: 1, beta, loss, nllWeight, optimiser, learningRate, steps },
        }),
      }),
    ],
    [features, beta, loss, nllWeight, optimiser, learningRate, steps],
  )
  const job = useJob<PreferenceRun>({
    stages,
    inputs: [features, beta, loss, nllWeight, optimiser, learningRate, steps],
  })
  const result = useLastResult(job.result)
  const trace = result?.snapshots
  const stale = job.phase === 'running'

  const run = useMemo(
    () =>
      result && {
        mean: result.mean,
        x: result.snapshots.map((s) => s.step),
        logpChosen: result.snapshots.map((s) => s.logpChosen),
        logpRejected: result.snapshots.map((s) => s.logpRejected),
        margin: result.snapshots.map((s) => s.margin),
        accuracy: result.snapshots.map((s) => s.accuracy),
      },
    [result],
  )

  // The walk-through opens at step 0 for every new run.
  const playback = usePlayback(trace?.length ?? 1, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [trace, pause, seek])
  const step = trace ? Math.min(playback.frame, trace.length - 1) : 0
  const now = trace?.[step]

  const top = useMemo(() => {
    if (!now) return 0
    let best = 0
    now.probs.forEach((p, k) => {
      if (p > now.probs[best]) best = k
    })
    return best
  }, [now])
  const reference = useMemo(() => AT.map(() => 1 / K), [])
  const fade = stale ? 0.4 : 1

  const buildFeatures = useCallback(
    (fig: Figure) => {
      const path = run ? run.mean.slice(0, step + 1) : []
      const here = run?.mean[step]
      return cartesian(
        [
          points([
            {
              name: 'unlabelled responses',
              x: OTHERS.map((p) => p[0]),
              y: OTHERS.map((p) => p[1]),
              labels: OTHER_NAMES,
              colour: t.muted,
              size: 9,
            },
          ]),
          ...(path.length
            ? [
                lines([
                  {
                    name: 'mean feature',
                    x: path.map((m) => m[0]),
                    y: path.map((m) => m[1]),
                    colour: t.fg,
                    width: 1.5,
                    opacity: fade,
                  },
                ]),
              ]
            : []),
          points([
            ...(here ? [{ name: 'mean feature now', x: [here[0]], y: [here[1]], colour: t.fg, size: 7 }] : []),
            { name: 'chosen', x: [wx], y: [wy], labels: ['W, chosen'], colour: t.tab0, size: 9 },
            { name: 'rejected', x: [lx], y: [ly], labels: ['L, rejected'], colour: t.tab1, size: 9 },
          ]),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'feature $\\phi_1$', limits: [-SPAN, SPAN] },
          y: { label: 'feature $\\phi_2$', limits: [-SPAN, SPAN] },
        },
      )
    },
    [run, step, wx, wy, lx, ly, fade, t],
  )

  const buildPolicy = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          columns([
            { x: LEFT, height: reference, width: 0.38, name: '$\\pi_{\\mathrm{ref}}$', colour: t.muted, opacity: 1 },
          ]),
          ...(now
            ? [
                columns([
                  { x: RIGHT, height: now.probs, width: 0.38, name: '$\\pi_\\theta$', colour: t.tab2, opacity: fade },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: {
            label: 'response',
            limits: [-0.5, K - 0.5],
            ticks: { interval: 1 },
            format: (v: number) => (Number.isInteger(v) ? (NAMES[v] ?? '') : ''),
          },
          y: { label: 'probability', limits: [0, 1] },
        },
      ),
    [reference, now, fade, t],
  )

  const buildLogp = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(run
            ? [
                lines([
                  { name: 'logps/chosen', x: run.x, y: run.logpChosen, colour: t.tab0, width: 2, opacity: fade },
                  { name: 'logps/rejected', x: run.x, y: run.logpRejected, colour: t.tab1, width: 2, opacity: fade },
                ]),
              ]
            : []),
          referenceLines({ y: [LOG_REF] }, { colour: t.muted, dash: 'dashed' }),
          referenceLines({ x: [step] }, { colour: t.fg, dash: 'solid' }),
        ],
        { figure: fig, x: { label: 'step', limits: [0, steps] }, y: { label: '$\\log \\pi(y)$' } },
      ),
    [run, step, steps, fade, t],
  )

  const buildRewards = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(run
            ? [
                lines([
                  { name: 'rewards/margins', x: run.x, y: run.margin, colour: t.tab3, width: 2, opacity: fade },
                  { name: 'rewards/accuracies', x: run.x, y: run.accuracy, colour: t.tab4, width: 2, opacity: fade },
                ]),
              ]
            : []),
          referenceLines({ x: [step] }, { colour: t.fg, dash: 'solid' }),
        ],
        { figure: fig, x: { label: 'step', limits: [0, steps] }, y: { label: 'margin, accuracy' } },
      ),
    [run, step, steps, fade, t],
  )

  const count = trace?.length ?? 1
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Likelihood displacement"
      playback={playback}
      caption="A toy policy over eight responses, $\pi_\theta(k) \propto \exp(\theta^\top \phi_k)$, with fixed two-dimensional features $\phi_k$ and a uniform reference ($\theta_0 = 0$), trained on one preference pair: chosen (W) over rejected (L). Top left: the features; drag the chosen and rejected points. The black path is the policy's mean feature $\sum_k \pi_\theta(k) \phi_k$ up to the current step (the dot). Top right: $\pi_{\mathrm{ref}}$ (grey) and $\pi_\theta$ (green) at the current step. Bottom: TRL's metrics, logps/chosen and logps/rejected (left; the dashed line is the reference log-probability, $\log 1/8$), rewards/margins and rewards/accuracies (right). Play the steps. For this policy the gradient of $\log \pi(\text{chosen}) - \log \pi(\text{rejected})$ with respect to $\theta$ is $\phi_{\text{chosen}} - \phi_{\text{rejected}}$, so every loss here moves $\theta$ along that difference. At the defaults the two features are close and their difference points towards E, the response furthest along it. Accuracy is 1 from the first step and the margin grows, while $\log \pi(\text{chosen})$ falls from −2.08 to about −6.5 by step 300 and E, which neither label mentions, takes 0.97 of the probability. Drag rejected to the origin, so that the difference points at chosen itself, and $\log \pi(\text{chosen})$ rises instead, to about −0.2; drag it onto A, where the difference still points at E, and E still takes the mass. With an NLL weight of 0.1 or more, $\log \pi(\text{chosen})$ rises to about −0.8 by step 300, chosen becomes the most probable response and E ends below 0.2. The rejected response, being similar, rises too, and the margin grows about six times more slowly."
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap gap-3">
            <Choice label="loss" value={loss} options={LOSSES} onChange={(v) => set({ loss: v })} />
            <NumberField
              label="$\beta$"
              value={beta}
              onChange={(v) => set({ beta: v })}
              min={0.001}
              max={10}
              log
              ladder={[0.01, 0.1, 0.5, 2]}
            />
            <NumberField
              label="NLL weight on the chosen response"
              value={nllWeight}
              onChange={(v) => set({ nllWeight: v })}
              min={0}
              max={5}
              ladder={[0, 0.1, 0.5, 1]}
            />
            <Choice label="optimiser" value={optimiser} options={OPTIMISERS} onChange={(v) => set({ optimiser: v })} />
            <NumberField
              label="learning rate"
              value={learningRate}
              onChange={(v) => set({ learningRate: v })}
              min={0.0001}
              max={10}
              log
              ladder={[0.003, 0.01, 0.03, 0.1, 1]}
            />
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={2000}
              integer
              ladder={[100, 300, 1000]}
            />
          </div>
          <Player
            controller={playback}
            stamp={(s) =>
              stale && !trace
                ? `training… ${Math.round(job.progress * 100)}%`
                : s === 0
                  ? 'start: the reference policy'
                  : `step ${s} of ${count - 1}`
            }
          />
        </div>
      }
      readouts={
        now
          ? [
              { label: 'loss', value: formatNumber(now.loss) },
              { label: 'logps/chosen', value: formatNumber(now.logpChosen) },
              { label: 'logps/rejected', value: formatNumber(now.logpRejected) },
              { label: 'rewards/margins', value: formatNumber(now.margin) },
              { label: 'rewards/accuracies', value: formatNumber(now.accuracy) },
              { label: '$\\mathrm{KL}(\\pi_\\theta \\,\\|\\, \\pi_{\\mathrm{ref}})$', value: formatNumber(now.kl) },
              { label: 'most probable response', value: `${NAMES[top]} (${formatNumber(now.probs[top])})` },
            ]
          : [{ label: 'training', value: `${Math.round(job.progress * 100)}%` }]
      }
    >
      <div className="flex flex-col gap-3">
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart
            aspect={360 / TOP}
            narrowAspect={1.1}
            build={buildFeatures}
            overlay={
              <DraggablePoints
                points={[
                  [wx, wy],
                  [lx, ly],
                ]}
                constrain={inBox([-SPAN, SPAN], [-SPAN, SPAN])}
                colour={(i) => (i === 0 ? t.tab0 : t.tab1)}
                labels={['chosen', 'rejected']}
                onChange={(pts) => {
                  const [w, l] = pts
                  if (w && l) set({ wx: snap(w[0]), wy: snap(w[1]), lx: snap(l[0]), ly: snap(l[1]) })
                }}
              />
            }
          />
          <ResponsiveChart aspect={360 / TOP} narrowAspect={1.3} build={buildPolicy} />
        </div>
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <ResponsiveChart aspect={360 / BOTTOM} narrowAspect={1.6} build={buildLogp} />
          <ResponsiveChart aspect={360 / BOTTOM} narrowAspect={1.6} build={buildRewards} />
        </div>
      </div>
    </FigureFrame>
  )
}
