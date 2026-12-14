import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  ControlPanel,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  Readouts,
  ResponsiveChart,
  useJob,
  usePlayback,
  useParams,
  useTokens,
  useSettled,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import palette from '@design/palette.json'
import { contentStage } from '@/workers/stage'
import { densityAt, forward, meanAt, mixtureAt, network, normalisedDensityGrid } from './mdn'
import type { MdnRun, MdnRunInput } from './mdn-run.stage'

const X_RANGE: [number, number] = [-0.15, 1.15]
const T_RANGE: [number, number] = [-0.1, 1.1]
const G = 91

const grid = (lo: number, hi: number, n: number) => Array.from({ length: n }, (_, i) => lo + ((hi - lo) * i) / (n - 1))

const XS = grid(...X_RANGE, G)
const TS = grid(...T_RANGE, G)
const BRANCH_T = grid(0, 1, 201)
const BRANCHES = { x: BRANCH_T.map(forward), y: BRANCH_T }

function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

export function MdnExplorer() {
  const tk = useTokens()
  const { values, set } = useParams({
    components: 3,
    width: 20,
    steps: 1000,
    noise: 0.05,
    probeX: 0.5,
  })
  const { components, width, steps, noise, probeX } = values

  const latest = useMemo<MdnRunInput>(() => ({ noise, components, width, steps }), [noise, components, width, steps])
  const settled = useSettled(latest, 250)
  const stages = useMemo(
    () => [
      contentStage<undefined, MdnRun>({
        name: 'training',
        module: 'mixture-density-networks/mdn-run',
        fn: 'mdnRun',
        input: () => settled,
      }),
    ],
    [settled],
  )
  const job = useJob<MdnRun>({ stages, inputs: [settled] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || JSON.stringify(run.input) !== JSON.stringify(latest)
  const checkpoints = run?.checkpoints ?? []

  const pb = usePlayback(Math.max(1, checkpoints.length), { fps: 60 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const shot = checkpoints[Math.min(pb.frame, checkpoints.length - 1)]

  // Both networks evaluated at the shown checkpoint: the density map, the modes, the mean curve and the probe's slice.
  const evaluation = useMemo(() => {
    if (!run || !shot) return null
    const K = run.input.components
    const mdn = network('mixture', K, run.input.width)
    const mix = mixtureAt(mdn, shot.mixture, XS, run.std, K)
    const z = normalisedDensityGrid(mix, TS)
    const modes = { x: [] as number[], y: [] as number[] }
    for (let j = 0; j < G; j += 2) {
      for (let k = 0; k < K; k++) {
        if (mix.weights[j][k] > 0.05) {
          modes.x.push(XS[j])
          modes.y.push(mix.means[j][k])
        }
      }
    }
    const mean = meanAt(network('mean', K, run.input.width), shot.mean, XS, run.std)
    return { z, modes, mean, mdn, K }
  }, [run, shot])

  const slice = useMemo(() => {
    if (!run || !shot || !evaluation) return null
    const m = mixtureAt(evaluation.mdn, shot.mixture, [probeX], run.std, evaluation.K)
    const p = densityAt(m.weights[0], m.means[0], m.scales[0], TS)
    const top = Math.max(...p) || 1
    return p.map((v) => v / top)
  }, [run, shot, evaluation, probeX])

  const surface = useMemo(
    () =>
      evaluation
        ? heatmap(evaluation.z, { x: XS, y: TS, ramp: palette.sequential, range: [0, 1], label: '$p(t \\mid x)$' })
        : null,
    [evaluation],
  )
  const opacity = stale ? 0.4 : 1

  const buildMain = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(surface ? [surface] : []),
          lines([
            {
              name: 'noise-free branches $x = t + 0.3 \\sin(2\\pi t)$',
              ...BRANCHES,
              colour: tk.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
          ...(run
            ? [points([{ name: 'training samples', x: run.data.x, y: run.data.t, colour: tk.tab0, size: 5 }])]
            : []),
          ...(evaluation
            ? [
                lines([
                  {
                    name: 'squared-error network $\\mathbb{E}[t \\mid x]$',
                    x: XS,
                    y: evaluation.mean,
                    colour: tk.tab1,
                    opacity,
                  },
                ]),
                ...(evaluation.modes.x.length > 0
                  ? [
                      points([
                        {
                          name: 'MDN component means (weight > 0.05)',
                          ...evaluation.modes,
                          colour: tk.tab2,
                          symbol: 'diamond' as const,
                          size: 9,
                          opacity,
                        },
                      ]),
                    ]
                  : []),
              ]
            : []),
        ],
        {
          figure: fig,
          aspect: 'equal',
          x: { label: 'input $x$', limits: X_RANGE },
          y: { label: 'target $t$', limits: T_RANGE },
        },
      ),
    [surface, run, evaluation, opacity, tk],
  )
  const buildSlice = useCallback(
    (fig: Figure) =>
      cartesian(
        slice
          ? [
              lines([
                { name: 'conditional density $p(t \\mid x_0)$', x: TS, y: slice, colour: tk.tab2, width: 2.5, opacity },
              ]),
            ]
          : [],
        {
          figure: fig,
          x: { label: 'target $t$', limits: T_RANGE },
          y: { label: 'conditional density $p(t \\mid x_0)$', limits: [0, 1.1] },
        },
      ),
    [slice, opacity, tk],
  )

  const training = job.phase === 'running' ? `training… ${Math.round(100 * job.progress)}%` : null

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A mixture density network against a squared-error network"
      purpose="On an inverse problem with several values of t for one x, a network trained on squared error predicts one value, the conditional mean E[t | x]. A mixture density network predicts the whole conditional density p(t | x), with one peak per branch."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="Problem and networks" columns={3} collapsible={false}>
            <NumberField
              label="Mixture components $K$"
              value={components}
              onChange={(v) => set({ components: v })}
              min={1}
              max={6}
              step={1}
              integer
              ladder={[1, 2, 3, 5]}
            />
            <NumberField
              label="Hidden width"
              value={width}
              onChange={(v) => set({ width: v })}
              min={8}
              max={64}
              step={4}
              integer
              ladder={[12, 20, 32]}
            />
            <NumberField
              label="Noise level $\sigma$"
              value={noise}
              onChange={(v) => set({ noise: v })}
              min={0.02}
              max={0.15}
              step={0.01}
            />
            <NumberField
              label="Training steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={300}
              max={2000}
              step={100}
              integer
              ladder={[500, 1000, 1500]}
            />
          </ControlPanel>
          <Player
            controller={pb}
            stamp={(k) => training ?? `step ${checkpoints[k]?.step ?? 0} of ${run?.input.steps ?? steps}`}
          />
        </div>
      }
      caption="Left: training pairs (points) drawn as $t$ uniform on $[0, 1]$ and $x = t + 0.3 \sin(2\pi t)$ plus Gaussian noise, the noise-free branches (dashed), the squared-error network's prediction $\mathbb{E}[t \mid x]$ (line), and the mixture density network's $p(t \mid x)$ as a heat map, each column scaled to peak at 1, with the means of components of weight above 0.05 (diamonds). Between $x \approx 0.41$ and $x \approx 0.59$ three values of $t$ give the same $x$. Drag the vertical line $x_0$ to read $p(t \mid x_0)$ on the right. Both networks have one tanh hidden layer of the given width and train by full-batch Adam (rate 0.01); the player replays training from step 0."
    >
      <div className="grid gap-2 md:grid-cols-[1.4fr_1fr]">
        <ResponsiveChart
          className="min-w-0"
          aspect={1.3 / 1.2}
          build={buildMain}
          overlay={
            <DraggableLine
              colour={tk.tab3}
              axis="x"
              value={probeX}
              onChange={(v) => set({ probeX: Math.min(X_RANGE[1], Math.max(X_RANGE[0], v)) })}
              min={X_RANGE[0]}
              max={X_RANGE[1]}
              label="x₀"
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={0.8} build={buildSlice} />
      </div>
      <div className="mt-3 grid gap-3 sm:grid-cols-2">
        <div>
          <div className="mb-1 text-xs text-muted-foreground">Training</div>
          <Readouts
            items={[
              { label: 'step', value: training ?? `${shot?.step ?? 0} / ${run?.input.steps ?? steps}` },
              { label: 'MDN negative log-likelihood', value: shot ? formatNumber(shot.nll) : '…' },
              { label: 'squared-error network MSE', value: shot ? formatNumber(shot.mse) : '…' },
            ]}
          />
        </div>
        <div>
          <div className="mb-1 text-xs text-muted-foreground">Probe</div>
          <Readouts
            items={[
              { label: 'probe $x_0$', value: formatNumber(probeX) },
              { label: 'components K', value: `${components}` },
            ]}
          />
        </div>
      </div>
    </FigureFrame>
  )
}
