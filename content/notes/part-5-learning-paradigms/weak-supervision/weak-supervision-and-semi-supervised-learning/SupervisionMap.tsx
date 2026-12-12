import { useCallback, useEffect, useMemo } from 'react'
import palette from '@design/palette.json'
import { cartesian, contours, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  GX,
  GY,
  type LabelledSet,
  type SupervisionMapInput,
  type SupervisionMapResult,
  X_RANGE,
  Y_RANGE,
} from '../_shared/supervision-map'
import { useLastResult } from '../_shared/use-last-result'

type View = 'self-training' | 'flipped'
const VIEWS = [
  { value: 'self-training' as View, label: 'self-training' },
  { value: 'flipped' as View, label: 'flipped labels' },
]

const pct = (v: number | undefined) => (v === undefined || !Number.isFinite(v) ? '…' : formatNumber(v))

/**
 * Where self-training's labels sit on a map of supervision settings (the share of training points that carry a label
 * against the share of those labels that are right), beside labels flipped at random, on two moons.
 */
export function SupervisionMap() {
  const t = useTokens()
  const { values, set } = useParams({
    perClass: 3,
    tau: 0.9,
    eta: 0.2,
    seed: 0,
    view: 'self-training' as View,
  })
  const { perClass, tau, eta, seed, view } = values
  const tag = `${perClass}/${tau}/${eta}/${seed}`
  const stages = useMemo(
    () => [
      contentStage<undefined, SupervisionMapResult>({
        name: 'self-training and the two baselines',
        module: 'weak-supervision-and-semi-supervised-learning/supervision-map',
        fn: 'supervisionMapStage',
        input: (): SupervisionMapInput & { tag: string } => ({ perClass, tau, eta, seed, tag }),
      }),
    ],
    [perClass, tau, eta, seed, tag],
  )
  const job = useJob<SupervisionMapResult>({ stages, inputs: [tag] })
  const run = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = run === undefined || run.tag !== tag
  const rounds = useMemo(() => run?.rounds ?? [], [run])

  const walk = usePlayback(Math.max(1, rounds.length), { fps: 60 })
  const { pause, seek } = walk
  useEffect(() => {
    pause()
    seek(0)
  }, [tag, pause, seek])
  const frame = Math.min(walk.frame, Math.max(0, rounds.length - 1))
  const current: LabelledSet | undefined = rounds[frame]
  const shown: LabelledSet | undefined = view === 'flipped' ? run?.noisy : current

  const buildMap = useCallback(
    (fig: Figure) => {
      const path = rounds.map((r) => r.coverage)
      const quality = rounds.map((r) => r.labelAccuracy)
      const noisy = run?.noisy
      const start = rounds[0]
      return cartesian(
        [
          lines(
            path.length > 0
              ? [
                  {
                    name: 'self-training, by round',
                    x: path,
                    y: quality,
                    colour: t.tab2,
                    width: 2,
                    markers: true,
                    opacity: stale ? 0.4 : 1,
                  },
                ]
              : [],
          ),
          points([
            ...(noisy
              ? [
                  {
                    name: 'all labels, flipped at random',
                    x: [noisy.coverage],
                    y: [noisy.labelAccuracy],
                    colour: t.tab3,
                    size: 11,
                  },
                ]
              : []),
            { name: 'all labels, exact', x: [1], y: [1], colour: t.muted, size: 11 },
            ...(current
              ? [
                  {
                    name: 'current round',
                    x: [current.coverage],
                    y: [current.labelAccuracy],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 12,
                  },
                ]
              : []),
            ...(start
              ? [
                  {
                    x: [start.coverage],
                    y: [start.labelAccuracy],
                    symbol: 'none',
                    labels: ['few exact labels'],
                    labelOffset: [8, 14] as [number, number],
                  },
                ]
              : []),
          ]),
        ],
        {
          figure: fig,
          x: { label: 'share of training points with a label', limits: [0, 1.05] },
          y: { label: 'share of those labels that are right', limits: [0.5, 1.03] },
        },
      )
    },
    [rounds, run, current, stale, t],
  )

  const buildData = useCallback(
    (fig: Figure) => {
      if (!run || !shown)
        return cartesian([], {
          figure: fig,
          aspect: 'equal',
          x: { label: 'x₁', limits: X_RANGE },
          y: { label: 'x₂', limits: Y_RANGE },
        })
      const at = (rows: number[]) => ({ x: rows.map((i) => run.x1[i]), y: rows.map((i) => run.x2[i]) })
      const all = run.truth.map((_, i) => i)
      const given = new Set(view === 'flipped' ? [] : run.given)
      const free = all.filter((i) => !given.has(i))
      const none = free.filter((i) => shown.labels[i] < 0)
      const byClass = [0, 1].map((c) => free.filter((i) => shown.labels[i] === c))
      const wrong = free.filter((i) => shown.labels[i] >= 0 && shown.labels[i] !== run.truth[i])
      const layers = [
        ...(shown.field.length > 0
          ? [
              heatmap(shown.field, {
                x: GX,
                y: GY,
                ramp: [
                  ...palette.diverging.negative,
                  palette.diverging.midpoint[t.mode],
                  ...palette.diverging.positive,
                ],
                centre: 0,
                range: [-0.5, 0.5],
                label: 'P(class 1) − ½',
                opacity: 0.45,
              }),
              contours(shown.field, { x: GX, y: GY, levels: [0], colour: t.fg, labels: false, width: 1.5 }),
            ]
          : []),
        points(
          [
            { name: 'no label', ...at(none), colour: t.muted, size: 4, opacity: 0.6 },
            ...byClass.map((rows, c) => ({
              name: view === 'flipped' ? `label ${c}` : `pseudo-label ${c}`,
              ...at(rows),
              colour: c === 0 ? t.tab0 : t.tab1,
              size: 5,
              opacity: 0.7,
            })),
            { name: 'wrong label', ...at(wrong), colour: t.fg, symbol: 'diamond', size: 8 },
            ...[0, 1].map((c) => ({
              name: `exact label ${c}`,
              ...at(run.given.filter((i) => given.has(i) && run.truth[i] === c)),
              colour: c === 0 ? t.tab0 : t.tab1,
              symbol: 'rect',
              size: 11,
            })),
          ].filter((p) => p.x.length > 0),
        ),
      ]
      return cartesian(layers, {
        figure: fig,
        aspect: 'equal',
        x: { label: 'x₁', limits: X_RANGE },
        y: { label: 'x₂', limits: Y_RANGE },
      })
    },
    [run, shown, view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Pseudo-labels on the map of supervision settings"
      caption="Two moons: 300 training points and 1000 test points, with noise 0.12 (omai-engine moons). The base model is a network with ten tanh units (omai-engine mlpClassifier, L-BFGS). Self-training (omai-engine selfTrainingAlgorithm) starts from a few exact labels per class and adds every point whose predicted class probability exceeds τ, round by round. Left: each round's labels as a point on the map, the share of training points that carry a label against the share of those labels that are right; the diamond is the round the player shows. The single point labels every training point and flips each label with probability η; drag the horizontal line to set 1 − η. Right: the training points and the boundary of the network fitted to the labels of the chosen round (or to the flipped labels); squares are the exact labels and ink diamonds are wrong labels. With the defaults self-training ends with 99% of the points labelled, 84% of them correctly, and the network reaches 0.84 test accuracy, no better than the six exact labels alone (0.85). The flipped labels are less accurate (80% right) but train a network to 0.97, because random flips are spread over the plane, while self-training's mistakes are a contiguous region at the tips of the moons that the network reproduces."
      controls={
        <>
          <NumberField
            label="exact labels per class"
            value={perClass}
            onChange={(v) => set({ perClass: v })}
            min={1}
            max={30}
            integer
            ladder={[1, 3, 5, 10, 20]}
            slider={false}
          />
          <NumberField
            label="threshold τ"
            value={tau}
            onChange={(v) => set({ tau: v })}
            min={0.5}
            max={0.999}
            step={0.005}
            ladder={[0.6, 0.8, 0.9, 0.99]}
            slider={false}
          />
          <NumberField
            label="flip probability η"
            value={eta}
            onChange={(v) => set({ eta: v })}
            min={0}
            max={0.45}
            step={0.01}
            slider={false}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={999}
            integer
            slider={false}
          />
          <Choice label="right panel" value={view} options={VIEWS} onChange={(v) => set({ view: v })} width="auto" />
          <div className="w-full">
            <Player controller={walk} stamp={(k) => `round ${k}`} />
          </div>
        </>
      }
      readouts={[
        { label: 'round', value: run ? frame : '…' },
        { label: 'points with a label', value: pct(current?.coverage) },
        { label: 'right among them', value: pct(current?.labelAccuracy) },
        { label: 'test accuracy, this round', value: pct(current?.testAccuracy) },
        { label: 'test accuracy, flipped labels', value: pct(run?.noisy.testAccuracy) },
        {
          label: 'test accuracy, exact labels',
          value: job.phase === 'error' ? 'failed' : pct(run?.clean.testAccuracy),
        },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildMap}
          overlay={
            <DraggableLine
              axis="y"
              value={1 - eta}
              onChange={(v) => set({ eta: Math.round(Math.min(0.45, Math.max(0, 1 - v)) * 100) / 100 })}
              min={0.55}
              max={1}
              step={0.01}
              label="1 − η"
              colour={t.tab3}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildData} />
      </div>
    </FigureFrame>
  )
}
