import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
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
  SPARSE_METHODS,
  SWEEP_ETAS,
  featureErrors,
  fitStream,
  halves,
  sparseStream,
  sweepStream,
  type SgdSchedule,
} from '../_shared/sparse-features'

const FEATURES = 20
const EXPONENT = 1.3
/** Floor for errors on the log axes. */
const FLOOR = 1e-3

const SCHEDULES: { value: SgdSchedule; label: string }[] = [
  { value: 'decay', label: '$\\eta/\\sqrt{1 + t}$' },
  { value: 'constant', label: 'constant $\\eta$' },
]

/** Snap a dragged step size to two significant figures inside the sweep's range. */
const snap = (v: number) => {
  const c = Math.min(3, Math.max(0.003, v))
  return Number(c.toPrecision(2))
}

/** Per-feature error of SGD, AdaGrad and RMSProp on a stream of sparse features, and its dependence on the step size. */
export function SparseFeatures() {
  const t = useTokens()
  const { values, set } = useParams({
    eta: 0.3,
    schedule: 'decay' as SgdSchedule,
    examples: 1000,
    noise: 0.3,
    seed: 1,
  })
  const colour = useMemo(() => ({ sgd: t.tab1, adagrad: t.tab4, rmsprop: t.tab5 }), [t])

  const stream = useMemo(
    () =>
      sparseStream({
        features: FEATURES,
        examples: values.examples,
        noise: values.noise,
        exponent: EXPONENT,
        seed: values.seed,
      }),
    [values.examples, values.noise, values.seed],
  )
  const sweep = useMemo(() => sweepStream(stream, values.schedule), [stream, values.schedule])
  const runs = useMemo(
    () =>
      SPARSE_METHODS.map((m) => {
        const errors = featureErrors(stream, fitStream(stream, m.id, values.eta, values.schedule))
        return { ...m, errors, ...halves(errors) }
      }),
    [stream, values.eta, values.schedule],
  )

  const buildFeatures = useCallback(
    (fig: Figure) =>
      cartesian(
        runs
          .filter((r) => r.errors.every(Number.isFinite))
          .map((r) =>
            points([
              {
                name: r.label,
                x: stream.counts.map((c) => Math.max(c, 1)),
                y: r.errors.map((e) => Math.max(e, FLOOR)),
                colour: colour[r.id],
              },
            ]),
          ),
        {
          figure: fig,
          x: { label: 'examples containing the feature', scale: 'log', limits: [1, values.examples] },
          y: { label: '$|w_j - w_j^*|$ after one pass', scale: 'log', limits: [FLOOR, 10] },
        },
      ),
    [runs, stream, values.examples, colour],
  )

  const buildSweep = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            SPARSE_METHODS.flatMap((m) => [
              {
                name: `${m.label}, rare half`,
                x: SWEEP_ETAS,
                y: sweep[m.id].rare.map((e) => (Number.isFinite(e) ? Math.min(Math.max(e, FLOOR), 10) : NaN)),
                colour: colour[m.id],
              },
              {
                name: `${m.label}, frequent half`,
                x: SWEEP_ETAS,
                y: sweep[m.id].frequent.map((e) => (Number.isFinite(e) ? Math.min(Math.max(e, FLOOR), 10) : NaN)),
                colour: colour[m.id],
                dash: 'dashed' as const,
              },
            ]),
          ),
        ],
        {
          figure: fig,
          x: { label: 'step size $\\eta$', scale: 'log', limits: [0.003, 3] },
          y: { label: 'mean error', scale: 'log', limits: [0.01, 10] },
        },
      ),
    [sweep, colour],
  )

  const value = (e: number) => (Number.isFinite(e) ? formatNumber(e) : 'diverged')

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Rare features under one global step size and under per-coordinate steps"
      caption={`A linear model with ${FEATURES} binary features is fitted to a stream of ${values.examples} examples, one example per step, starting from $\\mathbf{w} = \\mathbf{0}$. Feature $j$ appears in an example with probability $\\min(1, 0.8\\, j^{-${EXPONENT}})$, so the first feature is in most examples and the last in about 1 in 60; the target is $\\mathbf{w}^{*\\top} \\mathbf{x}$ plus Gaussian noise of standard deviation ${values.noise}, with $\\mathbf{w}^*$ drawn from $\\mathcal{N}(0, 1)$. Every method is the engine's update rule. Left: each feature's final error against how often it appeared, at step size $\\eta$. Right: the mean error over the ten rarer features (solid) and the ten more frequent ones (dashed) against $\\eta$, for one pass of each method; drag the line to change $\\eta$. With the same $1/\\sqrt{t}$ decay, AdaGrad divides each coordinate by its own accumulated gradient, so the rare features keep large steps that SGD's global schedule has already shrunk. RMSProp's steps never shrink, so at large $\\eta$ it hovers and its error grows.`}
      controls={
        <>
          <NumberField
            label="step size $\eta$"
            value={values.eta}
            onChange={(v) => set({ eta: v })}
            min={0.003}
            max={3}
            log
            ladder={[0.01, 0.03, 0.1, 0.3, 1, 3]}
          />
          <Select
            label="SGD schedule"
            value={values.schedule}
            options={SCHEDULES}
            onChange={(v) => set({ schedule: v })}
          />
          <NumberField
            label="examples"
            value={values.examples}
            onChange={(v) => set({ examples: v })}
            min={100}
            max={5000}
            integer
            ladder={[300, 1000, 3000]}
          />
          <NumberField
            label="noise"
            value={values.noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={2}
            step={0.05}
            ladder={[0, 0.1, 0.3, 1]}
          />
          <NumberField label="seed" value={values.seed} onChange={(v) => set({ seed: v })} min={0} max={999} integer />
        </>
      }
      readouts={runs.flatMap((r) => [
        { label: `${r.label}: rare-half error`, value: value(r.rare) },
        { label: `${r.label}: frequent-half error`, value: value(r.frequent) },
      ])}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={720 / 480} build={buildFeatures} />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 480}
          build={buildSweep}
          overlay={
            <DraggableLine
              axis="x"
              value={values.eta}
              onChange={(v) => set({ eta: snap(v) })}
              min={0.003}
              max={3}
              label="η"
              colour={t.tab0}
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
