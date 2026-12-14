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
  useHeldRange,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { type Range, useSlicedRun } from '../_shared/figure-helpers'
import {
  deepSetsRun,
  POOLINGS,
  TEST,
  TEST_MAX,
  TEST_PER_SIZE,
  TRAIN_MAX,
  TRAIN_MIN,
  TRAIN_SETS,
  type Checkpoint,
  type Setup,
  type SetTarget,
} from './deep-sets-run'

const SIZES = Array.from({ length: TEST_MAX }, (_, i) => i + 1)
const TARGETS: { value: SetTarget; label: string }[] = [
  { value: 'sum', label: 'sum of the set' },
  { value: 'max', label: 'maximum of the set' },
  { value: 'variance', label: 'variance of the set' },
]
const slot = (t: Tokens, k: number) => [t.tab0, t.tab1, t.tab2][k] ?? t.fg

/** Whole decades around the positive values, for a log axis. */
function decades(vs: readonly number[]): Range {
  const pos = vs.filter((v) => v > 0 && Number.isFinite(v))
  if (pos.length === 0) return [1e-3, 1]
  return [10 ** Math.floor(Math.log10(Math.min(...pos))), 10 ** Math.ceil(Math.log10(Math.max(...pos)))]
}

/** The range of some values, padded by 5% on each side. */
function padded(vs: readonly number[]): Range {
  const finite = vs.filter(Number.isFinite)
  if (finite.length === 0) return [0, 1]
  const lo = Math.min(...finite)
  const hi = Math.max(...finite)
  const pad = 0.05 * (hi - lo || 1)
  return [lo - pad, hi + pad]
}

/** One φ–ρ network trained with sum, mean and max pooling on sets of 1 to 10 numbers, tested on sets of 1 to 30. */
export function SetPoolingRun() {
  const { values: state, set } = useParams({ target: 'sum' as SetTarget, steps: 300, rate: 0.01, seed: 1, size: 20 })
  const { target, steps, rate, seed, size } = state
  const t = useTokens()
  const setup = useMemo<Setup>(() => ({ target, steps, rate, seed }), [target, steps, rate, seed])
  const run = useSlicedRun(setup, deepSetsRun)
  const last: Checkpoint | undefined = run.checkpoints.at(-1)
  const truth = TEST[size - 1].targets[target]
  const errors = useMemo(() => (last ? POOLINGS.map((q) => last.rmse[q].map((v) => Math.max(v, 1e-5))) : []), [last])
  const errorRange = useHeldRange(decades(errors.flat()), target)
  const scatter = last ? [...truth, ...POOLINGS.flatMap((q) => last.predictions[q][size - 1])] : truth
  const valueRange = useHeldRange(padded(scatter), target)

  const buildErrors = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...errors.map((y, k) => ({
              name: `${POOLINGS[k]} pooling`,
              x: SIZES,
              y,
              colour: slot(t, k),
              markers: true,
            })),
            { x: [TRAIN_MAX, TRAIN_MAX], y: errorRange, colour: t.fg, dash: 'dashed' as const, width: 1 },
          ]),
          // Bottom left of the dashed line: the drag handle and its label sit at the top.
          points([
            {
              x: [TRAIN_MAX],
              y: [errorRange[0]],
              symbol: 'none',
              labels: ['largest training set'],
              labelPosition: 'left',
              labelOffset: [0, -9],
              labelColour: t.fg,
            },
          ]),
        ],
        {
          figure: fig,
          title: 'test error by set size',
          x: { label: 'set size n', limits: [0.5, TEST_MAX + 0.5] },
          y: { label: 'test RMSE', scale: 'log', limits: errorRange },
        },
      ),
    [errors, errorRange, t],
  )
  const buildPredictions = useCallback(
    (fig: Figure) => {
      const [lo, hi] = [Math.min(...truth), Math.max(...truth)]
      return cartesian(
        [
          lines([{ name: 'prediction = truth', x: [lo, hi], y: [lo, hi], colour: t.muted, dash: 'dashed' }]),
          ...(last
            ? [
                points(
                  POOLINGS.map((q, k) => ({
                    name: `${q} pooling`,
                    x: truth,
                    y: last.predictions[q][size - 1],
                    colour: slot(t, k),
                    size: 6,
                  })),
                ),
              ]
            : []),
        ],
        {
          figure: fig,
          title: `predictions on sets of ${size}`,
          aspect: 'equal',
          x: { label: 'true value', limits: valueRange },
          y: { label: 'prediction', limits: valueRange },
        },
      )
    },
    [last, truth, size, valueRange, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Which pooling extrapolates to larger sets"
      controls={
        <>
          <Select label="target" value={target} options={TARGETS} onChange={(v) => set({ target: v })} />
          <NumberField
            label="Adam steps"
            value={steps}
            onChange={(v) => set({ steps: v })}
            min={50}
            max={3000}
            step={1}
            integer
            ladder={[150, 300, 1000]}
          />
          <NumberField
            label="learning rate"
            value={rate}
            onChange={(v) => set({ rate: v })}
            min={1e-4}
            max={0.2}
            log
            ladder={[0.003, 0.01, 0.03]}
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
            label="test set size $n$"
            value={size}
            onChange={(v) => set({ size: v })}
            min={1}
            max={TEST_MAX}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        ...POOLINGS.map((q) => ({
          label: `test RMSE at n = ${size}: ${q} pooling`,
          value: last ? formatNumber(last.rmse[q][size - 1]) : '…',
        })),
        ...POOLINGS.map((q) => ({
          label: `${q}: loss (standardised)`,
          value: last ? formatNumber(last.loss[q]) : '…',
        })),
        { label: 'step', value: last ? `${last.step}${run.done ? '' : ', training…'}` : '…' },
      ]}
      caption={`One network $\\rho(\\mathrm{pool}\\, \\phi(x))$ is trained three times from the same start, once with each pooling, on ${TRAIN_SETS} sets of ${TRAIN_MIN} to ${TRAIN_MAX} numbers drawn uniformly on $[0, 1]$. $\\phi$ maps each number to 16 features through one hidden layer of 16 ReLU units; $\\rho$ maps the pooled 16 features to the prediction through one hidden layer of 16. Targets are standardised for training; errors are in the target's units. Left: the error on fresh sets of each size from 1 to ${TEST_MAX}; one line per pooling, and the dashed ink line marks the largest training size. Right: predictions against true values on ${TEST_PER_SIZE} test sets of the chosen size. Drag the vertical handle on the left plot to choose the test size. The sum is learned by sum pooling and the maximum by max pooling, and both keep working on sets three times larger than any seen in training. The variance is an average, so mean pooling learns it at every size; sum pooling has to divide by $n$ inside $\\rho$ and fails beyond the training sizes. The curves fill in as training runs.`}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={360 / 280}
          build={buildErrors}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={size}
              onChange={(v) => set({ size: Math.min(TEST_MAX, Math.max(1, Math.round(v))) })}
              min={1}
              max={TEST_MAX}
              step={1}
              label={`$n = ${size}$`}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildPredictions} />
      </div>
    </FigureFrame>
  )
}
