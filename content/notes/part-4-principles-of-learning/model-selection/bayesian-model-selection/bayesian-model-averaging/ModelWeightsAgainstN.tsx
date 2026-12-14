import { useCallback, useMemo, useState } from 'react'
import { cartesian, lines } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useTokens,
  useHeldRange,
  Select,
} from 'omai-render/react'
import { contentStage } from '@/workers/stage'
import { fmt, type Target } from '../_shared/blr'
import {
  CANDIDATES,
  SIZES,
  type Rule,
  type WeightsInput,
  type WeightsRow,
  type WeightsStudy,
} from '../_shared/model-weights.stage'

const LOG_SIZES = SIZES.map(Math.log10)
const TRUTHS: { value: Target; label: string }[] = [
  { value: 'cubic', label: 'cubic x³ − x (degree 3 is true)' },
  { value: 'sine', label: 'sin(πx) (no candidate is true)' },
]
const WEIGHTS: { value: Rule; label: string }[] = [
  { value: 'bma', label: 'BMA (evidence)' },
  { value: 'pseudo', label: 'pseudo-BMA (PSIS-LOO)' },
  { value: 'pseudoPlus', label: 'pseudo-BMA+ (Bayesian bootstrap)' },
]
const N_AXIS = {
  label: 'log₁₀ data points n',
  limits: [LOG_SIZES[0] - 0.05, LOG_SIZES[LOG_SIZES.length - 1] + 0.05] as [number, number],
}
const WEIGHT_AXIS = { label: 'model weight', limits: [0, 1] as [number, number] }

/** The last result a job finished with, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/**
 * Posterior model probabilities (or pseudo-BMA weights) and stacking weights of three polynomial regressions as the
 * sample grows, when one candidate generated the data and when none did, beside each candidate's held-out log
 * predictive density per point.
 */
export function ModelWeightsAgainstN() {
  const tk = useTokens()
  const [target, setTarget] = useState<Target>('sine')
  const [rule, setRule] = useState<Rule>('bma')
  const [noise, setNoise] = useState(0.2)
  const [alpha, setAlpha] = useState(1)
  const [seed, setSeed] = useState(1)
  const [logN, setLogN] = useState(Math.log10(64))
  const stages = useMemo(
    () => [
      contentStage<undefined, WeightsStudy>({
        name: 'fitting',
        module: 'bayesian-model-selection/_shared/model-weights',
        fn: 'modelWeights',
        input: (): WeightsInput => ({ target, noise, alpha, seed }),
      }),
    ],
    [target, noise, alpha, seed],
  )
  const job = useJob<WeightsStudy>({ stages, inputs: [stages] })
  const study = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'
  const rows = useMemo(() => study?.rows ?? [], [study])
  const j = LOG_SIZES.reduce((b, l, i) => (Math.abs(l - logN) < Math.abs(LOG_SIZES[b] - logN) ? i : b), 0)
  const r: WeightsRow | undefined = rows[j]
  const made = study?.input
  const key = made === undefined ? '' : `${made.target}/${made.noise}/${made.alpha}/${made.seed}`
  const heldRange = useHeldRange(padRange(extentOf(rows.flatMap((row) => row.heldOut)) ?? [-1, 0], 0.05), key)
  const best = r === undefined ? -1 : r.heldOut.reduce((b, x, i) => (x > r.heldOut[b] ? i : b), 0)
  const ruleLabel = WEIGHTS.find((w) => w.value === rule)?.label ?? ''
  const panel = useCallback(
    (of: (row: WeightsRow) => readonly number[], title: string, y: { label: string; limits: [number, number] }) =>
      (fig: Figure) =>
        cartesian(
          [
            lines(
              CANDIDATES.map((d, k) => ({
                name: `degree ${d}`,
                x: rows.length ? LOG_SIZES : [],
                y: rows.map((row) => of(row)[k]),
                colour: [tk.tab0, tk.tab1, tk.tab2][k],
                opacity: stale ? 0.4 : 1,
              })),
            ),
          ],
          { figure: fig, title, x: N_AXIS, y },
        ),
    [rows, stale, tk],
  )
  const buildRule = useMemo(() => panel((row) => row.w[rule], ruleLabel, WEIGHT_AXIS), [panel, rule, ruleLabel])
  const buildStacking = useMemo(() => panel((row) => row.stacking, 'stacking (PSIS-LOO)', WEIGHT_AXIS), [panel])
  const buildHeldOut = useMemo(
    () =>
      panel((row) => row.heldOut, 'truth: held-out log density', {
        label: 'held-out log density per point',
        limits: [heldRange[0], heldRange[1]],
      }),
    [panel, heldRange],
  )
  const handle = (
    <DraggableLine
      colour={tk.tab3}
      axis="x"
      value={LOG_SIZES[j]}
      onChange={(x) => setLogN(Math.max(LOG_SIZES[0], Math.min(LOG_SIZES[LOG_SIZES.length - 1], x)))}
      min={LOG_SIZES[0]}
      max={LOG_SIZES[LOG_SIZES.length - 1]}
      label="n"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Model weights as the data grow"
      caption="Three Bayesian polynomial regressions, of degree 1 (blue), 3 (orange) and 5 (green), each with a $\mathcal{N}(0, 1/\alpha)$ prior on its coefficients and the noise known, fitted to the first $n$ points of one growing sample. Left: the weight of each model, chosen with the weights menu: by BMA (proportional to the evidence, with equal prior probabilities), by pseudo-BMA (proportional to exp of the PSIS-LOO elpd) or by pseudo-BMA+ (pseudo-BMA averaged over 1,000 Bayesian-bootstrap replicates of the elpd). Middle: the stacking weights, which maximise the PSIS-LOO log score of the mixture of the three predictive distributions. Right: the truth the weights should follow, each model's log predictive density per point on 2,000 fresh points. When the cubic generated the data, BMA moves towards degree 3, the simplest true model, even though degree 5 contains it; the pseudo-BMA weights keep a share on degree 5, which predicts almost as well. When the truth is a sine, no candidate is right, but degree 5 predicts best at large $n$, and every rule, stacking included, ends with nearly all its weight on it. Drag the vertical line to read one sample size."
      controls={
        <>
          <Select label="true regression function" value={target} options={TRUTHS} onChange={setTarget} />
          <Select label="weights" value={rule} options={WEIGHTS} onChange={setRule} />
          <NumberField
            label="noise σ (known to the models)"
            value={noise}
            onChange={setNoise}
            min={0.05}
            max={1}
            step={0.05}
          />
          <NumberField
            label="prior precision α of each weight"
            value={alpha}
            onChange={setAlpha}
            min={0.001}
            max={100}
            log
            ladder={[0.01, 0.1, 1, 10]}
          />
          <NumberField label="dataset" value={seed} onChange={setSeed} min={1} max={999} integer />
          <NumberField
            label="log₁₀ n shown"
            value={logN}
            onChange={setLogN}
            min={LOG_SIZES[0]}
            max={LOG_SIZES[LOG_SIZES.length - 1]}
            step={0.01}
          />
        </>
      }
      readouts={[
        { label: 'n', value: `${SIZES[j]}` },
        ...CANDIDATES.map((d, k) => ({
          label: `degree ${d}: ${ruleLabel} / stacking / held-out log density`,
          value: r === undefined ? '—' : `${fmt(r.w[rule][k])} / ${fmt(r.stacking[k])} / ${fmt(r.heldOut[k])}`,
        })),
        { label: 'best held-out model', value: r === undefined ? '—' : `degree ${CANDIDATES[best]}` },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.95}
          build={buildRule}
          overlay={handle}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.95}
          build={buildStacking}
          overlay={handle}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.95}
          build={buildHeldOut}
          overlay={handle}
        />
      </div>
    </FigureFrame>
  )
}
