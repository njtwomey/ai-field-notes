/**
 * Differential privacy (omai-engine/learn): the error of a private share against ε for the Laplace and analytic
 * Gaussian mechanisms and for randomised response; the total ε of many Gaussian releases under sequential, advanced
 * and Rényi accounting, with subsampling; and DP-SGD training a small MLP across noise multipliers, test accuracy
 * against the ε spent. The heavy work runs in `privacy.worker.ts` (`privacy-study.ts`).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { analyticGaussianScale } from 'omai-engine/learn'
import { cartesian, histogram, lines, points, referenceLines, type Curve } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  ControlPanel,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  useJob,
  useParams,
  usePlayback,
  useTokens,
  useHeldRange,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot } from '@lab/kit/plot/data'
import {
  MECHANISMS,
  type CompositionCurves,
  type CompositionInput,
  type DpInput,
  type DpRun,
  type DpSetup,
  type DrawsInput,
  type SweepInput,
} from './privacy-study'

const fmt = (v: number, digits = 3) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '∞')
const logGrid = (a: number, b: number, m: number) => Array.from({ length: m }, (_, i) => a * (b / a) ** (i / (m - 1)))
const createWorker = () => new Worker(new URL('./privacy.worker.ts', import.meta.url), { type: 'module' })

/** Keep the last finished value while a new one runs. */
function useLastResult<R>(result: R | undefined, initial: R): R {
  const [held, setHeld] = useState(initial)
  if (result !== undefined && result !== held) setHeld(result)
  return result ?? held
}

/** A worker job of one stage: rerun whenever its inputs change, the last result held while a new one runs. */
function useWorkerJob<I, R>(name: string, input: I | null, inputs: readonly unknown[], initial: R) {
  const stages = useMemo(
    () => [workerStage<unknown, R>({ name, createWorker, input: () => input })],
    // eslint-disable-next-line react-hooks/exhaustive-deps -- the job's identity is its inputs
    inputs,
  )
  const job = useJob<R>({ stages, inputs, active: input !== null })
  const value = useLastResult(job.phase === 'done' ? job.result : undefined, initial)
  return { value, stale: job.phase === 'running', job }
}

const pos = (xs: readonly number[]) => xs.filter((x) => Number.isFinite(x) && x > 0)
const logRange = (xs: readonly number[]): [number, number] => {
  const p = pos(xs)
  if (p.length === 0) return [1e-3, 1]
  return [Math.min(...p) / 1.5, Math.max(...p) * 1.5]
}

// ── 1 · ε against utility ────────────────────────────────────────────────────────────────────────────────────────────

const EPS = logGrid(0.05, 10, 16)
const NO_SWEEP: number[][] = MECHANISMS.map(() => [])

export function UtilitySpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({ n: 1000, share: 0.3, epsilon: 1, delta: 1e-5, releases: 300 })
  const n = Math.max(10, Math.round(v.n))
  const releases = Math.max(20, Math.round(v.releases))
  const { share, epsilon, delta } = v
  const survey = { n, share, delta, releases }
  const sweep = useWorkerJob<SweepInput, number[][]>(
    'releasing at every ε',
    { kind: 'sweep', ...survey, eps: EPS },
    [n, share, delta, releases],
    NO_SWEEP,
  )
  const draws = useWorkerJob<DrawsInput, number[][]>(
    'releasing at the chosen ε',
    { kind: 'draws', ...survey, epsilon },
    [n, share, delta, releases, epsilon],
    NO_SWEEP,
  )
  const truth = Math.round(share * n) / n
  const laplaceSd = useMemo(() => EPS.map((e) => Math.SQRT2 / n / e), [n])
  const gaussSd = useMemo(
    () => EPS.map((e) => analyticGaussianScale({ sensitivity: 1 / n, epsilon: e, delta })),
    [n, delta],
  )
  const rmseRange = useHeldRange(logRange([...sweep.value.flat(), ...laplaceSd, ...gaussSd]), `${n}-${delta}`)
  const buildRmse = useCallback(
    (fig: Figure) => {
      const curves: Curve[] = [
        ...MECHANISMS.map((name, m): Curve => ({
          name,
          x: EPS,
          y: sweep.value[m] ?? [],
          colour: slot(tk, m),
          markers: true,
          opacity: sweep.stale ? 0.4 : 1,
        })),
        { name: 'Laplace sd √2/(nε)', x: EPS, y: laplaceSd, colour: slot(tk, 0), dash: 'dashed', width: 1 },
        { name: 'Gaussian σ', x: EPS, y: gaussSd, colour: slot(tk, 1), dash: 'dashed', width: 1 },
      ]
      return cartesian([lines(curves), referenceLines({ x: [{ value: epsilon, label: 'ε' }] }, { dash: 'dashed' })], {
        figure: fig,
        x: { label: 'privacy budget ε', scale: 'log', limits: [0.01, 10] },
        y: { label: 'RMSE of the released share', scale: 'log', limits: rmseRange },
      })
    },
    [sweep.value, sweep.stale, laplaceSd, gaussSd, epsilon, rmseRange, tk],
  )
  const drawsAll = draws.value.flat()
  const valueRange = useHeldRange(
    drawsAll.length ? [Math.min(truth, ...drawsAll), Math.max(truth, ...drawsAll)] : [0, 1],
    `${n}-${share}-${epsilon}-${delta}`,
  )
  const buildDraws = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...MECHANISMS.flatMap((name, m) => {
            const vals = draws.value[m] ?? []
            return vals.length
              ? [
                  histogram(vals, {
                    bins: 30,
                    range: valueRange,
                    density: true,
                    name,
                    colour: slot(tk, m),
                    opacity: draws.stale ? 0.25 : 0.5,
                  }),
                ]
              : []
          }),
          referenceLines({ x: [{ value: truth, label: 'truth' }] }, { colour: tk.fg, dash: 'solid' }),
        ],
        {
          figure: fig,
          x: { label: `released share at ε = ${fmt(epsilon)}`, limits: valueRange },
          y: { label: 'density' },
        },
      ),
    [draws.value, draws.stale, truth, valueRange, epsilon, tk],
  )
  const rmseAt = (m: number) => {
    const d = draws.value[m] ?? []
    return d.length ? Math.sqrt(d.reduce((a, x) => a + (x - truth) ** 2, 0) / d.length) : Number.NaN
  }
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Privacy costs accuracy: error against ε"
      purpose="Each mechanism adds noise scaled to how much one person can change the answer divided by ε, so halving ε doubles the error; a central curator adding noise once to the mean beats randomised response, where every person randomises their own answer, by a factor of order √n."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · survey" columns={2}>
            <NumberField
              label="people n"
              value={n}
              onChange={(x) => set({ n: x })}
              min={10}
              max={100000}
              step={10}
              integer
            />
            <NumberField
              label="true share of yes"
              value={share}
              onChange={(x) => set({ share: x })}
              min={0.05}
              max={0.95}
              step={0.01}
            />
          </ControlPanel>
          <ControlPanel title="2 · privacy" columns={3}>
            <NumberField
              label="ε shown below"
              value={epsilon}
              onChange={(x) => set({ epsilon: x })}
              min={0.01}
              max={10}
              step={0.05}
            />
            <NumberField
              label="δ (Gaussian)"
              value={delta}
              onChange={(x) => set({ delta: x })}
              min={1e-9}
              max={0.1}
              step={1e-6}
            />
            <NumberField
              label="releases per ε"
              value={releases}
              onChange={(x) => set({ releases: x })}
              min={20}
              max={5000}
              step={10}
              integer
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        ...MECHANISMS.map((name, m) => ({ label: `${name} RMSE at ε = ${fmt(epsilon)}`, value: fmt(rmseAt(m)) })),
        { label: 'analytic Gaussian σ', value: fmt(analyticGaussianScale({ sensitivity: 1 / n, epsilon, delta })) },
      ]}
      caption={`A survey of ${n} yes/no answers with true share ${fmt(truth)}. Laplace and analytic Gaussian (at δ = ${delta}) release the share once with noise calibrated to its sensitivity 1/n; randomised response flips each answer with probability 1/(1 + e^ε) and debiases the average. Left: the RMSE over ${releases} seeded releases at each ε (lines) and the noise standard deviation the calibration predicts (dashed, central mechanisms). Right: the released values at the ε chosen above, with the truth (ink). Both run in a worker; the previous result stays faint until the new one lands.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-[55fr_45fr]">
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildRmse} />
        <ResponsiveChart className="min-w-0" aspect={1.06} build={buildDraws} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · Composition ──────────────────────────────────────────────────────────────────────────────────────────────────

const KS = logGrid(1, 10000, 25).map(Math.round)
const NO_CURVES: CompositionCurves = { sequential: [], advanced: [], rdpFull: [], rdp: [] }

export function CompositionSpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({ sigma: 10, q: 0.01, delta: 1e-5 })
  const { sigma, q, delta } = v
  const curves = useWorkerJob<CompositionInput, CompositionCurves>(
    'accounting',
    { kind: 'composition', sigma, q, delta, ks: KS },
    [sigma, q, delta],
    NO_CURVES,
  )
  const c = curves.value
  const series: { key: keyof CompositionCurves; name: string; slot: number; width?: number }[] = [
    { key: 'sequential', name: 'sequential k·ε₀', slot: 0 },
    { key: 'advanced', name: 'advanced composition', slot: 1 },
    { key: 'rdpFull', name: 'Rényi DP (full data)', slot: 3 },
    { key: 'rdp', name: `Rényi DP, subsampled q = ${q}`, slot: 4, width: 3 },
  ]
  const epsRange = useHeldRange(
    logRange([...c.sequential, ...c.advanced, ...c.rdpFull, ...c.rdp]),
    `${sigma}-${q}-${delta}`,
  )
  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            series.map((s) => ({
              name: s.name,
              x: KS,
              y: c[s.key],
              colour: slot(tk, s.slot),
              width: s.width ?? 2,
              opacity: curves.stale ? 0.4 : 1,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'releases k', scale: 'log', limits: [1, 10000] },
          y: { label: `total ε at δ = ${delta}`, scale: 'log', limits: epsRange },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- series is made of q
    [c, curves.stale, epsRange, delta, q, tk],
  )
  const at = (xs: readonly number[], k: number) => xs[KS.indexOf(k)] ?? Number.NaN
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Composition: how ε grows with the number of releases"
      purpose="Privacy losses add up over releases, but the plain sum k·ε₀ is pessimistic: advanced composition trades a √k term against a kε₀² one, so it helps only for many cheap releases; Rényi accounting of the Gaussian mechanism is tighter at every k; releasing on a random q-sample of the data shrinks each step's cost further (amplification by subsampling)."
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · each release" columns={2}>
            <NumberField
              label="noise multiplier σ (Δ = 1)"
              value={sigma}
              onChange={(x) => set({ sigma: x })}
              min={0.5}
              max={50}
              step={0.1}
            />
            <NumberField
              label="sampling rate q"
              value={q}
              onChange={(x) => set({ q: x })}
              min={0.0001}
              max={1}
              step={0.001}
            />
          </ControlPanel>
          <ControlPanel title="2 · target">
            <NumberField
              label="total δ"
              value={delta}
              onChange={(x) => set({ delta: x })}
              min={1e-9}
              max={0.1}
              step={1e-6}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'after 100 releases: sequential k·ε₀', value: fmt(at(c.sequential, 100)) },
        { label: 'advanced', value: fmt(at(c.advanced, 100)) },
        { label: 'RDP, full data', value: fmt(at(c.rdpFull, 100)) },
        { label: `RDP, subsampled q = ${q}`, value: fmt(at(c.rdp, 100)) },
      ]}
      caption={`Each release adds N(0, σ²) noise to a query of sensitivity 1; the total δ is fixed. Sequential composition charges every release its own ε₀ at δ/k (from the Gaussian mechanism's exact privacy profile: the ε at which omai's analytic Gaussian calibration needs exactly σ); advanced composition (Dwork, Rothblum and Vadhan) at δ/2k each plus slack δ/2; Rényi DP adds each order's divergence and converts at the best order, as Opacus does. The last curve is RDP for the Poisson-subsampled Gaussian at rate q, the accounting behind DP-SGD; at q = 1 it equals the full-data curve. With little noise (σ near 1, ε₀ above 1) the kε₀(e^ε₀ − 1) term makes advanced composition worse than the plain sum. The subsampled curve's floor at small k is the conversion's limit at the largest order used (63), not the privacy loss itself.`}
    >
      <ResponsiveChart aspect={720 / 320} narrowAspect={1.4} build={build} />
    </FigureFrame>
  )
}

// ── 3 · DP-SGD ───────────────────────────────────────────────────────────────────────────────────────────────────────

const SIGMAS = [0, 0.6, 1, 2, 4]
const NO_RUNS: DpRun[] = []

/** Each loss averaged over a trailing window of about 1/60 of the run. */
const smooth = (v: readonly number[]) => {
  const w = Math.max(1, Math.round(v.length / 60))
  return v.map((_, i) => {
    const part = v.slice(Math.max(0, i - w), i + 1).filter(Number.isFinite)
    return part.reduce((a, b) => a + b, 0) / Math.max(1, part.length)
  })
}

export function DpSgdSpecimen() {
  const tk = useTokens()
  const { values: v, set } = useParams({ n: 500, noise: 0.2, seed: 0, steps: 300, batch: 50, clip: 1 })
  const current: DpSetup = {
    n: Math.max(50, Math.round(v.n)),
    noise: v.noise,
    seed: Math.round(v.seed),
    sigmas: SIGMAS,
    steps: Math.max(1, Math.round(v.steps)),
    batch: Math.max(1, Math.round(v.batch)),
    clip: v.clip,
  }
  const [trained, setTrained] = useState<DpSetup | null>(null)
  const [stopped, setStopped] = useState<DpSetup | null>(null)
  const stale = trained !== null && JSON.stringify(trained) !== JSON.stringify(current)
  const shown = trained ?? current
  const running = trained !== null && stopped !== trained
  const study = useWorkerJob<DpInput, DpRun[]>(
    'training',
    running && trained ? { kind: 'train', ...trained } : null,
    [trained, running],
    NO_RUNS,
  )
  const runs = study.value
  const isRunning = study.job.phase === 'running'
  const count = runs[0]?.at.length ?? 0
  const pb = usePlayback(Math.max(1, count), { fps: 10 })
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [runs, pause, seek])
  const index = Math.min(pb.frame, Math.max(0, count - 1))
  const step = runs[0]?.at[index] ?? 0
  const baseline = runs.find((r) => r.noiseMultiplier === 0)
  const noisy = runs.filter((r) => r.noiseMultiplier > 0)
  const slotOf = (sigma: number) => SIGMAS.indexOf(sigma)

  const buildAccuracy = useCallback(
    (fig: Figure) => {
      const marked = noisy.filter((r) => (r.epsilon[index] ?? 0) > 0)
      return cartesian(
        [
          lines(
            noisy.map((r) => ({
              name: `σ = ${r.noiseMultiplier}`,
              x: r.epsilon.slice(1),
              y: r.accuracy.slice(1),
              colour: slot(tk, slotOf(r.noiseMultiplier)),
              markers: true,
            })),
          ),
          ...(baseline
            ? [
                referenceLines(
                  { y: [{ value: baseline.accuracy[index] ?? Number.NaN, label: 'σ = 0 (no privacy)' }] },
                  { dash: 'dashed' },
                ),
              ]
            : []),
          ...(marked.length
            ? [
                points([
                  {
                    name: 'checkpoint',
                    x: marked.map((r) => r.epsilon[index] ?? 0),
                    y: marked.map((r) => r.accuracy[index] ?? 0),
                    colour: tk.fg,
                    size: 10,
                    symbol: 'diamond',
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'ε spent (δ = 1/10n)', scale: 'log', limits: [0.01, 1000] },
          y: { label: 'test accuracy', limits: [0.4, 1] },
        },
      )
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps -- noisy, baseline and slotOf are made of runs
    [runs, index, tk],
  )
  const lossRange = useHeldRange(
    (() => {
      const all = runs.flatMap((r) => smooth(r.loss)).filter(Number.isFinite)
      return all.length ? ([Math.min(...all), Math.max(...all)] as [number, number]) : ([0, 1] as [number, number])
    })(),
    String(runs.length ? runs : 'none'),
  )
  const buildLoss = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            runs.map((r) => ({
              name: `σ = ${r.noiseMultiplier}`,
              x: r.loss.map((_, t) => t + 1),
              y: smooth(r.loss),
              colour: slot(tk, slotOf(r.noiseMultiplier)),
              width: 1.5,
            })),
          ),
          ...(runs.length ? [referenceLines({ x: [step] }, { dash: 'dashed' })] : []),
        ],
        {
          figure: fig,
          x: { label: 'step', limits: [0, shown.steps] },
          y: { label: 'minibatch loss', limits: lossRange },
        },
      ),
    // eslint-disable-next-line react-hooks/exhaustive-deps -- slotOf is constant
    [runs, step, shown.steps, lossRange, tk],
  )
  const status = !trained
    ? 'Not trained yet: press Train to train one network per noise multiplier.'
    : study.job.error !== undefined
      ? `failed: ${String(study.job.error)}`
      : isRunning
        ? `training… ${Math.round(100 * study.job.progress)}%`
        : stopped === trained
          ? 'stopped before the end: press Retrain.'
          : stale
            ? 'Settings changed since this run: press Retrain.'
            : `${shown.steps} steps over ${SIGMAS.length} runs`
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="DP-SGD: accuracy against the privacy spent"
      purpose="DP-SGD clips each example's gradient to norm C and adds Gaussian noise σC to the sum, so one person's influence on every step is bounded and hidden; more noise buys a smaller ε at the price of accuracy, and ε grows with every step trained."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={3}>
            <NumberField
              label="training rows n"
              value={current.n}
              onChange={(x) => set({ n: x })}
              min={50}
              max={5000}
              step={50}
              integer
            />
            <NumberField
              label="moons noise"
              value={v.noise}
              onChange={(x) => set({ noise: x })}
              min={0}
              max={0.5}
              step={0.01}
            />
            <NumberField
              label="seed"
              value={current.seed}
              onChange={(x) => set({ seed: x })}
              min={0}
              max={20}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · DP-SGD" columns={3}>
            <NumberField
              label="steps"
              value={current.steps}
              onChange={(x) => set({ steps: x })}
              min={1}
              max={5000}
              step={50}
              integer
            />
            <NumberField
              label="expected batch qn"
              value={current.batch}
              onChange={(x) => set({ batch: x })}
              min={1}
              max={1000}
              step={10}
              integer
            />
            <NumberField
              label="clipping norm C"
              value={v.clip}
              onChange={(x) => set({ clip: x })}
              min={0.01}
              max={100}
              step={0.1}
            />
          </ControlPanel>
          <div className="flex w-full flex-col gap-2 text-xs">
            <span className="font-medium text-muted-foreground">3 · train</span>
            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                className={
                  'rounded-md border px-3 py-1 font-medium ' +
                  (isRunning
                    ? 'border-destructive text-destructive hover:bg-destructive/10'
                    : !trained || stale
                      ? 'border-primary bg-primary text-primary-foreground hover:bg-primary/90'
                      : 'border-input hover:bg-muted')
                }
                onClick={() => (isRunning ? setStopped(trained) : setTrained({ ...current }))}
              >
                {isRunning ? 'Stop' : trained ? 'Retrain' : 'Train'}
              </button>
              {isRunning && <progress className="h-1.5 w-40" value={study.job.progress} max={1} />}
              <span className={!trained || stale ? 'text-amber-600 dark:text-amber-400' : 'text-muted-foreground'}>
                {status}
              </span>
            </div>
            {count > 0 && <Player controller={pb} stamp={(p) => `checkpoint: step ${runs[0]?.at[p] ?? 0}`} />}
          </div>
        </div>
      }
      readouts={
        runs.length
          ? runs.map((r) => ({
              label: `σ = ${r.noiseMultiplier} at step ${step}`,
              value:
                r.accuracy[index] === undefined
                  ? '—'
                  : `acc ${fmt(r.accuracy[index] ?? 0)}, ε ${fmt(r.epsilon[index] ?? 0)}`,
            }))
          : [{ label: 'runs', value: '—' }]
      }
      caption={`Data: omai-engine's moons (seeded), ${shown.n} training and 1000 test points. One 2 → 16 → 1 tanh MLP, from the same initial weights, is trained by omai-engine's dpSgdAlgorithm (Poisson sampling with q = ${shown.batch}/${shown.n}, per-example gradients, clipping at C = ${shown.clip}, Adam at rate 0.05) once per noise multiplier σ ∈ {${SIGMAS.join(', ')}}; σ = 0 clips without noise and has no privacy (ε = ∞, the dashed line). Left: each run's test accuracy against the ε its steps have spent (Rényi-DP accounting at δ = 1/10n), one point per checkpoint, the player's checkpoint marked. Right: the minibatch loss (smoothed). Press Train; the player opens at the untrained network.`}
    >
      <div className="grid w-full grid-cols-1 gap-3 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildAccuracy} />
        <ResponsiveChart className="min-w-0" aspect={1.3} build={buildLoss} />
      </div>
    </FigureFrame>
  )
}
