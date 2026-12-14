import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  Select,
} from 'omai-render/react'
import { formatNumber, type Tokens } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import {
  approximateFit,
  exactFit,
  GRID,
  METHOD_LABELS,
  METHODS,
  type Method,
  type Problem,
  RANGE,
  SIZES,
  type Sweep,
} from '../_shared/kernelApproximation'

const M_RANGE: [number, number] = [2, 200]
/** The log axes cannot show zero: errors below this are drawn at it. */
const FLOOR = 1e-6
const SHOWN = METHODS.map((value) => ({ value, label: METHOD_LABELS[value] }))
/** Short names for the legends of the two lower panels, which sit side by side. */
const SHORT_LABELS: Record<Method, string> = {
  uniform: 'uniform Nyström',
  leverage: 'leverage Nyström',
  fourier: 'Fourier features',
}
const colourOf = (t: Tokens, m: Method) => ({ uniform: t.tab0, leverage: t.tab1, fourier: t.tab2 })[m]

/** The last finished result of a job, kept while a new one runs. */
function useLastResult<R>(result: R | undefined): R | undefined {
  const [held, setHeld] = useState<R | undefined>(result)
  useEffect(() => {
    if (result !== undefined) setHeld(result)
  }, [result])
  return result ?? held
}

/**
 * Kernel ridge regression on m explicit features: the fit of one approximation beside the exact fit, with its
 * landmarks, and the Gram-matrix error and test error of all three approximations against m.
 */
export function KernelApproximation() {
  const t = useTokens()
  const { values, set } = useParams({
    m: 16,
    shown: 'leverage' as Method,
    lengthScale: 0.4,
    lambda: 0.1,
    n: 300,
    share: 0.85,
    seed: 1,
  })
  const m = Math.round(Math.min(M_RANGE[1], Math.max(M_RANGE[0], values.m)))
  const problem: Problem = useMemo(
    () => ({
      n: values.n,
      share: values.share,
      noise: 0.1,
      seed: values.seed,
      lengthScale: values.lengthScale,
      lambda: values.lambda,
    }),
    [values.n, values.share, values.seed, values.lengthScale, values.lambda],
  )

  const stages = useMemo(
    () => [
      contentStage<undefined, Sweep>({
        name: 'sweeping feature counts',
        module: 'kernel-approximation/approximation',
        fn: 'approximationSweep',
        input: () => problem,
      }),
    ],
    [problem],
  )
  const job = useJob<Sweep>({ stages, inputs: [problem] })
  const sweep = useLastResult(job.phase === 'done' ? job.result : undefined)
  const stale = job.phase === 'running'

  const exact = useMemo(() => exactFit(problem), [problem])
  const fits = useMemo(
    () =>
      Object.fromEntries(METHODS.map((k) => [k, approximateFit(problem, exact, k, m, 0)])) as Record<
        Method,
        ReturnType<typeof approximateFit>
      >,
    [problem, exact, m],
  )
  const shown = fits[values.shown]

  const buildFit = useCallback(
    (fig: Figure) => {
      const train = exact.data.train
      return cartesian(
        [
          points([{ name: 'training data', x: train.x, y: train.y, colour: t.muted, size: 4 }]),
          lines([
            { name: 'exact kernel ridge', x: GRID, y: exact.grid, colour: t.fg, dash: 'dashed' },
            {
              name: METHOD_LABELS[values.shown],
              x: GRID,
              y: shown.grid,
              colour: colourOf(t, values.shown),
              width: 2.5,
            },
          ]),
          ...(shown.landmarks.length > 0
            ? [
                points([
                  {
                    name: 'landmarks',
                    x: shown.landmarks,
                    y: shown.landmarks.map(() => -0.55),
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 9,
                  },
                ]),
              ]
            : []),
        ],
        { figure: fig, x: { label: '$x$', limits: RANGE }, y: { label: '$y$', limits: [-0.7, 1.3] } },
      )
    },
    [exact, shown, values.shown, t],
  )

  const buildCurves = useCallback(
    (key: 'gramError' | 'rmse') => (fig: Figure) => {
      const layers = sweep
        ? [
            lines([
              ...METHODS.map((k) => ({
                name: SHORT_LABELS[k],
                x: SIZES,
                y: sweep[key][k].map((v) => Math.max(v, FLOOR)),
                colour: colourOf(t, k),
                markers: true,
                opacity: stale ? 0.4 : 1,
              })),
              ...(key === 'rmse'
                ? [
                    {
                      name: 'exact',
                      x: [SIZES[0], SIZES[SIZES.length - 1]],
                      y: [sweep.exactRmse, sweep.exactRmse],
                      colour: t.fg,
                      dash: 'dashed' as const,
                    },
                  ]
                : []),
            ]),
          ]
        : []
      return cartesian(layers, {
        figure: fig,
        legend: true,
        x: { label: 'features $m$', scale: 'log', limits: [SIZES[0], SIZES[SIZES.length - 1]] },
        y:
          key === 'gramError'
            ? { label: 'Gram error $\\|K - \\tilde{K}\\|_F / \\|K\\|_F$', scale: 'log', limits: [FLOOR, 3] }
            : { label: 'test RMSE', scale: 'log', limits: [0.015, 0.3] },
      })
    },
    [sweep, stale, t],
  )
  const buildGram = useMemo(() => buildCurves('gramError'), [buildCurves])
  const buildRmse = useMemo(() => buildCurves('rmse'), [buildCurves])

  const handle = (
    <DraggableLine
      colour={t.tab3}
      axis="x"
      value={Math.min(SIZES[SIZES.length - 1], Math.max(SIZES[0], m))}
      onChange={(v) => set({ m: Math.round(v) })}
      min={SIZES[0]}
      max={SIZES[SIZES.length - 1]}
      step={1}
      label="$m$"
    />
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Kernel ridge regression on m features"
      caption="Top: 300 noisy draws of $\sin(\pi x)/(\pi x)$, 85% of them crowded into $[-5, -1]$, fitted by exact kernel ridge regression (dashed) and by ridge regression on $m$ explicit features of the same Gaussian kernel. Diamonds under the curve mark the Nyström landmarks. Bottom left: relative error of the approximate Gram matrix; bottom right: error against the true function on held-out inputs from the same distribution, each averaged over three draws of the features. Drag the vertical line in either lower panel to change $m$. Uniform landmarks fall mostly in the dense region and miss the sparse one; leverage-score landmarks spread out and reach the exact test error at $m = 32$, while random Fourier features still have a Gram error near 0.5 there."
      controls={
        <>
          <NumberField
            label="features $m$"
            value={values.m}
            onChange={(v) => set({ m: v })}
            min={M_RANGE[0]}
            max={M_RANGE[1]}
            step={1}
            integer
            ladder={SIZES}
          />
          <Select label="map shown" value={values.shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
          <NumberField
            label="RBF length-scale $\ell$"
            value={values.lengthScale}
            onChange={(v) => set({ lengthScale: v })}
            min={0.1}
            max={2}
            log
            ladder={[0.2, 0.4, 1]}
          />
          <NumberField
            label="ridge $\lambda$"
            value={values.lambda}
            onChange={(v) => set({ lambda: v })}
            min={0.001}
            max={10}
            log
            ladder={[0.01, 0.1, 1]}
          />
          <NumberField
            label="points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={50}
            max={600}
            step={50}
            integer
            ladder={[100, 300, 600]}
          />
          <NumberField
            label="share in the dense region"
            value={values.share}
            onChange={(v) => set({ share: v })}
            min={0.4}
            max={0.98}
            step={0.01}
          />
          <NumberField
            label="data seed"
            value={values.seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={100}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'test RMSE, exact', value: formatNumber(exact.rmse) },
        ...METHODS.map((k) => ({ label: `test RMSE, ${METHOD_LABELS[k]}`, value: formatNumber(fits[k].rmse) })),
        {
          label: 'solve cost, exact vs features',
          value: `n³ = ${formatNumber(values.n ** 3)} vs n m² = ${formatNumber(values.n * m * m)}`,
        },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildFit} />
        <div className="grid gap-2 md:grid-cols-2">
          <ResponsiveChart aspect={1.3} build={buildGram} overlay={handle} />
          <ResponsiveChart aspect={1.3} build={buildRmse} overlay={handle} />
        </div>
      </div>
    </FigureFrame>
  )
}
