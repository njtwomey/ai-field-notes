import { useCallback, useMemo } from 'react'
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
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { contentStage } from '@/workers/stage'
import { useLastResult } from '../_shared/figure'
import type { SketchInput, SketchResult } from './sketch.stage'

/** The test matrix: 150 × 100, 20 planted singular values decaying by 0.85, plus noise of standard deviation 0.1. */
const MATRIX = { n: 150, d: 100, planted: 20, decay: 0.85 }
const MAX_POWER = 5
const SHOWN = 30

export function RandomisedSvdError() {
  const { values: fig, set } = useParams({ rank: 10, oversample: 5, power: 1, sketches: 8, seed: 0 })
  const t = useTokens()

  const stages = useMemo(
    () => [
      contentStage<undefined, SketchResult>({
        name: 'sketching',
        module: 'randomised-and-incremental-principal-component-analysis/sketch',
        fn: 'sketchErrors',
        input: (): SketchInput => ({
          ...MATRIX,
          rank: fig.rank,
          oversample: fig.oversample,
          maxPower: MAX_POWER,
          sketches: fig.sketches,
          seed: fig.seed,
        }),
      }),
    ],
    [fig.rank, fig.oversample, fig.sketches, fig.seed],
  )
  const job = useJob<SketchResult>({ stages, inputs: [fig.rank, fig.oversample, fig.sketches, fig.seed] })
  const run = useLastResult(job.result)

  const qs = useMemo(() => Array.from({ length: MAX_POWER + 1 }, (_, q) => q), [])
  const mean = useMemo(
    () => (run ? qs.map((q) => run.ratio.reduce((s, row) => s + row[q], 0) / run.ratio.length) : []),
    [run, qs],
  )

  const buildSpectrum = useCallback(
    (f: Figure) => {
      const s = run ? run.spectrum.slice(0, SHOWN) : []
      const js = s.map((_, j) => j + 1)
      const next = run?.spectrum[fig.rank]
      return cartesian(
        [
          ...(s.length ? [points([{ name: 'singular value $\\sigma_j$', x: js, y: s, colour: t.tab0, size: 7 }])] : []),
          ...(next !== undefined
            ? [
                points([
                  {
                    name: '$\\sigma_{k+1}$, the best rank-$k$ error',
                    x: [fig.rank + 1],
                    y: [next],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: f,
          title: 'Singular values of $A$',
          x: { label: 'index $j$', limits: [0, SHOWN + 1] },
          y: { label: '$\\sigma_j$', scale: 'log', limits: [0.5, 50] },
        },
      )
    },
    [run, fig.rank, t],
  )

  const buildError = useCallback(
    (f: Figure) => {
      const draws = run?.ratio ?? []
      const top = Math.max(4, Math.ceil(Math.max(0, ...draws.flat())))
      return cartesian(
        [
          ...(draws.length
            ? [
                lines(
                  draws.map((row, s) => ({
                    ...(s === 0 ? { name: 'one sketch' } : {}),
                    x: qs,
                    y: row,
                    colour: t.tab0,
                    width: 1,
                    opacity: 0.35,
                  })),
                ),
              ]
            : []),
          lines([{ name: 'mean over sketches', x: mean.length ? qs : [], y: mean, colour: t.tab0, width: 3 }]),
          lines([{ name: 'optimum (Eckart–Young)', x: [0, MAX_POWER], y: [1, 1], colour: t.muted, dash: 'dashed' }]),
          ...(mean.length
            ? [
                points([
                  {
                    name: 'chosen $q$',
                    x: [fig.power],
                    y: [mean[fig.power]],
                    colour: t.fg,
                    symbol: 'diamond',
                    size: 14,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: f,
          title: 'Spectral error relative to the optimum',
          x: { label: 'power iterations $q$', limits: [-0.2, MAX_POWER + 0.2], ticks: { interval: 1 } },
          y: { label: '$\\lVert A - \\tilde{A}_k \\rVert_2 / \\sigma_{k+1}$', limits: [0.9, top] },
        },
      )
    },
    [run, qs, mean, fig.power, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Randomised SVD: oversampling and power iterations"
      controls={
        <>
          <NumberField
            label="target rank $k$"
            value={fig.rank}
            onChange={(rank) => set({ rank })}
            min={1}
            max={25}
            step={1}
            integer
            ladder={[5, 10, 20]}
          />
          <NumberField
            label="oversampling $p$"
            value={fig.oversample}
            onChange={(oversample) => set({ oversample })}
            min={0}
            max={30}
            step={1}
            integer
            ladder={[0, 5, 10, 20]}
          />
          <NumberField
            label="power iterations $q$"
            value={fig.power}
            onChange={(power) => set({ power })}
            min={0}
            max={MAX_POWER}
            step={1}
            integer
          />
          <NumberField
            label="sketches"
            value={fig.sketches}
            onChange={(sketches) => set({ sketches })}
            min={1}
            max={20}
            step={1}
            integer
            ladder={[4, 8, 16]}
          />
          <NumberField
            label="seed"
            value={fig.seed}
            onChange={(seed) => set({ seed })}
            min={0}
            max={50}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'sketch width k + p', value: String(fig.rank + fig.oversample) },
        { label: '$\\sigma_{k+1}$', value: run ? formatNumber(run.spectrum[fig.rank] ?? Number.NaN) : '–' },
        {
          label: 'mean error ratio at chosen q',
          value: mean.length ? formatNumber(mean[fig.power]) : job.phase === 'running' ? 'sketching…' : '–',
        },
      ]}
      caption="$A$ is a $150 \times 100$ matrix with 20 planted singular values decaying by a factor 0.85, plus Gaussian noise of standard deviation 0.1, so its spectrum (left, blue dots) decays slowly into a noise floor; the ink diamond marks $\sigma_{k+1}$. omai's randomizedSvd multiplies $A$ by a Gaussian $100 \times (k + p)$ sketch, runs $q$ power iterations, orthonormalises and takes the exact SVD of the small projected matrix. Right: its spectral error divided by $\sigma_{k+1}$, the error of the exact truncated SVD (grey, dashed); thin blue lines are independent sketches, computed in your browser's worker, the thick line their mean, and the ink diamond the chosen $q$. Drag the vertical line on the left to set $k$ and the one on the right to set $q$. Without power iterations the error is about twice the optimum on this slowly decaying spectrum, because the noise directions leak into the sketch; one power iteration with five extra columns brings it within 1%."
    >
      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <ResponsiveChart
          aspect={360 / 280}
          build={buildSpectrum}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={fig.rank + 0.5}
              onChange={(x) => set({ rank: Math.min(25, Math.max(1, Math.round(x - 0.5))) })}
              min={1.5}
              max={25.5}
              step={1}
              label="k"
            />
          }
        />
        <ResponsiveChart
          aspect={360 / 280}
          build={buildError}
          overlay={
            <DraggableLine
              colour={t.tab1}
              axis="x"
              value={fig.power}
              onChange={(x) => set({ power: Math.min(MAX_POWER, Math.max(0, Math.round(x))) })}
              min={0}
              max={MAX_POWER}
              step={1}
              label="q"
            />
          }
        />
      </div>
    </FigureFrame>
  )
}
