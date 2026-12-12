import { useCallback, useEffect, useMemo } from 'react'
import { cartesian, lines, points as pointLayer, rug } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, Player, ResponsiveChart, useParams, usePlayback, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { linspace, toFlat } from 'omai-engine/tensor'
import {
  design,
  drawSamples,
  kernelRatio,
  kliepTrace,
  logRatioAt,
  pickCentres,
  ratioErrors,
  type Shift,
} from '../_shared/ratio'

const LO = -4
const HI = 5
const X = toFlat(linspace(LO, HI, 241))

/**
 * KLIEP by projected gradient ascent, scrubbed step by step: the model r̂ = Σ α_l K(·, c_l) with Gaussian kernels on
 * members of the p sample starts flat (every β_l = α_l b_l equal) and moves its weight onto the centres that raise
 * the p sample's log-likelihood, while the q sample's mean of r̂ stays 1.
 */
export function KliepAscent() {
  const t = useTokens()
  const { values, set } = useParams({ sigma: 0.6, b: 40, mean: 1, sd: 0.6, n: 200, steps: 200, seed: 1 })
  const { sigma, b: centresB, mean, sd, n, steps, seed } = values
  const shift: Shift = useMemo(() => ({ mean, sd }), [mean, sd])

  const run = useMemo(() => {
    const { xp, xq } = drawSamples(seed, n, n, shift)
    const centres = pickCentres(xp, centresB)
    const tr = kliepTrace(xp, xq, centres, sigma, steps)
    // K(x, c_l) on the grid, row-major [grid, b], for drawing each weighted bump.
    const K = toFlat(design(X, centres, sigma))
    return { xp, xq, centres, tr, K }
  }, [seed, n, shift, centresB, sigma, steps])

  // The walk-through restarts at step 0 whenever the run changes.
  const pb = usePlayback(run.tr.alphas.length)
  const { pause, seek } = pb
  useEffect(() => {
    pause()
    seek(0)
  }, [run, pause, seek])
  const k = Math.min(pb.frame, run.tr.alphas.length - 1)
  const alpha = run.tr.alphas[k]

  const fit = useMemo(() => kernelRatio(alpha, run.centres, sigma, X), [alpha, run, sigma])
  const truth = useMemo(() => logRatioAt(X, shift).map(Math.exp), [shift])
  const bumps = useMemo(() => {
    const b = run.centres.length
    const x: number[] = []
    const y: number[] = []
    for (let l = 0; l < b; l++) {
      if (alpha[l] <= 1e-9) continue
      X.forEach((xv, i) => {
        x.push(xv)
        y.push(alpha[l] * run.K[i * b + l])
      })
      x.push(NaN)
      y.push(NaN)
    }
    return { x, y }
  }, [alpha, run])

  const active = alpha.filter((a) => a > 1e-9).length
  const errors = ratioErrors(
    X,
    fit.map((v) => Math.log(v)),
    shift,
  )
  const activeCentres = run.centres.filter((_, l) => alpha[l] > 1e-9)

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'α_l K(x, c_l)', x: bumps.x, y: bumps.y, colour: t.tab2, width: 1, opacity: 0.45 },
            { name: 'r(x)', x: X, y: truth, colour: t.fg, width: 2, dash: 'dashed' },
            { name: 'r̂(x)', x: X, y: fit, colour: t.tab2, width: 3 },
          ]),
          rug(run.centres, { name: 'kernel centres', colour: t.muted }),
          ...(activeCentres.length > 0
            ? [
                pointLayer([
                  {
                    name: 'centres in use',
                    x: activeCentres,
                    y: activeCentres.map(() => 0),
                    colour: t.tab2,
                    size: 6,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          x: { label: 'x', limits: [LO, HI] },
          y: { label: 'r(x)', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [bumps, truth, fit, run, activeCentres, t],
  )

  const buildObjective = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'objective', x: run.tr.index, y: run.tr.objective, colour: t.tab2, width: 2 }]),
          pointLayer([
            { name: 'now', x: [run.tr.index[k]], y: [run.tr.objective[k]], colour: t.fg, symbol: 'diamond', size: 16 },
          ]),
        ],
        { figure: fig, legend: false, x: { label: 'step' }, y: { label: 'mean log r̂ over the p sample' } },
      ),
    [run, k, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="KLIEP by projected gradient ascent"
      caption="Left: the KLIEP model r̂ = Σ α_l K(x, c_l), with each of its Gaussian bumps α_l K(x, c_l) drawn thin, against the true ratio (dashed). Ticks mark the kernel centres, members of the p sample; filled dots mark those still in use. Right: the objective, the mean of log r̂ over the p sample, which every step raises. Play to watch the ascent. The model starts flat and moves weight towards the centres where p is dense relative to q; the constraint keeps the mean of r̂ over the q sample at exactly 1, so weight added in one place is taken from another. The simplex projection sets many weights to exactly zero."
      playback={pb}
      controls={
        <div className="flex w-full flex-col gap-3">
          <div className="flex flex-wrap items-end gap-3">
            <NumberField
              label="kernel width σ"
              value={sigma}
              onChange={(v) => set({ sigma: v })}
              min={0.1}
              max={2}
              step={0.05}
            />
            <NumberField
              label="kernel centres b"
              value={centresB}
              onChange={(v) => set({ b: v })}
              min={3}
              max={100}
              integer
              ladder={[10, 40, 100]}
            />
            <NumberField
              label="mean of p"
              value={mean}
              onChange={(v) => set({ mean: v })}
              min={-2}
              max={3}
              step={0.05}
            />
            <NumberField
              label="standard deviation of p"
              value={sd}
              onChange={(v) => set({ sd: v })}
              min={0.3}
              max={1.6}
              step={0.05}
            />
            <NumberField
              label="points in each sample"
              value={n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={1000}
              integer
              ladder={[50, 200, 1000]}
            />
            <NumberField
              label="projected gradient steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={10}
              max={2000}
              integer
              ladder={[50, 200, 1000]}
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
          </div>
          <Player controller={pb} stamp={(f) => `step ${run.tr.index[Math.min(f, run.tr.index.length - 1)]}`} />
        </div>
      }
      readouts={[
        { label: 'step', value: String(run.tr.index[k]) },
        { label: 'mean log r̂ over p sample', value: formatNumber(run.tr.objective[k]) },
        { label: 'centres in use', value: `${active} of ${run.centres.length}` },
        { label: 'KL error', value: formatNumber(errors.kl) },
        { label: 'squared error', value: formatNumber(errors.squared) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0 md:col-span-2"
          aspect={720 / 300}
          narrowAspect={350 / 300}
          narrowBelow={560}
          build={buildFit}
        />
        <ResponsiveChart className="min-w-0" aspect={360 / 300} narrowAspect={350 / 300} build={buildObjective} />
      </div>
    </FigureFrame>
  )
}
