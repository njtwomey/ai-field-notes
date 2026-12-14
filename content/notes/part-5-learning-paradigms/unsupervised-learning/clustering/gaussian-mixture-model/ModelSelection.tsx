import { useCallback, useEffect, useMemo, useReducer, useState } from 'react'
import { cartesian, lines, points as pointLayer, type Curve, type Layer, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import {
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  Toggle,
  useParams,
  useTokens,
} from 'omai-render/react'
import type { Tokens } from 'omai-render/theme'
import { covarianceEllipse } from 'omai-engine/numerics/geometry'
import { toArray } from 'omai-engine/tensor'
import { blobData } from './data'
import { bestFits, fitNext, labelsOf, pending, restartsDone, type KFit } from './selection'

/** Palette slot k of the site's categorical palette. */
const slotColour = (t: Tokens, k: number): string =>
  [t.tab0, t.tab1, t.tab2, t.tab3, t.tab4, t.tab5, t.tab6, t.tab7][k % 8] ?? t.fg

const K_MAX = 8

/** k means and k diagonal variances in 2-D, plus k − 1 free weights. */
const parameters = (k: number) => 4 * k + (k - 1)

const argmin = (xs: number[]) => xs.indexOf(Math.min(...xs))

/** Longest stretch of fitting per task before the page gets the main thread back, ms. */
const SLICE_MS = 30

type Shown = { n: number; restarts: number; fits: KFit[] }

/**
 * The best fits for n points and a restart budget, fitted a few at a time after paint so that no single task blocks
 * the page for long. Restart 0 of every k comes first, so the curves appear after one round and sharpen as the other
 * restarts finish. Until the first round for a new n is done, the last complete result stays on display.
 */
function useProgressiveFits(n: number, restarts: number): Shown | null {
  // Re-renders after each slice of work, so that `restartsDone` reads the fit cache again.
  const [, tick] = useReducer((v: number) => v + 1, 0)
  // The last n with at least one restart fitted for every k: what is shown while a new n has none yet.
  const [lastN, setLastN] = useState<number | null>(null)
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined
    const work = () => {
      const t0 = performance.now()
      do fitNext(n, restarts)
      while (pending(n, restarts) && performance.now() - t0 < SLICE_MS)
      if (restartsDone(n, restarts) > 0) setLastN(n)
      tick()
      if (pending(n, restarts)) timer = setTimeout(work, 0)
    }
    if (pending(n, restarts)) timer = setTimeout(work, 0)
    return () => clearTimeout(timer)
  }, [n, restarts])
  const shownN = restartsDone(n, restarts) > 0 ? n : lastN
  const done = shownN === null ? 0 : restartsDone(shownN, restarts)
  return useMemo(
    (): Shown | null =>
      shownN !== null && done > 0 ? { n: shownN, restarts: done, fits: bestFits(shownN, done) } : null,
    [shownN, done],
  )
}

/**
 * −2 log L, AIC and BIC against k. The best-fit deviances come from EM on the first n points (`selection.ts`), for the
 * current n and restart budget only; the penalties are added here.
 */
export function ModelSelection() {
  const t = useTokens()
  const { values, set } = useParams({ k: 3, n: 400, restarts: 3, zoom: true as boolean })
  const shown = useProgressiveFits(values.n, values.restarts)
  // The n the curves were fitted on, which lags behind the field until the first restart at a new n is done.
  const n = shown?.n ?? values.n

  const result = useMemo(() => {
    if (!shown) return null
    const deviance = shown.fits.map((f) => f.deviance)
    const ks = shown.fits.map((f) => f.k)
    const aic = ks.map((k, i) => deviance[i] + 2 * parameters(k))
    const bic = ks.map((k, i) => deviance[i] + parameters(k) * Math.log(shown.n))
    return { ks, deviance, aic, bic, fits: shown.fits }
  }, [shown])

  // Zoomed: fit the y-axis to k ≥ 3, where the criteria differ. k = 1 and 2 run off the top.
  const yRange = useMemo((): Range | undefined => {
    if (!result || !values.zoom) return undefined
    const tail = [...result.deviance, ...result.aic, ...result.bic].filter((_, i) => i % result.ks.length >= 2)
    const lo = Math.min(...tail)
    const hi = Math.max(...tail)
    const pad = (hi - lo) * 0.15
    // Round to multiples of 50 so the axis ends on tidy tick labels.
    return [Math.floor((lo - pad) / 50) * 50, Math.ceil((hi + pad) / 50) * 50]
  }, [result, values.zoom])

  const buildCriteria = useCallback(
    (fig: Figure) => {
      const layers: Layer[] = []
      if (result) {
        layers.push(
          lines([
            { name: '$-2 \\log L$', x: result.ks, y: result.deviance, colour: t.tab0, width: 2, dash: 'dashed' },
            { name: 'AIC', x: result.ks, y: result.aic, colour: t.tab1, width: 2 },
            { name: 'BIC', x: result.ks, y: result.bic, colour: t.tab2, width: 2 },
          ]),
        )
        // A marker at each criterion's minimum, sharing the line's name so the legend toggles both.
        const minimum = (name: string, ys: number[], colour: string): PointSet => ({
          name,
          x: [result.ks[argmin(ys)]],
          y: [Math.min(...ys)],
          colour,
          size: 10,
        })
        layers.push(pointLayer([minimum('AIC', result.aic, t.tab1), minimum('BIC', result.bic, t.tab2)]))
      }
      return cartesian(layers, {
        figure: fig,
        x: { label: '$k$', limits: [1, K_MAX], ticks: { interval: 1 } },
        y: { label: 'criterion (lower is better)', ...(yRange ? { limits: yRange } : {}) },
      })
    },
    [result, yRange, t],
  )

  // Axis limits over all 400 points, so the view holds as n changes.
  const limits = useMemo(() => {
    const all = blobData()
    const fit = (v: number[]): Range => niceRange(padRange(extentOf(v) ?? [-1, 1], 0.04))
    return { x: fit(all.x), y: fit(all.y) }
  }, [])

  // The best fit at the chosen k on the same first n points: colour by most likely component, 1σ and 2σ ellipses.
  const buildScatter = useCallback(
    (fig: Figure) => {
      const xs = blobData().x.slice(0, n)
      const ys = blobData().y.slice(0, n)
      const axes = { figure: fig, x: { label: '$x_1$', limits: limits.x }, y: { label: '$x_2$', limits: limits.y } }
      if (!result) return cartesian([pointLayer([{ name: 'points', x: xs, y: ys, colour: t.tab0, size: 6 }])], axes)
      const fit: KFit = result.fits[values.k - 1]
      const labels = labelsOf(fit, n)
      const names = fit.means.map((_, j) => `component ${j + 1}`)
      const sets: PointSet[] = names.flatMap((name, j) => {
        const idx = xs.flatMap((_, i) => (labels[i] === j ? [i] : []))
        return idx.length > 0
          ? [{ name, x: idx.map((i) => xs[i]), y: idx.map((i) => ys[i]), colour: slotColour(t, j), size: 6 }]
          : []
      })
      const rings: Curve[] = fit.means.flatMap((mean, j) =>
        [1, 2].map((radius): Curve => {
          const ring = toArray(
            covarianceEllipse(mean, fit.covariances[j], { nStd: radius, points: 64 }).points,
          ) as number[][]
          // Close the outline, as before (the first point repeated at the end).
          const outline = [...ring, ring[0]]
          return {
            name: names[j],
            x: outline.map((p) => p[0]),
            y: outline.map((p) => p[1]),
            colour: slotColour(t, j),
            width: 2,
            ...(radius === 2 ? { dash: 'dashed' as const } : {}),
          }
        }),
      )
      return cartesian(
        [
          ...(sets.length > 0 ? [pointLayer(sets)] : []),
          lines(rings),
          pointLayer([
            {
              name: 'means',
              x: fit.means.map((m) => m[0]),
              y: fit.means.map((m) => m[1]),
              colour: t.fg,
              symbol: 'diamond',
              size: 16,
            },
          ]),
        ],
        axes,
      )
    },
    [result, n, values.k, limits, t],
  )

  const fitted = shown?.restarts ?? 0
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Choosing $k$: likelihood, AIC and BIC"
      caption="Each $k$ is fitted by EM from several $k$-means++ starts, keeping the best. The dashed blue line is $-2 \log L$. It only falls, so on its own it always prefers more components; its bend at $k = 3$ is the elbow. AIC (orange) adds 2 per parameter and BIC (green) adds $\log n$ per parameter, turning the elbow into a minimum, marked by a dot. Lower is better. Change $n$: BIC's penalty grows with $n$, AIC's does not. Drag the red line labelled $k$, or use its slider, to see the fitted mixture at that $k$ on the right, with $1\sigma$ (solid) and $2\sigma$ (dashed) ellipses and the means as ink diamonds: beyond $k = 3$, extra components split real clusters or cover a few stray points. The fits are made a few at a time after the page loads, one restart of every k before the next, and the curves update as each restart finishes."
      controls={
        <>
          <NumberField
            label="$k$ shown"
            value={values.k}
            onChange={(v) => set({ k: v })}
            min={1}
            max={K_MAX}
            step={1}
            integer
          />
          <NumberField
            label="points $n$"
            value={values.n}
            onChange={(v) => set({ n: v })}
            min={30}
            max={400}
            step={10}
            integer
          />
          <NumberField
            label="restarts per k"
            value={values.restarts}
            onChange={(v) => set({ restarts: v })}
            min={1}
            max={5}
            step={1}
            integer
          />
          <Toggle label="zoom on $k \ge 3$" value={values.zoom} onChange={(v) => set({ zoom: v })} />
        </>
      }
      readouts={[
        { label: 'AIC picks k', value: result ? String(result.ks[argmin(result.aic)]) : '—' },
        { label: 'BIC picks k', value: result ? String(result.ks[argmin(result.bic)]) : '—' },
        { label: 'true k', value: '3' },
        { label: 'BIC penalty per parameter', value: Math.log(n).toFixed(2) },
        {
          label: 'restarts fitted',
          value: shown && shown.n === values.n ? `${fitted} of ${values.restarts}` : 'fitting…',
        },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 340}
          narrowAspect={350 / 340}
          build={buildCriteria}
          overlay={
            <DraggableLine
              colour={t.tab7}
              axis="x"
              value={values.k}
              min={1}
              max={K_MAX}
              step={1}
              label="$k$"
              onChange={(v) => set({ k: Math.round(v) })}
            />
          }
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 340} narrowAspect={350 / 340} build={buildScatter} />
      </div>
    </FigureFrame>
  )
}
