import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { keyFromPath, normal } from 'omai-engine/random'
import { toFlat } from 'omai-engine/tensor'
import { closePeriodic } from '../_shared/figure-helpers'
import {
  applyModeMultiplier,
  evaluateSeries,
  type FourierSeries1d,
  fitPhysicsInformedMultiplier,
  heatSeriesSolution,
  periodicGaussianField,
  periodicGrid,
} from '../_shared/heat-operators'

/** u_t = D u_xx on the periodic interval [0, 1), output at time T. */
const D = 0.1
const T = 0.01
const K = 16
const MAX_TRAIN = 64
const MAX_VIRTUAL = 64
const TEST = 50
const PANEL = 250
/** Rough inputs: the prior N(0, σ²(−Δ + 25I)^(−1)), whose high modes carry visible energy. */
const PRIOR = { modes: K, alpha: 1 }
const ks = Array.from({ length: K }, (_, k) => k + 1)
const exact = ks.map((k) => Math.exp(-D * (2 * Math.PI * k) ** 2 * T))
const GRID = 128
const grid = periodicGrid(GRID)

const draws = {
  train: periodicGaussianField(keyFromPath(0, 'pino/train'), MAX_TRAIN, PRIOR),
  noise: toFlat(normal(keyFromPath(0, 'pino/noise'), [MAX_TRAIN, 2 * K])),
  virtual: periodicGaussianField(keyFromPath(0, 'pino/virtual'), MAX_VIRTUAL, PRIOR),
  test: periodicGaussianField(keyFromPath(0, 'pino/test'), TEST, PRIOR),
}

/** The relative L2 error of a final-time multiplier on the test inputs, in coefficient space (Parseval). */
function testError(final: readonly number[]) {
  let e = 0
  let q = 0
  for (const f of draws.test) {
    const p = applyModeMultiplier(final, f)
    const t = heatSeriesSolution(f, D, T)
    for (let k = 0; k < K; k++) {
      e += (p.cos[k] - t.cos[k]) ** 2 + (p.sin[k] - t.sin[k]) ** 2
      q += t.cos[k] ** 2 + t.sin[k] ** 2
    }
  }
  return Math.sqrt(e / q)
}

/**
 * A linear one-layer operator for the heat equation, one multiplier per Fourier mode and time level, fitted to solved
 * pairs whose inputs are smooth, with and without the equation's residual on unsolved rough inputs.
 */
export function PinoSpectrum() {
  const { values, set } = useParams({
    smooth: 4,
    pairs: 8,
    noise: 0.01,
    virtual: 20,
    levels: 10,
    weight: 1,
    instance: 1,
  })
  const { smooth, pairs, noise, virtual, levels, weight, instance } = values
  const t = useTokens()

  const fits = useMemo(() => {
    const cut = (f: FourierSeries1d) => ({
      ...f,
      cos: f.cos.map((c, k) => (k < smooth ? c : 0)),
      sin: f.sin.map((c, k) => (k < smooth ? c : 0)),
    })
    const train = draws.train.slice(0, pairs).map((raw, i) => {
      const input = cut(raw)
      const out = heatSeriesSolution(input, D, T)
      const z = draws.noise.slice(i * 2 * K, (i + 1) * 2 * K)
      return {
        input,
        output: {
          ...out,
          cos: out.cos.map((c, k) => c + noise * z[k]),
          sin: out.sin.map((c, k) => c + noise * z[K + k]),
        },
      }
    })
    const unsolved = draws.virtual.slice(0, virtual)
    const common = { virtual: unsolved, diffusivity: D, time: T, levels }
    const dataOnly = pairs > 0 ? fitPhysicsInformedMultiplier({ ...common, train, weight: 0 }) : null
    const residualOnly = fitPhysicsInformedMultiplier({ ...common, train: [], weight: 1 })
    const both = fitPhysicsInformedMultiplier({ ...common, train, weight })
    return {
      dataOnly,
      residualOnly,
      both,
      errors: {
        dataOnly: dataOnly ? testError(dataOnly) : null,
        residualOnly: testError(residualOnly),
        both: testError(both),
      },
    }
  }, [smooth, pairs, noise, virtual, levels, weight])

  const view = useMemo(() => {
    const f = draws.test[instance - 1]
    const curve = (s: FourierSeries1d) => closePeriodic(grid, evaluateSeries(s, GRID))
    return {
      input: curve(f),
      truth: curve(heatSeriesSolution(f, D, T)),
      dataOnly: fits.dataOnly ? curve(applyModeMultiplier(fits.dataOnly, f)) : null,
      both: curve(applyModeMultiplier(fits.both, f)),
    }
  }, [fits, instance])
  const percent = (e: number | null) => (e === null ? 'no pairs' : `${(100 * e).toFixed(1)}%`)

  const buildSpectrum = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'exact', x: ks, y: exact, colour: t.fg, dash: 'dashed', width: 2.5 }]),
          points([
            ...(fits.dataOnly ? [{ name: 'data only', x: ks, y: fits.dataOnly, colour: t.tab1, size: 7 }] : []),
            { name: 'residual only', x: ks, y: fits.residualOnly, colour: t.tab2, size: 5 },
            { name: 'data and residual', x: ks, y: fits.both, colour: t.tab0, size: 7 },
          ]),
        ],
        {
          figure: fig,
          title: 'final-time multiplier per frequency',
          x: { label: 'frequency $k$', limits: [0.5, K + 0.5] },
          y: { label: 'multiplier $m_k(T)$', limits: [-0.1, 1.1] },
        },
      ),
    [fits, t],
  )
  const buildFunction = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'initial profile', ...view.input, colour: t.muted },
            { name: 'true solution', ...view.truth, colour: t.fg, dash: 'dashed', width: 2.5 },
            ...(view.dataOnly ? [{ name: 'data only', ...view.dataOnly, colour: t.tab1 }] : []),
            { name: 'data and residual', ...view.both, colour: t.tab0 },
          ]),
        ],
        {
          figure: fig,
          title: 'one rough test function',
          x: { label: '$x$', limits: [0, 1] },
          y: { label: '$u$', limits: [-3, 3] },
        },
      ),
    [view, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="What the residual adds"
      caption={`The heat equation $u_t = ${D} u_{xx}$ on the periodic interval $[0, 1)$, from an initial profile to the solution at $T$ = ${T}. The model is a linear operator with one real multiplier $m_k(t_j)$ per Fourier mode $k$ and time level $t_j = jT/J$, the output of a one-layer linear Fourier operator on a space-time grid. The solved pairs have smooth inputs, with no energy above the chosen frequency, and solutions observed with noise $\\sigma$ on each Fourier coefficient. The residual $(m_k(t_j) - m_k(t_{j-1}))/\\Delta t + D(2\\pi k)^2 m_k(t_j)$ is evaluated on unsolved inputs drawn from a rougher prior, which have energy at every frequency. Top: the fitted final-time multipliers against the exact $\\exp(-D(2\\pi k)^2 T)$ (dashed). Data alone cannot identify the multiplier at frequencies the solved inputs lack and leaves it at 0. The residual alone identifies every multiplier up to the time-discretisation error of $J$ levels. Drag the vertical line to change the highest frequency present in the solved inputs. Bottom: one rough test profile (grey), its solution (dashed) and the two fitted operators' outputs.`}
      controls={
        <>
          <NumberField
            label="highest frequency in the solved inputs"
            value={smooth}
            onChange={(v) => set({ smooth: v })}
            min={1}
            max={K}
            step={1}
            integer
          />
          <NumberField
            label="solved pairs"
            value={pairs}
            onChange={(v) => set({ pairs: v })}
            min={0}
            max={MAX_TRAIN}
            step={1}
            integer
            ladder={[0, 1, 8, 64]}
          />
          <NumberField
            label="noise on the solutions $\sigma$"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.05}
            step={0.005}
          />
          <NumberField
            label="unsolved inputs"
            value={virtual}
            onChange={(v) => set({ virtual: v })}
            min={1}
            max={MAX_VIRTUAL}
            step={1}
            integer
            ladder={[1, 5, 20, 64]}
          />
          <NumberField
            label="time levels $J$"
            value={levels}
            onChange={(v) => set({ levels: v })}
            min={1}
            max={200}
            step={1}
            integer
            ladder={[2, 10, 50, 200]}
          />
          <NumberField
            label="residual weight $\lambda$"
            value={weight}
            onChange={(v) => set({ weight: v })}
            min={0}
            max={1e4}
            ladder={[0.01, 1, 100]}
          />
          <NumberField
            label="test function"
            value={instance}
            onChange={(v) => set({ instance: v })}
            min={1}
            max={TEST}
            step={1}
            integer
          />
        </>
      }
      readouts={[
        { label: 'test error, data only', value: percent(fits.errors.dataOnly) },
        { label: 'test error, residual only', value: percent(fits.errors.residualOnly) },
        { label: 'test error, data and residual', value: percent(fits.errors.both) },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart
          aspect={720 / PANEL}
          narrowAspect={350 / PANEL}
          build={buildSpectrum}
          overlay={
            <DraggableLine
              colour={t.tab3}
              axis="x"
              value={smooth + 0.5}
              onChange={(v) => set({ smooth: Math.min(K, Math.max(1, Math.round(v - 0.5))) })}
              min={1.5}
              max={K + 0.5}
              step={1}
              label="solved inputs end"
            />
          }
        />
        <ResponsiveChart aspect={720 / PANEL} narrowAspect={350 / PANEL} build={buildFunction} />
      </div>
    </FigureFrame>
  )
}
