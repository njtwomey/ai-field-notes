import { useCallback, useEffect, useMemo, useState } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import { extentOf, padRange, type Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useTokens } from 'omai-render/react'
import { linspace, reshape, type Tensor } from 'omai-engine/tensor'
import { drawData, flat, fmt, polynomialEvidence, posteriorMean, trueElpd } from '../_shared/blr'

const DEGREES = Array.from({ length: 10 }, (_, d) => d)
const GRID = reshape(linspace(-1, 1, 161), [161, 1]) as Tensor
const GRID_X = flat(GRID)

/** The value once it has stopped changing for `ms` milliseconds: heavy work runs once a control is released. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** A range that only grows while `key` stays the same, and starts again from `fit` when it changes. */
function useHeldRange(fit: readonly [number, number], key: string): [number, number] {
  const [held, setHeld] = useState({ key, range: [fit[0], fit[1]] as [number, number] })
  const next: [number, number] =
    held.key === key ? [Math.min(held.range[0], fit[0]), Math.max(held.range[1], fit[1])] : [fit[0], fit[1]]
  if (held.key !== key || next[0] !== held.range[0] || next[1] !== held.range[1]) setHeld({ key, range: next })
  return next
}

/**
 * The log evidence of Bayesian polynomial regressions of degree 0 to 9, split into the best-fit log likelihood and the
 * log Occam factor, beside the elpd of each posterior predictive measured on a large fresh sample.
 */
export function EvidenceAgainstDegree() {
  const tk = useTokens()
  const [n, setN] = useState(20)
  const [noise, setNoise] = useState(0.3)
  const [alpha, setAlpha] = useState(1)
  const [seed, setSeed] = useState(1)
  const [degree, setDegree] = useState(3)
  const latest = useMemo(() => ({ n, noise, alpha, seed }), [n, noise, alpha, seed])
  const settled = useSettled(latest)
  const stale = settled !== latest
  const v = useMemo(() => {
    const { n, noise, alpha, seed } = settled
    const data = drawData(`occam/${seed}`, n, noise)
    const fresh = drawData('occam/fresh', 2000, noise)
    const beta = 1 / (noise * noise)
    const rows = DEGREES.map((d) => {
      const { ev, map } = polynomialEvidence(data.x, data.y, d, alpha, beta)
      return {
        evidence: ev.logEvidence,
        fit: ev.bestFitLogLikelihood,
        occam: ev.logOccamFactor,
        gamma: ev.gamma,
        truth: trueElpd(ev, map(fresh.x), fresh.y, n),
        curve: flat(posteriorMean(ev, map(GRID))),
      }
    })
    return { x: flat(data.x), y: flat(data.y), rows }
  }, [settled])
  const pick = useCallback((k: 'evidence' | 'fit' | 'occam' | 'truth') => v.rows.map((r) => r[k]), [v])
  const argmax = (a: number[]) => a.reduce((b, x, i) => (x > a[b] ? i : b), 0)
  const bestEvidence = argmax(pick('evidence'))
  const bestTruth = argmax(pick('truth'))
  const d = Math.max(0, Math.min(9, degree))
  const row = v.rows[d]
  const key = `${settled.n}/${settled.noise}/${settled.alpha}/${settled.seed}`
  const splitRange = useHeldRange(
    padRange(extentOf([...pick('fit'), ...pick('occam'), ...pick('evidence')]) ?? [-1, 1], 0.05),
    key,
  )
  const truthRange = useHeldRange(
    padRange(extentOf([...pick('evidence'), ...pick('truth')]) ?? [-1, 1], 0.05),
    `e/${key}`,
  )
  const opacity = stale ? 0.4 : 1
  const buildSplit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'best-fit log likelihood', x: DEGREES, y: pick('fit'), colour: tk.tab0, opacity },
            { name: 'log Occam factor', x: DEGREES, y: pick('occam'), colour: tk.tab1, opacity },
            { name: 'log evidence', x: DEGREES, y: pick('evidence'), colour: tk.fg, width: 3, opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'evidence = best fit + Occam factor',
          x: { label: 'polynomial degree', limits: [-0.3, 9.3] },
          y: { label: 'log density (nats)', limits: splitRange },
        },
      ),
    [pick, splitRange, opacity, tk],
  )
  const buildTruth = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'log evidence', x: DEGREES, y: pick('evidence'), colour: tk.fg, width: 3, opacity },
            { name: 'held-out elpd (truth)', x: DEGREES, y: pick('truth'), colour: tk.tab2, dash: 'dashed', opacity },
          ]),
        ],
        {
          figure: fig,
          title: 'evidence against the truth',
          x: { label: 'polynomial degree', limits: [-0.3, 9.3] },
          y: { label: 'log density (nats)', limits: truthRange },
        },
      ),
    [pick, truthRange, opacity, tk],
  )
  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: v.x, y: v.y, colour: tk.tab0 }]),
          lines([{ name: 'posterior mean', x: GRID_X, y: row.curve, colour: tk.tab1, opacity }]),
        ],
        {
          figure: fig,
          title: `posterior mean, degree ${d}`,
          x: { label: 'x', limits: [-1.05, 1.05] },
          y: { label: 'y', limits: [-2, 2] },
        },
      ),
    [v, row, d, opacity, tk],
  )
  const handle = (
    <DraggableLine
      axis="x"
      value={d}
      onChange={(x) => setDegree(Math.max(0, Math.min(9, Math.round(x))))}
      min={0}
      max={9}
      step={1}
      label="degree"
    />
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="The evidence against polynomial degree"
      caption="Bayesian polynomial regression of degree 0 to 9 on n points of y = sin(πx) + σε, with a N(0, 1/α) prior on every coefficient and the noise level known. Left: the log evidence (thick) is the best-fit log likelihood, which rises with the degree, plus the log Occam factor, which falls as each new coefficient is pinned down by the data. Middle: the log evidence beside the truth it competes with, the elpd of each posterior predictive on n new points, measured on 2,000 fresh points. Right: the data and the posterior mean at the degree marked. Drag the vertical line to change the degree. A larger α (a narrower prior) makes extra coefficients cheaper, because the prior already concentrates where the data put them."
      controls={
        <>
          <NumberField
            label="data points n"
            value={n}
            onChange={setN}
            min={5}
            max={200}
            integer
            ladder={[10, 20, 50, 100]}
            slider={false}
          />
          <NumberField
            label="noise σ (known to the model)"
            value={noise}
            onChange={setNoise}
            min={0.05}
            max={1}
            step={0.05}
            slider={false}
          />
          <NumberField
            label="prior precision α of each weight"
            value={alpha}
            onChange={setAlpha}
            min={0.001}
            max={100}
            log
            ladder={[0.01, 0.1, 1, 10]}
            slider={false}
          />
          <NumberField label="dataset" value={seed} onChange={setSeed} min={1} max={999} integer slider={false} />
          <NumberField
            label="degree shown"
            value={degree}
            onChange={setDegree}
            min={0}
            max={9}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'degree with the largest evidence', value: `${bestEvidence}` },
        { label: 'degree with the best held-out elpd', value: `${bestTruth}` },
        {
          label: `degree ${d}: log evidence = fit + Occam`,
          value: `${fmt(row.evidence)} = ${fmt(row.fit)} + (${fmt(row.occam)})`,
        },
        { label: `degree ${d}: effective parameters γ of ${d + 1}`, value: fmt(row.gamma) },
      ]}
    >
      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.95}
          build={buildSplit}
          overlay={handle}
        />
        <ResponsiveChart
          className="min-w-0"
          aspect={720 / 280}
          narrowAspect={0.95}
          build={buildTruth}
          overlay={handle}
        />
        <ResponsiveChart className="min-w-0" aspect={720 / 280} narrowAspect={0.95} build={buildFit} />
      </div>
    </FigureFrame>
  )
}
