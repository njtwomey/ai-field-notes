import { useCallback, useMemo } from 'react'
import { gaussianClasses } from 'omai-engine/datasets'
import { kNeighboursClassifier } from 'omai-engine/learn'
import { keyFromPath } from 'omai-engine/random'
import { linspace, tensor, toFlat } from 'omai-engine/tensor'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const X_RANGE: [number, number] = [-4, 4]
const GRID = toFlat(linspace(X_RANGE[0], X_RANGE[1], 241))
const fmt = (v: number) => (Number.isFinite(v) ? formatNumber(Number(v.toPrecision(3))) : '—')

/**
 * Two unit-variance Gaussian classes on the line with means rescaled to d′ apart (omai's gaussianClasses at the means
 * −1 and 1), half the points in each class, and the exact posterior η(x) = P(y = 1 | x) under equal priors.
 */
function twoGaussians(seed: number, m: number, separation: number) {
  const { data, truth } = gaussianClasses(keyFromPath(0, 'nn-limit', seed), {
    means: [[-1], [1]],
    n: m,
    separation,
  })
  const xs = toFlat(data.x)
  const ys = toFlat(data.y)
  // The posterior is [n, 2]; its second column is P(y = 1 | x).
  const posterior = (at: number[]) => {
    if (!truth.posterior) return at.map(() => NaN)
    const p = toFlat(truth.posterior(tensor(at.map((v) => [v]))))
    return at.map((_, i) => p[2 * i + 1])
  }
  return { xs, ys, posterior }
}

/**
 * The mechanism behind the Cover–Hart limit: as m grows the nearest training point to a query x comes ever closer, so
 * its posterior η(x′) approaches η(x), but its label stays one random draw. The 1-NN rule's conditional error at x
 * tends to 2η(x)(1 − η(x)), not to the Bayes error min(η(x), 1 − η(x)).
 */
export function NearestNeighbourLimit() {
  const t = useTokens()
  const { values, set } = useParams({ m: 100, separation: 1.5, query: 0.4, seed: 1 })
  const { m, separation, query, seed } = values

  const data = useMemo(() => {
    const d = twoGaussians(seed, m, separation)
    const model = kNeighboursClassifier({ nNeighbors: 1 }).fit({ x: d.xs.map((v) => [v]), y: d.ys })
    return { ...d, eta: d.posterior(GRID), model }
  }, [m, separation, seed])

  const at = useMemo(() => {
    const index = data.model.neighbours([[query]])[0].indices[0]
    const xNear = data.xs[index]
    const yNear = data.ys[index]
    const [eta, etaNear] = data.posterior([query, xNear])
    return { xNear, yNear, eta, etaNear }
  }, [data, query])

  const dense = m > 2000
  const { eta, etaNear } = at
  const bayes = Math.min(eta, 1 - eta)
  const conditional = eta * (1 - etaNear) + (1 - eta) * etaNear
  const limit = 2 * eta * (1 - eta)

  const build = useCallback(
    (fig: Figure) => {
      const byClass = (c: number) => data.xs.filter((_, i) => data.ys[i] === c)
      const zeros = byClass(0)
      const ones = byClass(1)
      const look = dense ? { size: 2, opacity: 0.85 } : { size: 5, opacity: 0.75 }
      return cartesian(
        [
          lines([{ name: 'posterior η(x)', x: GRID, y: data.eta, colour: t.fg, width: 2 }]),
          points([
            ...(zeros.length > 0
              ? [{ name: 'label 0', x: zeros, y: zeros.map(() => 0), colour: t.tab0, outline: !dense, ...look }]
              : []),
            ...(ones.length > 0
              ? [{ name: 'label 1', x: ones, y: ones.map(() => 1), colour: t.tab1, outline: !dense, ...look }]
              : []),
            {
              name: 'nearest neighbour x′',
              x: [at.xNear],
              y: [at.yNear],
              colour: t.fg,
              size: 12,
              symbol: 'diamond',
            },
            { name: 'η at x′', x: [at.xNear], y: [etaNear], colour: t.fg, size: 7, symbol: 'diamond' },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'input x', limits: X_RANGE },
          y: { label: 'η(x) = P(y = 1 | x), and labels', limits: [-0.08, 1.08] },
        },
      )
    },
    [data, dense, at, etaNear, t],
  )
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Why the nearest neighbour's error does not reach the Bayes error"
      purpose="The nearest training point converges to the query, so its posterior converges to the query's; its label remains one random draw from that posterior."
      controls={
        <>
          <NumberField
            label="training points m"
            value={m}
            onChange={(v) => set({ m: v })}
            min={1}
            max={20000}
            integer
            log
            ladder={[10, 100, 1000, 10000]}
            slider={false}
          />
          <NumberField
            label="class separation d′"
            value={separation}
            onChange={(v) => set({ separation: v })}
            min={0.5}
            max={4}
            step={0.1}
          />
          <NumberField
            label="query x"
            value={query}
            onChange={(v) => set({ query: v })}
            min={X_RANGE[0]}
            max={X_RANGE[1]}
            step={0.01}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={9999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: 'distance to nearest neighbour', value: fmt(Math.abs(at.xNear - query)) },
        { label: 'η(x), η(x′)', value: `${fmt(eta)}, ${fmt(etaNear)}` },
        { label: 'Bayes error at x', value: fmt(bayes) },
        { label: '1-NN error at x, this neighbour', value: fmt(conditional) },
        { label: 'limit 2η(1 − η)', value: fmt(limit) },
      ]}
      caption="Two Gaussian classes on the line with equal priors; the ink curve is the posterior η(x) = P(y = 1 | x), and the training points sit at height 0 or 1 by label. Drag the vertical line to move the query x. The large ink point is its nearest training point x′, and the small ink point on the curve is η(x′). The 1-NN rule predicts the label of x′, so its error at x, averaged over the labels of x and x′, is η(x)(1 − η(x′)) + (1 − η(x))η(x′). As m grows the distance |x − x′| shrinks, η(x′) approaches η(x), and this error approaches 2η(x)(1 − η(x)), which exceeds the Bayes error min(η(x), 1 − η(x)) everywhere except where η is 0, ½ or 1."
    >
      <ResponsiveChart
        aspect={720 / 320}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            axis="x"
            value={query}
            onChange={(v) => set({ query: v })}
            min={X_RANGE[0]}
            max={X_RANGE[1]}
            step={0.01}
            label="x"
          />
        }
      />
    </FigureFrame>
  )
}
