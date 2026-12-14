import { useCallback, useMemo } from 'react'
import { band, cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { argmax, neg, toFlat } from 'omai-engine/tensor'
import { iterate } from 'omai-engine/trace'
import {
  bayesianOptimisationAlgorithm,
  expectedImprovement,
  lowerConfidenceBound,
  maxValueEntropySearch,
  probabilityOfImprovement,
} from 'omai-engine/tune'
import { FORRESTER_BOX, FORRESTER_KERNEL, forresterCurve, forresterObjective } from '../../_shared/forrester'

const GRID = 201

/** A score rescaled to [0, 1] over the grid, for drawing several acquisitions on one axis, and its argmax. */
function rescaled(a: readonly number[]) {
  const lo = Math.min(...a)
  const hi = Math.max(...a)
  const span = hi - lo || 1
  return { y: a.map((v) => (v - lo) / span), arg: toFlat(argmax([...a]))[0] }
}

/** Five acquisition functions scoring the same Gaussian-process posterior on the Forrester function. */
export function AcquisitionGallery() {
  const t = useTokens()
  const { values, set } = useParams({ n: 4, seed: 3, xi: 0, beta: 4 })
  const { n, seed, xi, beta } = values

  const result = useMemo(() => {
    // Thompson sampling's state also carries the posterior mean and sd, and the draw that chose its point.
    const alg = bayesianOptimisationAlgorithm(forresterObjective, FORRESTER_BOX, {
      acquisition: 'thompson',
      init: n,
      grid: GRID,
      kernel: FORRESTER_KERNEL,
    })
    const s = Array.from(iterate(alg, { maxSteps: 0, seed }), (x) => x.state)[0]
    const grid = s.grid.map((p) => p[0])
    const mean = [...s.mean]
    const sd = [...s.sd]
    const scores = {
      pi: rescaled(toFlat(probabilityOfImprovement(mean, sd, s.best, xi))),
      ei: rescaled(toFlat(expectedImprovement(mean, sd, s.best, xi))),
      // The confidence bound −(μ − √β σ): omai's lower bound takes the multiplier of σ, here √β.
      lcb: rescaled(toFlat(neg(lowerConfidenceBound(mean, sd, Math.sqrt(beta))))),
      mes: rescaled(
        toFlat(maxValueEntropySearch(mean, sd, { samples: 10, key: keyFromPath(0, 'mes', seed), best: s.best })),
      ),
    }
    return {
      grid,
      truth: forresterCurve(grid),
      mean,
      upper: mean.map((m, i) => m + 2 * sd[i]),
      lower: mean.map((m, i) => m - 2 * sd[i]),
      draw: s.draw ? [...s.draw] : mean,
      drawArg: s.nextIndex,
      xs: s.x.map((p) => p[0]),
      ys: [...s.y],
      best: s.best,
      scores,
    }
  }, [n, seed, xi, beta])

  const r = result
  const acquisitions = useMemo(
    () =>
      [
        { key: 'pi', name: 'probability of improvement', colour: t.tab6 },
        { key: 'ei', name: 'expected improvement', colour: t.tab3 },
        { key: 'lcb', name: 'confidence bound', colour: t.tab4 },
        { key: 'mes', name: 'max-value entropy search', colour: t.tab7 },
      ] as const,
    [t],
  )

  const buildPosterior = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          band([
            {
              name: '$\\mu_t \\pm 2\\sigma_t$',
              x: r.grid,
              lower: r.lower,
              upper: r.upper,
              colour: t.tab0,
              opacity: 0.18,
            },
          ]),
          lines([
            { name: 'objective $f$', x: r.grid, y: r.truth, colour: t.muted, width: 1, opacity: 0.7, dash: 'dashed' },
            { name: 'posterior mean $\\mu_t$', x: r.grid, y: r.mean, colour: t.tab0, width: 2 },
            { name: 'posterior draw', x: r.grid, y: r.draw, colour: t.tab2, width: 1.5 },
            { name: 'incumbent $f^*_t$', x: [0, 1], y: [r.best, r.best], colour: t.muted, width: 1, opacity: 0.7 },
          ]),
          points([
            { name: 'evaluations', x: r.xs, y: r.ys, colour: t.tab1, size: 8 },
            { name: 'minimum of the draw', x: [r.grid[r.drawArg]], y: [r.draw[r.drawArg]], colour: t.fg, size: 9 },
          ]),
        ],
        {
          figure: fig,
          title: 'posterior',
          x: { label: 'hyperparameter $\\lambda$', limits: [0, 1] },
          y: { label: '$f(\\lambda)$', limits: [-12, 20] },
        },
      ),
    [r, t],
  )
  const buildScores = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines(
            acquisitions.map((a) => ({ name: a.name, x: r.grid, y: r.scores[a.key].y, colour: a.colour, width: 2 })),
          ),
          points(
            acquisitions.map((a) => ({
              name: a.name,
              x: [r.grid[r.scores[a.key].arg]],
              y: [1],
              colour: a.colour,
              size: 9,
            })),
          ),
        ],
        {
          figure: fig,
          title: 'acquisitions',
          x: { label: 'hyperparameter $\\lambda$', limits: [0, 1] },
          y: { label: 'score, rescaled to $[0, 1]$', limits: [0, 1.05] },
        },
      ),
    [r, acquisitions],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Four acquisitions and a Thompson draw on one posterior"
      caption="Top: the Forrester objective (grey dashed), the $t$ evaluations (orange), the Gaussian-process posterior after them (mean and ±2 sd band, blue), the incumbent (grey horizontal line), and one joint draw from the posterior (green) with its minimum marked by an ink dot: Thompson sampling would evaluate there. Bottom: probability of improvement (purple), expected improvement (yellow), the confidence bound $-(\mu - \sqrt{\beta}\,\sigma)$ (pink) and max-value entropy search (red) over the 201 candidates, each rescaled to $[0, 1]$ so their shapes can be compared; the dots mark each one's maximum, the point it would evaluate next. Raise $\xi$ to move PI and EI away from the incumbent, raise $\beta$ to widen the confidence bound, and change the seed for another design and another draw."
      controls={
        <>
          <NumberField
            label="evaluations $t$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={2}
            max={15}
            integer
            ladder={[3, 4, 6, 10]}
          />
          <NumberField
            label="seed (design and draws)"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={0}
            max={99}
            integer
            ladder={[1, 2, 3, 4]}
          />
          <NumberField
            label="margin $\xi$ of PI and EI"
            value={xi}
            onChange={(v) => set({ xi: v })}
            min={0}
            max={5}
            ladder={[0, 0.1, 0.5, 1]}
          />
          <NumberField
            label="confidence weight $\beta$"
            value={beta}
            onChange={(v) => set({ beta: v })}
            min={0}
            max={100}
            ladder={[0.25, 1, 4, 16]}
          />
        </>
      }
      readouts={[
        { label: 'incumbent $f^*_t$', value: formatNumber(r.best) },
        { label: 'PI chooses $\\lambda$', value: formatNumber(r.grid[r.scores.pi.arg]) },
        { label: 'EI chooses $\\lambda$', value: formatNumber(r.grid[r.scores.ei.arg]) },
        { label: 'bound chooses $\\lambda$', value: formatNumber(r.grid[r.scores.lcb.arg]) },
        { label: 'MES chooses $\\lambda$', value: formatNumber(r.grid[r.scores.mes.arg]) },
        { label: 'Thompson chooses $\\lambda$', value: formatNumber(r.grid[r.drawArg]) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 312} narrowAspect={1.5} build={buildPosterior} />
        <ResponsiveChart aspect={720 / 208} narrowAspect={2.2} build={buildScores} />
      </div>
    </FigureFrame>
  )
}
