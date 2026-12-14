import { useCallback, useMemo } from 'react'
import { normal } from 'omai-engine/dists'
import { infoNce, mineBound, nwjBound } from 'omai-engine/information'
import { Generator, keyFromPath } from 'omai-engine/random'
import { add, item, mul, reshape, sub } from 'omai-engine/tensor'
import { band, cartesian, lines, referenceLines } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { DraggableLine, FigureFrame, NumberField, ResponsiveChart, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

/** True mutual information values along the x-axis, in nats. */
const GRID = Array.from({ length: 17 }, (_, i) => i * 0.5)
/** Batches drawn at each value, for the mean and the spread. */
const REPEATS = 6
const ESTIMATORS = ['InfoNCE', 'NWJ', 'DV (MINE)'] as const

/**
 * The three estimates from one batch of n Gaussian pairs scored by the optimal critic: x ~ N(0, 1), y = ρ x + √(1 − ρ²) ε,
 * and the n × n scores log p(y_j | x_i) − log p(y_j), positives on the diagonal.
 */
function estimates(seed: number, at: number, r: number, mi: number, n: number): number[] {
  // The correlation of a standard Gaussian pair whose mutual information is I = −½ log(1 − ρ²).
  const rho = Math.sqrt(1 - Math.exp(-2 * mi))
  const sd = Math.sqrt(1 - rho * rho)
  const g = new Generator(keyFromPath(0, 'mi-bounds', seed, at, r))
  const x = g.normal([n, 1])
  const y = reshape(add(mul(x, rho), g.normal([n, 1], 0, sd)), [1, n])
  const scores = sub(normal(mul(x, rho), sd).logProb(y), normal(0, 1).logProb(y))
  // NWJ's optimal critic is the log density ratio plus one.
  return [item(infoNce(scores)), item(nwjBound(add(scores, 1))), item(mineBound(scores))]
}

/** Mean and standard deviation of each estimator over the repeated batches. */
function summarise(rows: number[][]): { mean: number[]; sd: number[] } {
  const mean = ESTIMATORS.map((_, k) => rows.reduce((a, r) => a + r[k], 0) / rows.length)
  const sd = ESTIMATORS.map((_, k) =>
    Math.sqrt(rows.reduce((a, r) => a + (r[k] - mean[k]) ** 2, 0) / Math.max(1, rows.length - 1)),
  )
  return { mean, sd }
}

/**
 * InfoNCE, NWJ and Donsker-Varadhan estimates of the mutual information of a correlated Gaussian pair, each with the
 * optimal critic, against the true value. InfoNCE flattens at log N; NWJ is right on average but its spread grows
 * exponentially with the true value.
 */
export function MiBounds() {
  const t = useTokens()
  const { values, set } = useParams({ n: 64, mi: 3, seed: 1 })
  const { n, mi, seed } = values
  const slot = useMemo(() => [t.tab0, t.tab1, t.tab2], [t])

  const curves = useMemo(
    () =>
      GRID.map((value, at) => summarise(Array.from({ length: REPEATS }, (_, r) => estimates(seed, at, r, value, n)))),
    [n, seed],
  )

  // The estimates at the dragged value, from more batches than the curves use.
  const here = useMemo(
    () => summarise(Array.from({ length: 4 * REPEATS }, (_, r) => estimates(seed, 1000, r, mi, n))),
    [seed, mi, n],
  )
  const logN = Math.log(n)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'true $I$', x: [0, 8], y: [0, 8], colour: t.fg, dash: 'dashed' }]),
          referenceLines({ y: [{ value: logN, label: '$\\log N$' }] }, { colour: t.muted, dash: 'dashed' }),
          band(
            ESTIMATORS.map((_, k) => ({
              x: GRID,
              upper: curves.map((c) => c.mean[k] + c.sd[k]),
              lower: curves.map((c) => c.mean[k] - c.sd[k]),
              colour: slot[k],
              opacity: 0.15,
            })),
          ),
          lines(
            ESTIMATORS.map((name, k) => ({
              name,
              x: GRID,
              y: curves.map((c) => c.mean[k]),
              colour: slot[k],
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          x: { label: 'true mutual information $I$ (nats)', limits: [0, 8] },
          y: { label: 'estimate (nats)', limits: [-2, 10] },
        },
      ),
    [curves, logN, slot, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Lower bounds on mutual information against the truth"
      caption={`Pairs $(x, y)$ are standard Gaussians with correlation $\\rho$, chosen so the true mutual information $I = -\\frac{1}{2} \\log(1 - \\rho^2)$ runs along the x-axis. Every estimator uses the optimal critic, the exact log density ratio, so all of its error comes from having $N$ samples. Lines are means over ${REPEATS} batches of $N$ pairs; bands are ± one standard deviation. InfoNCE stays below $\\log N$ (horizontal line) at any $I$. NWJ is right on average, but its spread grows like $e^I$. Drag the vertical line to read the estimates at one value of $I$; change $N$ to move the InfoNCE ceiling.`}
      controls={
        <>
          <NumberField
            label="batch size $N$"
            value={n}
            onChange={(v) => set({ n: v })}
            min={4}
            max={512}
            integer
            ladder={[16, 64, 256, 512]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: '$\\log N$', value: formatNumber(logN) },
        ...ESTIMATORS.map((name, k) => ({
          label: `${name} at $I$ = ${formatNumber(mi)}`,
          value: `${formatNumber(here.mean[k])} ± ${formatNumber(here.sd[k])}`,
        })),
      ]}
    >
      <ResponsiveChart
        aspect={720 / 360}
        narrowAspect={1.2}
        build={build}
        overlay={
          <DraggableLine
            colour={t.tab3}
            axis="x"
            value={mi}
            onChange={(v) => set({ mi: Math.min(8, Math.max(0, Math.round(v * 10) / 10)) })}
            min={0}
            max={8}
            step={0.1}
            label="$I$"
          />
        }
      />
    </FigureFrame>
  )
}
