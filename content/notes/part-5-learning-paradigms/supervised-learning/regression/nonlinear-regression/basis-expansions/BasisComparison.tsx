import { useCallback, useMemo } from 'react'
import { cartesian, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { curve } from 'omai-engine/datasets'
import { cond } from 'omai-engine/numerics/linalg'
import { polyvander } from 'omai-engine/numerics/polynomial'
import { keyFromPath } from 'omai-engine/random'
import { add, exp, item, linspace, mul, sin, square, sub, toFlat, type Value } from 'omai-engine/tensor'
import { basisSize, design, fitBasis, type BasisKind } from '../_shared/bases'

const GRID = Array.from(toFlat(linspace(0, 1, 201)))
const NOISE = 0.2
/** A trend, one slow wave and a narrow bump at 0.7: not periodic on [0, 1], and with one local feature. */
const truth = (x: number) =>
  2 * x + 0.6 * Math.sin(2 * Math.PI * x) + 1.2 * Math.exp(-((x - 0.7) ** 2) / (2 * 0.04 ** 2))
const truthTensor = (x: Value): Value =>
  add(add(mul(x, 2), mul(sin(mul(x, 2 * Math.PI)), 0.6)), mul(exp(mul(square(sub(x, 0.7)), -1 / (2 * 0.04 ** 2))), 1.2))

const KINDS: BasisKind[] = ['polynomial', 'fourier', 'rbf', 'haar']
const NAMES: Record<BasisKind, string> = {
  polynomial: 'polynomial',
  fourier: 'Fourier',
  rbf: 'radial basis',
  haar: 'Haar wavelet',
}
type Shown = BasisKind | 'none'
const SHOWN: { value: Shown; label: string }[] = [
  { value: 'none', label: 'none' },
  ...KINDS.map((k) => ({ value: k as Shown, label: NAMES[k] })),
]

export function BasisComparison() {
  const t = useTokens()
  const colour = useMemo<Record<BasisKind, string>>(
    () => ({ polynomial: t.tab1, fourier: t.tab2, rbf: t.tab3, haar: t.tab4 }),
    [t],
  )
  const { values: p, set } = useParams({
    M: 16,
    n: 80,
    seed: 1,
    polynomial: true as boolean,
    fourier: true as boolean,
    rbf: true as boolean,
    haar: false as boolean,
    shown: 'rbf' as Shown,
  })
  const on = useMemo<Record<BasisKind, boolean>>(
    () => ({ polynomial: p.polynomial, fourier: p.fourier, rbf: p.rbf, haar: p.haar }),
    [p.polynomial, p.fourier, p.rbf, p.haar],
  )

  const data = useMemo(() => {
    const g = curve(keyFromPath(0, p.seed), { fn: truthTensor, n: p.n, noise: NOISE })
    return { x: Array.from(toFlat(g.data.x)), y: Array.from(toFlat(g.data.y)) }
  }, [p.n, p.seed])

  const fits = useMemo(
    () =>
      Object.fromEntries(KINDS.map((k) => [k, fitBasis(k, data.x, data.y, p.M, GRID)])) as Record<
        BasisKind,
        ReturnType<typeof fitBasis>
      >,
    [data, p.M],
  )
  const errors = useMemo(
    () =>
      Object.fromEntries(
        KINDS.map((k) => [k, fits[k].curve.reduce((s, v, i) => s + (v - truth(GRID[i])) ** 2, 0) / GRID.length]),
      ) as Record<BasisKind, number>,
    [fits],
  )
  // Condition numbers of the polynomial design: raw powers 1, x, …, x^(M−1) against Legendre polynomials.
  const conditioning = useMemo(
    () => ({
      raw: Math.log10(item(cond(polyvander(data.x, p.M - 1)))),
      legendre: Math.log10(item(cond(design('polynomial', data.x, p.M)))),
    }),
    [data, p.M],
  )

  const basisCurves = useMemo(() => {
    if (p.shown === 'none') return null
    const H = design(p.shown, GRID, p.M)
    const m = H[0].length
    return {
      x: Array.from({ length: m }, () => [...GRID, NaN]).flat(),
      y: Array.from({ length: m }, (_, j) => [...H.map((row) => row[j]), NaN]).flat(),
    }
  }, [p.shown, p.M])

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'data', x: data.x, y: data.y, colour: t.tab0, size: 5, opacity: 0.7 }]),
          lines([
            { name: 'true curve', x: GRID, y: GRID.map(truth), colour: t.muted, dash: 'dashed', width: 1 },
            ...KINDS.filter((k) => on[k]).map((k) => ({
              name: NAMES[k],
              x: GRID,
              y: fits[k].curve,
              colour: colour[k],
            })),
          ]),
        ],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'y', limits: [-1, 4] } },
      ),
    [data, fits, on, colour, t],
  )

  const buildBasis = useCallback(
    (fig: Figure) =>
      cartesian(
        basisCurves && p.shown !== 'none'
          ? [
              lines([
                {
                  name: `${NAMES[p.shown]} basis functions`,
                  x: basisCurves.x,
                  y: basisCurves.y,
                  colour: colour[p.shown],
                  width: 1,
                  opacity: 0.7,
                },
              ]),
            ]
          : [lines([{ name: 'no basis shown', x: [0, 1], y: [0, 0], colour: t.muted, width: 0.5 }])],
        { figure: fig, x: { label: 'x', limits: [0, 1] }, y: { label: 'hₘ(x)' } },
      ),
    [basisCurves, p.shown, colour, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One dataset, four bases"
      caption={
        <>
          The same noisy sample of a trend plus a slow wave and a narrow bump at x = 0.7, fitted by least squares on M
          basis functions of each kind. Polynomials are global: fitting the bump makes them ripple everywhere. The
          Fourier series has period 1, so it must also join the low left end to the high right end and rings at both.
          Radial basis functions are local and follow the bump without disturbing the rest. Haar wavelets give a step
          function on 2^J equal cells (they use the largest power of two up to M). The lower panel draws the basis
          functions of one kind. The readouts give each fit's mean squared distance to the true curve, and the condition
          number of the polynomial design in raw powers and in Legendre polynomials, which span the same functions.
        </>
      }
      controls={
        <>
          <NumberField
            label="basis functions M"
            integer
            value={p.M}
            onChange={(v) => set({ M: v })}
            min={2}
            max={32}
            ladder={[4, 8, 16, 24]}
            slider={false}
          />
          <NumberField
            label="points n"
            integer
            value={p.n}
            onChange={(v) => set({ n: v })}
            min={20}
            max={400}
            ladder={[40, 80, 200]}
            slider={false}
          />
          <NumberField label="seed" integer value={p.seed} onChange={(v) => set({ seed: v })} min={0} />
          <Toggle label="polynomial" value={p.polynomial} onChange={(v) => set({ polynomial: v })} />
          <Toggle label="Fourier" value={p.fourier} onChange={(v) => set({ fourier: v })} />
          <Toggle label="radial basis" value={p.rbf} onChange={(v) => set({ rbf: v })} />
          <Toggle label="Haar wavelet" value={p.haar} onChange={(v) => set({ haar: v })} />
          <Select label="draw the basis of" value={p.shown} options={SHOWN} onChange={(v) => set({ shown: v })} />
        </>
      }
      readouts={[
        ...KINDS.map((k) => ({
          label: `error, ${NAMES[k]}${k === 'haar' ? ` (${basisSize('haar', p.M)} functions)` : ''}`,
          value: formatNumber(errors[k]),
        })),
        { label: 'log₁₀ condition number, raw powers', value: formatNumber(conditioning.raw) },
        { label: 'log₁₀ condition number, Legendre', value: formatNumber(conditioning.legendre) },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 280} narrowAspect={1.3} build={buildFit} />
        <ResponsiveChart aspect={720 / 170} narrowAspect={2} build={buildBasis} />
      </div>
    </FigureFrame>
  )
}
