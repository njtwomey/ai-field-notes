import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  basisPursuitDenoising,
  coherenceSparsityBound,
  iterativeHardThresholding,
  linprogInteriorPoint,
  matchingPursuit,
  mutualCoherence,
  orthogonalMatchingPursuit,
} from 'omai-engine/optim'
import { item, matmul, norm, sub, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, type Layer, lines, points } from 'omai-render/charts'
import { extentOf, type Figure, niceRange, padRange, type Range } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { cosineSignal, dictionary, I, M, makeTruth, split, type DictId } from './mixture'

type Method = 'omp' | 'mp' | 'bp' | 'lasso' | 'iht'

const DICTS: { value: DictId; label: string }[] = [
  { value: 'spikes', label: 'spikes (64)' },
  { value: 'cosines', label: 'cosines (64)' },
  { value: 'both', label: 'spikes and cosines (128)' },
]
const METHODS: { value: Method; label: string }[] = [
  { value: 'omp', label: 'orthogonal matching pursuit' },
  { value: 'mp', label: 'matching pursuit' },
  { value: 'bp', label: 'basis pursuit' },
  { value: 'lasso', label: 'basis pursuit denoising (lasso)' },
  { value: 'iht', label: 'iterative hard thresholding' },
]

/** Bars of width w centred at the positions xs (empty bins between them). */
const barsAt = (xs: readonly number[], ys: readonly number[], w: number, name: string, colour: string): Layer =>
  histogram(xs, { bins: xs.flatMap((x) => [x - w / 2, x + w / 2]), weights: [...ys], name, colour, opacity: 0.85 })

/** A range that covers every value and zero (bar layers do not count their negative heights). */
const rangeOf = (vs: readonly number[]): Range => niceRange(padRange(extentOf([0, ...vs]) ?? [-1, 1], 0.04))

function code(D: number[][], y: number[], method: Method, s: number, steps: number, lambda: number): number[] {
  // The greedy pursuits stop once ‖r‖ ≤ 10⁻¹⁰ ‖y‖, a squared tolerance; each iteration adds one atom.
  const tol = (1e-10 * Math.hypot(...y)) ** 2
  switch (method) {
    case 'omp':
      return toFlat(orthogonalMatchingPursuit(D, y, { tol, maxIterations: Math.min(s, M) }).coef)
    case 'mp':
      return toFlat(matchingPursuit(D, y, { tol, maxIterations: steps }).coef)
    case 'bp': {
      // A linear program: x = u − v with u, v ≥ 0, minimising 1ᵀ(u + v) subject to D(u − v) = y, by the interior
      // point (the simplex method is far slower on a 64 × 128 basis pursuit).
      const k = D[0].length
      const eq = D.map((row) => [...row, ...row.map((v) => -v)])
      const uv = toFlat(linprogInteriorPoint({ c: Array.from({ length: 2 * k }, () => 1), aEq: eq, bEq: y }).x)
      return Array.from({ length: k }, (_, j) => uv[j] - uv[k + j])
    }
    case 'lasso':
      return toFlat(basisPursuitDenoising(D, y, lambda).coef)
    case 'iht':
      // A fixed step 1/σ²max(D): 1 for one orthonormal basis, 1/2 for the union of two.
      return toFlat(iterativeHardThresholding(D, y, s, { normalized: false, stepSize: M / D[0].length }).coef)
  }
}

function solve(D: number[][], y: number[], method: Method, s: number, steps: number, lambda: number) {
  const x = code(D, y, method, s, steps, lambda)
  return { x, residualNorm: item(norm(sub(y, matmul(D, x)))) }
}

/** The value once it has stopped changing for `ms`: heavy work that read it waits for a slider to settle. */
function useSettled<T>(value: T, ms = 200): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

export function SolverComparison() {
  const tk = useTokens()
  const { values, set } = useParams({
    dict: 'both' as DictId,
    method: 'omp' as Method,
    s: 7,
    steps: 20,
    lambda: 0.1,
    cosines: 3,
    spikes: 4,
    noise: 0,
    seed: 1,
  })
  const { dict, method, s, steps, lambda, cosines, spikes, noise, seed } = values
  const { D, offset } = useMemo(() => dictionary(dict), [dict])
  const mu = useMemo(() => mutualCoherence(D), [D])
  const truth = useMemo(() => makeTruth(cosines, spikes, seed), [cosines, spikes, seed])
  const y = useMemo(() => truth.clean.map((v, i) => v + noise * truth.noise[i]), [truth, noise])

  // The solve runs once the controls settle (it ran on release before), and the last result stays drawn meanwhile.
  const latest = useMemo(
    () => ({ D, offset, truth, y, method, s, steps, lambda }),
    [D, offset, truth, y, method, s, steps, lambda],
  )
  const settled = useSettled(latest)
  const result = useMemo(
    () => solve(settled.D, settled.y, settled.method, settled.s, settled.steps, settled.lambda),
    [settled],
  )

  // What the drawn result was made from, so a new dictionary or signal waits with it.
  const made = settled
  const view = useMemo(() => {
    const { offset, truth } = made
    const x = result.x
    const { cos, spk } = split(x, offset)
    const cosSignal = cosineSignal(cos)
    const approx = I.map((i) => cosSignal[i] + spk[i])
    const nonzeros = x.filter((v) => Math.abs(v) > 1e-6 * Math.max(...x.map(Math.abs))).length
    const err = Math.hypot(...I.map((i) => approx[i] - truth.clean[i])) / Math.hypot(...truth.clean)
    const trueCos = I.filter((k) => truth.cos[k] !== 0)
    const trueSpk = I.filter((i) => truth.spk[i] !== 0)
    return { cos, spk, cosSignal, approx, nonzeros, err, trueCos, trueSpk }
  }, [result, made])

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          points([{ name: 'signal y', x: I, y: made.y, colour: tk.muted, size: 4 }]),
          ...(made.offset.cos >= 0
            ? [lines([{ name: 'cosine part', x: I, y: view.cosSignal, colour: tk.tab1, width: 2.5 }])]
            : []),
          ...(made.offset.spk >= 0 ? [barsAt(I, view.spk, 0.35, 'spike part', tk.tab0)] : []),
          lines([{ name: 'approximation Dx', x: I, y: view.approx, colour: tk.fg, width: 1, dash: 'dashed' }]),
        ],
        {
          figure: fig,
          x: { label: 'sample i', limits: [-0.5, M - 0.5] },
          y: { label: 'value', limits: rangeOf([...made.y, ...view.cosSignal, ...view.spk, ...view.approx]) },
        },
      ),
    [made, view, tk],
  )
  const buildCoefficients = useCallback(
    (fig: Figure) => {
      const trueCos = view.trueCos.map((k) => made.truth.cos[k])
      const trueSpk = view.trueSpk.map((i) => made.truth.spk[i])
      return cartesian(
        [
          ...(made.offset.cos >= 0
            ? [
                barsAt(
                  I.map((k) => k - 0.2),
                  view.cos,
                  0.4,
                  'cosine coefficients',
                  tk.tab1,
                ),
              ]
            : []),
          ...(made.offset.spk >= 0
            ? [
                barsAt(
                  I.map((i) => i + 0.2),
                  view.spk,
                  0.4,
                  'spike coefficients',
                  tk.tab0,
                ),
              ]
            : []),
          points([
            {
              name: 'true cosine coefficients',
              x: view.trueCos.map((k) => k - 0.2),
              y: trueCos,
              colour: tk.fg,
              size: 6,
            },
          ]),
          points([{ name: 'true spikes', x: view.trueSpk.map((i) => i + 0.2), y: trueSpk, colour: tk.fg, size: 6 }]),
        ],
        {
          figure: fig,
          x: { label: 'atom: cosine frequency k, or spike position i', limits: [-0.5, M - 0.5] },
          y: {
            label: 'coefficient',
            limits: rangeOf([
              ...(made.offset.cos >= 0 ? view.cos : []),
              ...(made.offset.spk >= 0 ? view.spk : []),
              ...trueCos,
              ...trueSpk,
            ]),
          },
        },
      )
    },
    [made, view, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="One signal, five solvers, three dictionaries"
      caption="A signal of 64 samples made of a few cosines and a few spikes (grey dots), approximated over the spikes, the cosines of the orthonormal DCT, or both together (128 atoms). Top: the approximation (dashed) and its cosine part (orange line) and spike part (blue stems). Bottom: the coefficients each solver finds, cosines in orange and spikes in blue, with the true coefficients as black dots. Over one basis alone the code is dense; over the union, every method separates the two parts when the signal has few enough atoms, and fails in its own way when it has too many or when the penalty or step budget is wrong."
      controls={
        <>
          <Select label="dictionary" value={dict} onChange={(v) => set({ dict: v })} options={DICTS} />
          <Select label="method" value={method} onChange={(v) => set({ method: v })} options={METHODS} />
          {(method === 'omp' || method === 'iht') && (
            <NumberField
              label="non-zeros s"
              value={s}
              onChange={(v) => set({ s: v })}
              min={1}
              max={32}
              step={1}
              integer
            />
          )}
          {method === 'mp' && (
            <NumberField
              label="steps"
              value={steps}
              onChange={(v) => set({ steps: v })}
              min={1}
              max={500}
              integer
              log
              ladder={[5, 20, 100, 500]}
            />
          )}
          {method === 'lasso' && (
            <NumberField
              label="penalty λ"
              value={lambda}
              onChange={(v) => set({ lambda: v })}
              min={0.001}
              max={10}
              log
              ladder={[0.01, 0.1, 1]}
            />
          )}
          <NumberField
            label="cosines in the signal"
            value={cosines}
            onChange={(v) => set({ cosines: v })}
            min={0}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="spikes in the signal"
            value={spikes}
            onChange={(v) => set({ spikes: v })}
            min={0}
            max={16}
            step={1}
            integer
          />
          <NumberField
            label="noise σ"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.5}
            ladder={[0, 0.05, 0.2]}
          />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={999} integer />
        </>
      }
      readouts={[
        { label: 'non-zeros found', value: `${view.nonzeros} (true ${cosines + spikes})` },
        { label: 'relative error against the clean signal', value: formatNumber(view.err) },
        { label: 'residual norm', value: formatNumber(result.residualNorm) },
        { label: 'coherence μ', value: formatNumber(mu) },
        { label: 'guaranteed recovery below', value: `${formatNumber(coherenceSparsityBound(mu))} non-zeros` },
      ]}
    >
      <div className="flex flex-col gap-4">
        <ResponsiveChart aspect={720 / 240} narrowAspect={1.6} build={buildSignal} />
        <ResponsiveChart aspect={720 / 220} narrowAspect={1.7} build={buildCoefficients} />
      </div>
    </FigureFrame>
  )
}
