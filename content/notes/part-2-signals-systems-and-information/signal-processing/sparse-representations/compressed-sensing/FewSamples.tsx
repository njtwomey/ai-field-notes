import { useCallback, useMemo } from 'react'
import { iterativeHardThresholding, linprogInteriorPoint, orthogonalMatchingPursuit } from 'omai-engine/optim'
import { dct } from 'omai-engine/numerics/fourier'
import { Generator, keyFromPath } from 'omai-engine/random'
import { div, eye, maximum, norm, toArray, toFlat } from 'omai-engine/tensor'
import { cartesian, histogram, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, useParams, useTokens, Choice, Select } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'

const N = 128
/** The cosines are drawn from DCT indices 1 to this; most lie above the Nyquist rate of a few dozen even samples. */
const BAND = 100
/** The orthonormal DCT-II matrix, one cosine per row: the DCT of every column of the identity. */
const C = toArray(dct(eye(N), 2, { norm: 'ortho', axis: 0 })) as number[][]
const TIME = Array.from({ length: N }, (_, i) => i)

type Method = 'bp' | 'omp' | 'iht' | 'l2'
type Sampling = 'random' | 'even'

const SAMPLINGS: { value: Sampling; label: string }[] = [
  { value: 'random', label: 'random times' },
  { value: 'even', label: 'evenly spaced' },
]
const METHODS: { value: Method; label: string }[] = [
  { value: 'bp', label: 'basis pursuit (least $\\ell_1$)' },
  { value: 'omp', label: 'orthogonal matching pursuit' },
  { value: 'iht', label: 'iterative hard thresholding (knows s)' },
  { value: 'l2', label: 'least energy (least $\\ell_2$)' },
]

/** An s-sparse DCT spectrum and m sample times, random or evenly spaced, from one seed. */
function problem(s: number, m: number, seed: number, sampling: Sampling) {
  const freqs = toFlat(new Generator(keyFromPath(0, seed, 'freqs')).permutation(BAND))
    .slice(0, s)
    .map((f) => f + 1)
  // Two uniforms per cosine: one for the sign, one for the size.
  const u = toFlat(new Generator(keyFromPath(0, seed, 'amps')).uniform([2 * s]))
  const c = new Array<number>(N).fill(0)
  freqs.forEach((f, i) => (c[f] = (u[2 * i] < 0.5 ? -1 : 1) * (0.6 + u[2 * i + 1])))
  // x = Cᵀc: the signal is the inverse DCT of its spectrum.
  const x = TIME.map((i) => C.reduce((acc, row, k) => acc + row[i] * c[k], 0))
  const times =
    sampling === 'even'
      ? Array.from({ length: m }, (_, j) => Math.floor((j * N) / m))
      : toFlat(new Generator(keyFromPath(0, seed, 'times')).permutation(N))
          .slice(0, m)
          .sort((a, b) => a - b)
  // Row r of A is the inverse DCT evaluated at time t_r: y = A c holds the samples.
  const A = times.map((t) => C.map((row) => row[t]))
  return { c, x, times, A, y: times.map((t) => x[t]) }
}

function recover(method: Method, A: number[][], y: number[], s: number): number[] {
  if (method === 'l2') {
    // The rows of A are orthonormal (rows of an orthogonal matrix), so the minimum-norm solution is Aᵀy.
    const c = new Array<number>(N).fill(0)
    A.forEach((row, r) => row.forEach((v, k) => (c[k] += v * y[r])))
    return c
  }
  if (method === 'bp') {
    // Basis pursuit as a linear program: c = u − v with u, v ≥ 0, minimising 1ᵀ(u + v) subject to A(u − v) = y.
    const eq = A.map((row) => [...row, ...row.map((v) => -v)])
    const uv = toFlat(linprogInteriorPoint({ c: Array.from({ length: 2 * N }, () => 1), aEq: eq, bEq: y }).x)
    return Array.from({ length: N }, (_, k) => (Number.isFinite(uv[k] - uv[N + k]) ? uv[k] - uv[N + k] : 0))
  }
  if (method === 'omp') {
    // Atoms scaled to unit norm (a zero atom left as it is), so each step picks by normalised correlation; the
    // coefficients are scaled back. The tolerance is |r| ≤ 10⁻⁶ |y|, as a squared norm.
    const scale = maximum(norm(A, 2, 0), 1e-300)
    const tol = (1e-6 * Math.hypot(...y)) ** 2
    return toFlat(div(orthogonalMatchingPursuit(div(A, scale), y, { tol }).coef, scale))
  }
  // A fixed unit step: the rows of A are orthonormal, so σmax(A) = 1.
  return toFlat(iterativeHardThresholding(A, y, s, { normalized: false, stepSize: 1, maxIterations: 2000 }).coef)
}

export function FewSamples() {
  const tk = useTokens()
  const { values, set } = useParams({
    m: 32,
    s: 5,
    sampling: 'random' as Sampling,
    method: 'bp' as Method,
    seed: 1,
  })
  const { m, s, sampling, method, seed } = values
  const p = useMemo(() => problem(s, m, seed, sampling), [s, m, seed, sampling])
  const ch = useMemo(() => recover(method, p.A, p.y, s), [method, p, s])
  const xh = useMemo(() => TIME.map((i) => C.reduce((acc, row, k) => acc + row[i] * ch[k], 0)), [ch])

  const err = Math.sqrt(p.c.reduce((a, v, k) => a + (v - ch[k]) ** 2, 0) / p.c.reduce((a, v) => a + v * v, 0))
  const nonzero = ch.filter((v) => Math.abs(v) > 1e-6).length
  const truthK = useMemo(() => TIME.filter((k) => p.c[k] !== 0), [p])
  const top = Math.max(...p.c.map(Math.abs), ...ch.map(Math.abs)) * 1.1
  const lim = Math.max(...p.x.map(Math.abs), ...xh.map(Math.abs)) * 1.1

  const buildSignal = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            { name: 'true signal', x: TIME, y: p.x, colour: tk.muted },
            { name: 'reconstruction', x: TIME, y: xh, colour: tk.tab0 },
          ]),
          points([{ name: 'samples', x: p.times, y: p.y, colour: tk.fg, size: 8 }]),
        ],
        { figure: fig, x: { label: 'time sample $i$', limits: [-1, N] }, y: { label: 'signal', limits: [-lim, lim] } },
      ),
    [p, xh, lim, tk],
  )
  const buildCoefficients = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          histogram(TIME, {
            bins: TIME.flatMap((k) => [k - 0.4, k + 0.4]),
            weights: ch,
            name: 'recovered',
            colour: tk.tab0,
            opacity: 0.85,
          }),
          points([{ name: 'true', x: truthK, y: truthK.map((k) => p.c[k]), colour: tk.fg, size: 7 }]),
        ],
        {
          figure: fig,
          x: { label: 'DCT index $k$', limits: [-1, N] },
          y: { label: 'coefficient', limits: [-top, top] },
        },
      ),
    [ch, truthK, p, top, tk],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="A whole signal from a few samples"
      caption="A signal of 128 samples made of $s$ cosines (its DCT has $s$ non-zero coefficients) is observed only at the $m$ dots. Top: the true signal (grey) and the reconstruction (blue). Bottom: the true DCT coefficients (dots) and the recovered ones (bars). Basis pursuit and orthogonal matching pursuit recover the signal exactly once $m$ is a few times $s$, even though most cosines oscillate faster than the dots could follow if they were evenly spaced. The least-energy solution never does: it is zero at every unobserved time. Switch to evenly spaced samples and raise the seed to see the regular pattern fail more often."
      controls={
        <>
          <NumberField
            label="samples $m$"
            value={m}
            onChange={(v) => set({ m: v })}
            min={4}
            max={N}
            integer
            ladder={[16, 24, 32, 48, 64]}
          />
          <NumberField
            label="cosines $s$"
            value={s}
            onChange={(v) => set({ s: v })}
            min={1}
            max={30}
            integer
            ladder={[2, 5, 10, 15]}
          />
          <Choice label="sampling" value={sampling} onChange={(v) => set({ sampling: v })} options={SAMPLINGS} />
          <Select width="auto" label="recovery" value={method} onChange={(v) => set({ method: v })} options={METHODS} />
          <NumberField label="seed" value={seed} onChange={(v) => set({ seed: v })} min={1} max={9999} integer />
        </>
      }
      readouts={[
        { label: '$m / n$', value: formatNumber(m / N) },
        { label: 'relative error', value: err < 1e-6 ? '< 10⁻⁶' : formatNumber(err) },
        { label: 'non-zero coefficients', value: `${nonzero} (true ${s})` },
      ]}
    >
      <div className="flex flex-col gap-2">
        <ResponsiveChart aspect={720 / 230} narrowAspect={1.6} build={buildSignal} />
        <ResponsiveChart aspect={720 / 200} narrowAspect={1.8} build={buildCoefficients} />
      </div>
    </FigureFrame>
  )
}
