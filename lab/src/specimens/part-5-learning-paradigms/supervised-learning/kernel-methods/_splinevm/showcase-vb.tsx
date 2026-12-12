import { useCallback, useEffect, useMemo, useState } from 'react'
import { ndtri } from 'omai-engine/numerics/special'
import { item } from 'omai-engine/tensor'
import { band, cartesian, lines, points, polygons, rug, type Layer } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { tex } from 'omai-render/maths'
import {
  ControlPanel,
  Equation,
  FigureFrame,
  NumberField,
  Player,
  ResponsiveChart,
  Select,
  Toggle,
  usePlayback,
  useParams,
  useTokens,
} from 'omai-render/react'
import { slot } from '@lab/kit/plot/data'
import { f3 } from '../_gaussian-processes/incremental'
import {
  fitVb,
  LOSSES,
  makeData,
  predictVb,
  type DataSpec,
  type LossKey,
  type NoiseKind,
  type Task,
  type VbFit,
} from './vb'

const GRID = 241
const X = Array.from({ length: GRID }, (_, i) => i / (GRID - 1))
const INFORMATIVE = 0.5
/** ν at which the model is, for practical purposes, the plain GAM. */
const GAM_NU = 1000
const SWEEP_N = [25, 50, 100, 200, 400, 800]

const TASKS: { value: Task; label: string }[] = [
  { value: 'reg', label: 'regression: wave + step' },
  { value: 'clf', label: 'classification: sine logit' },
  { value: 'count', label: 'counts: sine log-rate' },
]
const NOISES: { value: NoiseKind; label: string }[] = [
  { value: 'gaussian', label: 'Gaussian' },
  { value: 'heavy', label: 'heavy-tailed (t₂)' },
  { value: 'outliers', label: '8% outliers' },
  { value: 'skewed', label: 'skewed (exponential)' },
]
const REG_LOSSES = LOSSES.filter((l) => l.value !== 'logistic' && l.value !== 'poisson')

const DEFAULTS = {
  task: 'reg' as Task,
  amplitude: 0.6,
  cycles: 2,
  stepHeight: 1.5,
  stepAt: 0.6,
  stepWidth: 0.01,
  noiseKind: 'gaussian' as NoiseKind,
  noise: 0.15,
  mean: 0,
  linkAmplitude: 3,
  linkCycles: 2,
  n: 200,
  seed: 1,
  loss: 'gaussian' as LossKey,
  tau: 0.9,
  knots: 30,
  adaptivity: 0.5,
  learnKnots: false as boolean,
  leash: 3,
  maxIter: 200,
  sweep: false as boolean,
}

/** The value once it has stopped changing for `ms` (aifn's compute-on-release). */
function useSettled<T>(value: T, ms = 250): T {
  const [settled, setSettled] = useState(value)
  useEffect(() => {
    const id = setTimeout(() => setSettled(value), ms)
    return () => clearTimeout(id)
  }, [value, ms])
  return settled
}

/** Line segments as one curve broken by NaN, so a set of segments is one legend entry. */
function segmentCurve(segs: readonly { from: readonly [number, number]; to: readonly [number, number] }[]) {
  const x: number[] = []
  const y: number[] = []
  for (const s of segs) (x.push(s.from[0], s.to[0], Number.NaN), y.push(s.from[1], s.to[1], Number.NaN))
  return { x, y }
}

/** Bars of width w at x from 0 to y, as rectangles sharing one name. */
const barLayer = (xs: readonly number[], ys: readonly number[], w: number, name: string, colour: string): Layer[] =>
  xs.length === 0
    ? []
    : [
        polygons(
          xs.map((x, i) => ({
            name,
            colour,
            opacity: 0.85,
            edges: false,
            points: [
              [x - w / 2, 0],
              [x + w / 2, 0],
              [x + w / 2, ys[i]],
              [x - w / 2, ys[i]],
            ] as [number, number][],
          })),
        ),
      ]

export function SplineVbShowcase() {
  const t = useTokens()
  const { values: d, set } = useParams(DEFAULTS)
  const task = d.task
  const loss: LossKey = task === 'clf' ? 'logistic' : task === 'count' ? 'poisson' : d.loss
  const { tau, knots, adaptivity, learnKnots, leash } = d
  const knotLeash = learnKnots ? leash : 0
  const lossLabel = LOSSES.find((l) => l.value === loss)?.label ?? loss

  const specKey = JSON.stringify({
    task,
    amplitude: d.amplitude,
    cycles: d.cycles,
    stepHeight: d.stepHeight,
    stepAt: d.stepAt,
    stepWidth: d.stepWidth,
    noiseKind: d.noiseKind,
    noise: d.noise,
    mean: d.mean,
    linkAmplitude: d.linkAmplitude,
    linkCycles: d.linkCycles,
    seed: d.seed,
  } satisfies DataSpec)
  const full = useMemo(() => makeData(JSON.parse(specKey) as DataSpec), [specKey])
  const data = useMemo(() => ({ xs: full.xs.slice(0, d.n), ys: full.ys.slice(0, d.n) }), [full, d.n])
  const truth = useMemo(() => X.map(full.truth), [full])

  // ── The fit (and the optional sweep over n), once the controls have settled ──
  const runKey = JSON.stringify([specKey, d.n, loss, tau, knots, adaptivity, knotLeash, d.maxIter, d.sweep])
  const settledKey = useSettled(runKey)
  const stale = settledKey !== runKey
  const computed = useMemo(() => {
    const [sk, n, lossK, tauK, knotsK, nu, leashK, maxIter, sweepOn] = JSON.parse(settledKey) as [
      string,
      number,
      LossKey,
      number,
      number,
      number,
      number,
      number,
      boolean,
    ]
    const all = makeData(JSON.parse(sk) as DataSpec)
    const sample = { xs: all.xs.slice(0, n), ys: all.ys.slice(0, n) }
    const opts = { loss: lossK, tau: tauK, knots: knotsK, adaptivity: nu, knotLeash: leashK, maxIter }
    const fit = fitVb(sample, opts)
    // The plain GAM on the same data: the adaptivity has paid for itself only if it raises the ELBO.
    const gam = nu >= GAM_NU && leashK === 0 ? fit : fitVb(sample, { ...opts, adaptivity: GAM_NU, knotLeash: 0 })
    const gamElbo = gam.states[gam.states.length - 1].elbo
    let sweep: null | { n: number[]; rows: { label: string; eff: number[]; bits: number[]; err: number[] }[] } = null
    if (sweepOn) {
      const tr = X.map(all.truth)
      const variants = [
        { label: 'GAM (ν = 1000)', nu: GAM_NU },
        { label: `adaptive (ν = ${nu >= 100 ? 0.5 : nu})`, nu: nu >= 100 ? 0.5 : nu },
      ]
      sweep = {
        n: SWEEP_N,
        rows: variants.map((v) => {
          const eff: number[] = []
          const bits: number[] = []
          const err: number[] = []
          for (const m of SWEEP_N) {
            const f = fitVb({ xs: all.xs.slice(0, m), ys: all.ys.slice(0, m) }, { ...opts, adaptivity: v.nu })
            const st = f.states[f.states.length - 1]
            eff.push(st.gamma.reduce((a, b) => a + b, 0))
            bits.push(st.bits.reduce((a, b) => a + b, 0))
            const p = predictVb(f, st, X)
            err.push(Math.sqrt(X.reduce((a, _, i) => a + (f.loss.link(p.mean[i]) - tr[i]) ** 2, 0) / X.length))
          }
          return { label: v.label, eff, bits, err }
        }),
      }
    }
    return { key: settledKey, fit, sweep, gamElbo }
  }, [settledKey])
  const fit: VbFit = computed.fit
  const sweep = computed.sweep
  const gamElbo = computed.gamElbo

  // A new run opens at iteration 0.
  const playback = usePlayback(fit.states.length, { fps: 60 })
  const { pause, seek } = playback
  useEffect(() => {
    pause()
    seek(0)
  }, [computed.key, pause, seek])
  const pos = Math.min(playback.frame, fit.states.length - 1)
  const st = fit.states[pos]

  // ── Views of the state at the played iteration ──
  const curve = useMemo(() => {
    const p = predictVb(fit, st, X)
    const link = fit.loss.link
    return {
      mean: p.mean.map(link),
      upper: p.mean.map((m, i) => link(m + 2 * Math.sqrt(p.variance[i]))),
      lower: p.mean.map((m, i) => link(m - 2 * Math.sqrt(p.variance[i]))),
      // y = f + noise, for the Gaussian loss: ± 2 sd of the curve plus the noise.
      yUpper:
        fit.loss.key === 'gaussian' ? p.mean.map((m, i) => m + 2 * Math.sqrt(p.variance[i] + st.scale ** 2)) : null,
      yLower:
        fit.loss.key === 'gaussian' ? p.mean.map((m, i) => m - 2 * Math.sqrt(p.variance[i] + st.scale ** 2)) : null,
    }
  }, [fit, st])
  const knotX = useMemo(() => st.knots.map((k) => fit.lo + k * fit.span), [fit, st])
  const gridX = useMemo(() => fit.knots.map((k) => fit.lo + k * fit.span), [fit])
  // Each knot's path over the iterations (learned locations only).
  const paths = useMemo(() => {
    if (knotLeash === 0) return null
    const segs: { from: [number, number]; to: [number, number] }[] = []
    for (let i = 1; i < fit.states.length; i++)
      fit.states[i].knots.forEach((k, j) =>
        segs.push({ from: [fit.lo + fit.states[i - 1].knots[j] * fit.span, i - 1], to: [fit.lo + k * fit.span, i] }),
      )
    return segmentCurve(segs)
  }, [fit, knotLeash])
  const relevance = useMemo(() => {
    const gam = Math.log10(1 / Math.sqrt(st.gamLevel))
    const level = st.alpha.map((a) => Math.log10(1 / Math.sqrt(a)))
    const up = level.map((v, j) => ({ x: knotX[j], v })).filter((k) => k.v >= gam)
    const down = level.map((v, j) => ({ x: knotX[j], v })).filter((k) => k.v < gam)
    const stem = (k: { x: number; v: number }) => ({
      from: [k.x, gam] as [number, number],
      to: [k.x, k.v] as [number, number],
    })
    return { gam, up, down, upStems: segmentCurve(up.map(stem)), downStems: segmentCurve(down.map(stem)) }
  }, [st, knotX])
  const series = useMemo(
    () => ({
      i: fit.states.map((_, k) => k),
      elbo: fit.states.map((s) => s.elbo),
      eff: fit.states.map((s) => s.gamma.reduce((a, b) => a + b, 0)),
    }),
    [fit],
  )
  // The true τ-quantile, where it has a closed form (Gaussian or exponential noise).
  const quantileTruth = useMemo(() => {
    if (task !== 'reg' || loss !== 'pinball') return null
    if (d.noiseKind === 'gaussian') {
      const z = item(ndtri(tau))
      return truth.map((f) => f + d.noise * z)
    }
    if (d.noiseKind === 'skewed') return truth.map((f) => f + d.noise * (-Math.log(1 - tau) - 1))
    return null
  }, [task, loss, d.noiseKind, d.noise, tau, truth])

  const shownY = useMemo(
    () => (task === 'clf' ? data.ys.map((y, i) => y + 0.06 * (((i * 7919) % 101) / 101 - 0.5)) : data.ys),
    [task, data],
  )
  const yRange: [number, number] =
    task === 'clf' ? [-0.08, 1.08] : [Math.min(...data.ys) - 0.3, Math.max(...data.ys) + 0.3]

  const nInformative = st.bits.filter((b) => b > INFORMATIVE).length
  // Calibration: how much of the truth lies inside the ± 2 sd band of f (for pinball, the true τ-quantile, if known).
  const target = loss === 'pinball' ? quantileTruth : truth
  const coverage = target
    ? target.filter(
        (v, i) => v >= Math.min(curve.lower[i], curve.upper[i]) && v <= Math.max(curve.lower[i], curve.upper[i]),
      ).length / target.length
    : Number.NaN
  const eff = st.gamma.reduce((a, b) => a + b, 0)
  const fade = stale ? 0.45 : 1

  const buildFit = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...(curve.yUpper && curve.yLower
            ? [
                band([
                  {
                    name: '± 2 sd of y (curve + noise)',
                    x: X,
                    lower: curve.yLower,
                    upper: curve.yUpper,
                    colour: slot(t, 0),
                    opacity: 0.08 * fade,
                  },
                ]),
              ]
            : []),
          band([
            {
              name: '± 2 sd of f (the curve)',
              x: X,
              lower: curve.lower,
              upper: curve.upper,
              colour: slot(t, 0),
              opacity: 0.25 * fade,
            },
          ]),
          points([{ name: 'data', x: data.xs, y: shownY, colour: t.muted, size: 4, opacity: 0.6 }]),
          lines([
            {
              name: task === 'reg' ? 'truth (location)' : 'truth',
              x: X,
              y: truth,
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            ...(quantileTruth
              ? [{ name: 'true τ-quantile', x: X, y: quantileTruth, colour: slot(t, 2), dash: 'dashed' as const }]
              : []),
            { name: 'fit', x: X, y: curve.mean, colour: slot(t, 0), opacity: fade },
          ]),
          ...(knotLeash > 0 ? [rug(gridX, { name: 'starting grid', colour: t.muted })] : []),
          rug(knotX, {
            name: knotLeash > 0 ? 'knots (learned)' : 'knot grid',
            colour: knotLeash > 0 ? slot(t, 1) : t.muted,
          }),
        ],
        {
          figure: fig,
          title: `the fit at iteration ${pos}`,
          x: { label: 'x', limits: [0, 1] },
          y: { label: task === 'clf' ? 'P(y = 1)' : task === 'count' ? 'count (rate)' : 'y', limits: yRange },
        },
      ),
    [t, curve, fade, data, shownY, task, truth, quantileTruth, knotLeash, gridX, knotX, pos, yRange],
  )
  const buildRelevance = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              name: 'GAM level',
              x: [0, 1],
              y: [relevance.gam, relevance.gam],
              colour: t.fg,
              dash: 'dashed',
              width: 1.5,
            },
            ...(relevance.downStems.x.length
              ? [{ name: 'pushed to zero', ...relevance.downStems, colour: t.muted, width: 1.5 }]
              : []),
            ...(relevance.upStems.x.length
              ? [{ name: 'more freedom', ...relevance.upStems, colour: slot(t, 1), width: 2 }]
              : []),
          ]),
          ...(relevance.up.length
            ? [
                points([
                  {
                    name: 'freer than the GAM',
                    x: relevance.up.map((k) => k.x),
                    y: relevance.up.map((k) => k.v),
                    colour: slot(t, 1),
                    size: 8,
                  },
                ]),
              ]
            : []),
        ],
        {
          figure: fig,
          title: "each knot's freedom against the GAM's shared level (dashed)",
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'log₁₀ prior sd of w' },
        },
      ),
    [t, relevance],
  )
  const buildBits = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          ...barLayer(knotX, st.bits, 0.6 / knots, 'bits', slot(t, 1)),
          lines([
            { name: '½ bit', x: [0, 1], y: [INFORMATIVE, INFORMATIVE], colour: t.fg, dash: 'dashed', width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          title: "information: bits learned about each knot's weight",
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'bits about w', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [t, knotX, st, knots],
  )
  const buildElbo = useCallback(
    (fig: Figure) => {
      const lo = series.elbo[Math.min(1, series.elbo.length - 1)]
      const hi = Math.max(...series.elbo)
      const pad = 0.05 * Math.max(hi - lo, 1e-9)
      return cartesian(
        [
          lines([{ name: 'ELBO', x: series.i, y: series.elbo, colour: slot(t, 0) }]),
          points([{ name: 'now', x: [pos], y: [series.elbo[pos]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'ELBO = fit − complexity',
          legend: false,
          x: { label: 'iteration', limits: [0, Math.max(1, fit.states.length - 1)] },
          y: { label: 'ELBO (nats)', limits: [lo - pad, hi + pad] },
        },
      )
    },
    [t, series, pos, fit],
  )
  const buildEff = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([{ name: 'Σγ', x: series.i, y: series.eff, colour: slot(t, 1) }]),
          points([{ name: 'now', x: [pos], y: [series.eff[pos]], colour: t.fg, size: 9 }]),
        ],
        {
          figure: fig,
          title: 'effective knots Σγ',
          legend: false,
          x: { label: 'iteration', limits: [0, Math.max(1, fit.states.length - 1)] },
          y: { label: 'Σγ (effective knots)', limits: { kind: 'auto', includeZero: true } },
        },
      ),
    [t, series, pos, fit],
  )
  const buildPaths = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(paths ? [{ name: 'knot paths', ...paths, colour: slot(t, 1), width: 1.5 }] : []),
            { name: 'now', x: [0, 1], y: [pos, pos], colour: t.fg, dash: 'dashed' as const, width: 1.5 },
          ]),
        ],
        {
          figure: fig,
          title: 'learned knot locations over the iterations (dashed: this iteration)',
          x: { label: 'x', limits: [0, 1] },
          y: { label: 'iteration', limits: [0, Math.max(1, fit.states.length - 1)] },
        },
      ),
    [t, paths, pos, fit],
  )
  const buildSweep = useCallback(
    (which: 'eff' | 'err') => (fig: Figure) =>
      cartesian(
        [
          lines(
            (sweep?.rows ?? []).map((r, i) => ({
              name: r.label,
              x: SWEEP_N.map(Math.log10),
              y: which === 'eff' ? r.eff : r.err,
              colour: slot(t, i === 0 ? 3 : 1),
              markers: true,
            })),
          ),
        ],
        {
          figure: fig,
          title:
            which === 'eff' ? 'complexity follows the data: effective knots against n' : 'error of the fit against n',
          x: { label: 'log₁₀ n', limits: [1.3, 3] },
          y: {
            label: which === 'eff' ? 'Σγ (effective knots)' : 'RMS error of the fit',
            limits: { kind: 'auto', includeZero: true },
          },
        },
      ),
    [t, sweep],
  )
  const buildSweepEff = useMemo(() => buildSweep('eff'), [buildSweep])
  const buildSweepErr = useMemo(() => buildSweep('err'), [buildSweep])

  const last = fit.states[fit.states.length - 1]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Variational GAM with adaptive smoothing, under any loss"
      purpose="A cubic-spline GAM term whose likelihood is any loss. Its smoothing is shared across knots unless the data pay, in evidence, for a knot to have more (or less) freedom: one knob, ν, prices that departure, from the plain GAM (large ν) to ARD-like sparsity (small ν)."
      playback={playback}
      controls={
        <div className="flex w-full flex-col gap-3">
          <ControlPanel title="1 · data" columns={4}>
            <Select label="problem" value={task} options={TASKS} onChange={(v) => set({ task: v })} />
            {task === 'reg' ? (
              <>
                <NumberField
                  label="wave amplitude A"
                  value={d.amplitude}
                  onChange={(v) => set({ amplitude: v })}
                  min={0}
                  max={2}
                  step={0.01}
                />
                <NumberField
                  label="wave cycles k"
                  value={d.cycles}
                  onChange={(v) => set({ cycles: v })}
                  min={0.5}
                  max={6}
                  step={0.01}
                />
                <NumberField
                  label="step height H"
                  value={d.stepHeight}
                  onChange={(v) => set({ stepHeight: v })}
                  min={-3}
                  max={3}
                  step={0.01}
                />
                <NumberField
                  label="step at c"
                  value={d.stepAt}
                  onChange={(v) => set({ stepAt: v })}
                  min={0.05}
                  max={0.95}
                  step={0.01}
                />
                <NumberField
                  label="step width w"
                  value={d.stepWidth}
                  onChange={(v) => set({ stepWidth: v })}
                  min={0.001}
                  max={1}
                  log
                  ladder={[0.003, 0.01, 0.03, 0.1]}
                />
                <Select label="noise" value={d.noiseKind} options={NOISES} onChange={(v) => set({ noiseKind: v })} />
                <NumberField
                  label="noise scale"
                  value={d.noise}
                  onChange={(v) => set({ noise: v })}
                  min={0.01}
                  max={1}
                  step={0.01}
                />
              </>
            ) : (
              <>
                <NumberField
                  label="mean m (logit or log-rate)"
                  value={d.mean}
                  onChange={(v) => set({ mean: v })}
                  min={-4}
                  max={4}
                  step={0.01}
                />
                <NumberField
                  label="amplitude A"
                  value={d.linkAmplitude}
                  onChange={(v) => set({ linkAmplitude: v })}
                  min={0}
                  max={8}
                  step={0.01}
                />
                <NumberField
                  label="cycles k"
                  value={d.linkCycles}
                  onChange={(v) => set({ linkCycles: v })}
                  min={0.5}
                  max={6}
                  step={0.01}
                />
              </>
            )}
            <NumberField
              label="n"
              value={d.n}
              onChange={(v) => set({ n: v })}
              min={20}
              max={800}
              step={1}
              integer
              ladder={[50, 200, 800]}
            />
            <NumberField
              label="seed"
              value={d.seed}
              onChange={(v) => set({ seed: v })}
              min={1}
              max={999}
              step={1}
              integer
            />
          </ControlPanel>
          <ControlPanel title="2 · the model" columns={4}>
            {task === 'reg' && (
              <Select
                label="loss (as likelihood)"
                value={d.loss}
                options={REG_LOSSES}
                onChange={(v) => set({ loss: v })}
              />
            )}
            {task === 'reg' && d.loss === 'pinball' && (
              <NumberField
                label="quantile τ"
                value={tau}
                onChange={(v) => set({ tau: v })}
                min={0.02}
                max={0.98}
                step={0.01}
                ladder={[0.1, 0.5, 0.9]}
              />
            )}
            <NumberField
              label="knot grid M"
              value={knots}
              onChange={(v) => set({ knots: v })}
              min={6}
              max={60}
              step={1}
              integer
              ladder={[15, 30, 50]}
            />
            <NumberField
              label="ν: departure from the GAM (large = plain GAM)"
              value={adaptivity}
              onChange={(v) => set({ adaptivity: v })}
              min={0.01}
              max={10000}
              log
              ladder={[0.05, 0.5, 5, GAM_NU]}
            />
            <Toggle label="learn knot locations" value={learnKnots} onChange={(v) => set({ learnKnots: v })} />
            {learnKnots && (
              <NumberField
                label="knot leash (grid spacings)"
                value={leash}
                onChange={(v) => set({ leash: v })}
                min={0.25}
                max={10}
                step={0.05}
                ladder={[0.5, 1, 3, 5]}
              />
            )}
          </ControlPanel>
          <ControlPanel title="3 · fit" columns={2}>
            <NumberField
              label="iterations (at most)"
              value={d.maxIter}
              onChange={(v) => set({ maxIter: v })}
              min={5}
              max={2000}
              step={1}
              integer
              ladder={[50, 200, 500]}
            />
            <Toggle label="complexity vs n: GAM against adaptive" value={d.sweep} onChange={(v) => set({ sweep: v })} />
          </ControlPanel>
          <ControlPanel title="4 · step through the variational iterations">
            <Player
              controller={playback}
              stamp={(p) => {
                const s = fit.states[p]
                return s ? `iteration ${p} of ${fit.states.length - 1}: ELBO ${s.elbo.toFixed(1)}` : ''
              }}
            />
          </ControlPanel>
        </div>
      }
      readouts={[
        { label: 'ELBO', value: f3(st.elbo) },
        {
          label: 'ELBO − plain GAM’s',
          value:
            adaptivity >= GAM_NU && knotLeash === 0
              ? '0 (this is the GAM)'
              : f3(last.elbo - last.knotLogPrior - gamElbo),
        },
        ...(Number.isFinite(coverage)
          ? [{ label: 'truth inside ± 2 sd of f', value: `${Math.round(100 * coverage)}%` }]
          : []),
        { label: 'expected fit Σ E[log p]', value: f3(st.fit) },
        { label: 'effective knots Σγ', value: f3(eff) },
        { label: `informative knots (> ${INFORMATIVE} bit)`, value: `${nInformative} of ${st.bits.length}` },
        { label: 'bits about the weights', value: f3(st.bits.reduce((a, b) => a + b, 0)) },
        ...(fit.loss.scaled ? [{ label: 'loss scale s', value: f3(st.scale) }] : []),
        { label: 'loss', value: lossLabel + (loss === 'pinball' ? `, τ = ${tau}` : '') },
        { label: 'iterations', value: String(fit.states.length - 1) },
        { label: 'run time', value: `${Math.round(fit.ms)} ms` },
        ...(stale ? [{ label: 'fit', value: 'computing…' }] : []),
      ]}
      caption={`${d.n} points; loss: ${lossLabel}${loss === 'pinball' ? ` at τ = ${tau}` : ''}, read as a likelihood with ${fit.loss.scaled ? 'a scale s fitted on the ELBO' : 'no scale'}. The spline has a cubic polynomial and one truncated cubic per knot, starting on a grid of ${knots}. ${knotLeash > 0 ? `The knot locations are learned on the ELBO plus a leash prior tⱼ ~ N(gⱼ, (${knotLeash} h)²) around each grid point gⱼ (h the spacing), so a knot can slide towards a feature but not wander off to chase single residuals; the knot paths are drawn below.` : 'The knots stay on the grid, so the flexible part cannot explain the data by putting a knot wherever a residual is; switch on “learn knot locations” to let them move on a leash.'} A plain GAM gives every knot the same prior precision (one smoothing level). Here each knot's precision αⱼ is drawn around that shared level with shape ν = ${adaptivity}: a knot departs from the GAM only when the evidence pays for it, and large ν recovers the GAM. Variational Bayes: q(w) Gaussian, q(α) and q(κ) Gamma (closed form); the loss enters through 1-D Gaussian expectations by quadrature, using loss values only, so non-smooth losses work. The fit starts at the MAP point and the ELBO rises at every iteration. Top: data, truth (ink, dashed${quantileTruth ? '; dashed green, the true τ-quantile' : ''}), and the fit at this iteration with two bands: ± 2 sd of the curve f (darker; what the model is unsure of about f) and, for the Gaussian loss, ± 2 sd of a new y (lighter; the curve's uncertainty plus the noise s). The readouts check calibration (how much of the truth lies inside the f band; mean-field variational Bayes and ARD both tend to make it too narrow, and a feature narrower than the knot spacing cannot be covered by any band from this basis) and whether the adaptivity paid for itself (ELBO minus that of a plain GAM fitted to the same data). Middle left: each knot's prior sd 1/√E[αⱼ] against the GAM's shared level (dashed): stems up (orange) are knots given more freedom than the GAM, stems down are knots pushed towards zero. Below it, the bits learned about each knot's weight, ½ log₂(1/(E[αⱼ]Σⱼⱼ)). Middle right: the ELBO and the effective number of knots Σγ per iteration.${sweep ? ' Bottom: refits on nested subsamples, plain GAM against adaptive: how complexity and error follow n.' : ' Switch on “complexity vs n” to refit on nested subsamples and compare the plain GAM with the adaptive model.'} The fit runs once the controls have settled; the last one stays, faded, meanwhile.`}
    >
      <div className="flex flex-col gap-3">
        <Equation>
          {tex`\begin{aligned} \kappa &\sim \mathrm{Gamma}(a_\kappa, b_\kappa) && \text{the GAM's shared smoothing level} \\ \alpha_j \mid \kappa &\sim \mathrm{Gamma}(\nu,\, \nu\kappa) && \text{each knot's relevance, } \mathbb E[\alpha_j \mid \kappa] = 1/\kappa \\ w_j \mid \alpha_j &\sim \mathcal N(0, \alpha_j^{-1}) && \text{jump in } f''' \text{ at grid knot } t_j \\ y_n &\sim p_\ell\big(y_n \mid f(x_n), s\big), \quad f(x) = \textstyle\sum_{k=0}^3 c_k u^k + \sum_j w_j (u - t_j)_+^3 && \text{any loss as a likelihood} \\ \text{ELBO} &= \textstyle\sum_n \mathbb E_q\big[\log p_\ell(y_n \mid f_n)\big] - \mathrm{KL}\big(q(\mathbf w, \boldsymbol\alpha, \kappa) \,\|\, p\big) && \text{fit} - \text{complexity} \end{aligned}`}
        </Equation>
        <ResponsiveChart aspect={720 / 300} narrowAspect={1.3} build={buildFit} />
        <div className="grid grid-cols-1 gap-2 md:grid-cols-[1.4fr_1fr]">
          <div className="flex flex-col gap-1">
            <ResponsiveChart aspect={420 / 160} narrowAspect={1.8} build={buildRelevance} />
            <ResponsiveChart aspect={420 / 150} narrowAspect={1.8} build={buildBits} />
          </div>
          <div className="flex flex-col gap-1">
            <ResponsiveChart aspect={300 / 160} narrowAspect={1.8} build={buildElbo} />
            <ResponsiveChart aspect={300 / 150} narrowAspect={1.8} build={buildEff} />
          </div>
        </div>
        {paths && <ResponsiveChart aspect={720 / 200} narrowAspect={1.6} build={buildPaths} />}
        {sweep && (
          <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
            <ResponsiveChart aspect={360 / 230} build={buildSweepEff} />
            <ResponsiveChart aspect={360 / 230} build={buildSweepErr} />
          </div>
        )}
      </div>
    </FigureFrame>
  )
}
