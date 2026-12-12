import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, lines, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Select, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import {
  Generator,
  halton,
  keyFromPath,
  latinHypercube,
  scrambledHalton,
  scrambledSobol,
  sobol,
  starDiscrepancy,
  uniform,
} from 'omai-engine/random'
import { decode } from 'omai-engine/space'
import { toFlat } from 'omai-engine/tensor'
import palette from '@design/palette.json'
import { bestSoFar, SVM_BEST, SVM_HI, SVM_LO, SVM_SPACE, svmError, svmRaster } from '../_shared/svmSurface'

const MAX_TRIALS = 256
const RUNS = 8

type Design = 'random' | 'latin' | 'shifted' | 'scrambled-sobol' | 'scrambled-halton' | 'sobol' | 'halton'
type Point = { logC: number; logGamma: number }
const DESIGNS: { value: Design; label: string }[] = [
  { value: 'random', label: 'independent uniform' },
  { value: 'latin', label: 'Latin hypercube' },
  { value: 'shifted', label: 'Sobol, randomly shifted' },
  { value: 'scrambled-sobol', label: 'Sobol, scrambled' },
  { value: 'scrambled-halton', label: 'Halton, scrambled' },
  { value: 'sobol', label: 'Sobol' },
  { value: 'halton', label: 'Halton (origin skipped)' },
]

/** The design's N points in the unit square, as [u1, u2] rows. */
function unitDesign(design: Design, n: number, seed: number): number[][] {
  const key = `quasi-random-designs/${design}/${seed}`
  const rows = (flat: ArrayLike<number>) => Array.from({ length: n }, (_, i) => [flat[2 * i], flat[2 * i + 1]])
  switch (design) {
    case 'random':
      return Array.from({ length: n }, (_, i) => toFlat(new Generator(keyFromPath(0, key, 'trial', i)).uniform([2])))
    case 'latin':
      return rows(toFlat(latinHypercube(keyFromPath(0, key), n, 2)))
    case 'shifted': {
      // Cranley and Patterson's random shift: one uniform offset added to every point, modulo 1.
      const shift = toFlat(uniform(keyFromPath(0, key), [2]))
      return rows(toFlat(sobol(n, 2))).map((p) => p.map((u, j) => (u + shift[j]) % 1))
    }
    case 'scrambled-sobol':
      return rows(toFlat(scrambledSobol(keyFromPath(0, key), n, 2)))
    case 'scrambled-halton':
      return rows(toFlat(scrambledHalton(keyFromPath(0, key), n, 2)))
    case 'sobol':
      return rows(toFlat(sobol(n, 2)))
    case 'halton':
      return rows(toFlat(halton(n, 2, { skip: 1 })))
  }
}

/** The largest gap that values in [0, 1] leave on the interval, the two ends included. */
function largestGap(values: readonly number[]): number {
  const v = [0, ...[...values].sort((a, b) => a - b), 1]
  return v.slice(1).reduce((gap, x, i) => Math.max(gap, x - v[i]), 0)
}

/** Unit-square points decoded into the SVM space. */
const decodeAll = (cube: number[][]): Point[] => cube.map((u) => decode(SVM_SPACE, u) as Point)

const makeDesign = (design: Design, n: number, seed: number) => decodeAll(unitDesign(design, n, seed))

const errorsOf = (pts: Point[]) => pts.map((p) => svmError(p.logC, p.logGamma))

/**
 * Space-filling designs on the SVM tuning surface (left) and the best error against the number of trials for random,
 * Sobol and Halton designs (right).
 */
export function QuasiRandomDesigns() {
  const t = useTokens()
  const { values, set } = useParams({ design: 'sobol' as Design, trials: 32, seed: 1 })
  const { design, trials, seed } = values
  const raster = useMemo(() => svmRaster(81), [])
  const surface = useMemo(
    () =>
      heatmap(raster.z, {
        x: raster.cAxis,
        y: raster.gammaAxis,
        ramp: palette.sequential,
        range: [SVM_BEST, 0.15],
        label: 'cross-validated error',
        colourBar: false,
      }),
    [raster],
  )
  const chosen = useMemo(() => {
    const cube = unitDesign(design, trials, seed)
    return {
      points: decodeAll(cube),
      discrepancy: starDiscrepancy(cube),
      gap: largestGap(cube.map((u) => u[0])),
    }
  }, [design, trials, seed])
  const pts = chosen.points

  const curves = useMemo(() => {
    const n = Array.from({ length: MAX_TRIALS }, (_, k) => k + 1)
    const random = Array.from({ length: RUNS }, (_, r) =>
      bestSoFar(errorsOf(makeDesign('random', MAX_TRIALS, seed + 1000 * r))),
    )
    const average = n.map((_, k) => random.reduce((a, run) => a + run[k], 0) / RUNS)
    return {
      n,
      random,
      average,
      sobol: bestSoFar(errorsOf(makeDesign('sobol', MAX_TRIALS, seed))),
      halton: bestSoFar(errorsOf(makeDesign('halton', MAX_TRIALS, seed))),
    }
  }, [seed])

  const best = Math.min(...errorsOf(pts))
  const buildDesign = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            { name: 'trials', x: pts.map((p) => p.logC), y: pts.map((p) => p.logGamma), colour: t.fg },
            {
              name: 'projection onto log C',
              x: pts.map((p) => p.logC),
              y: pts.map(() => SVM_LO[1]),
              colour: t.muted,
              size: 5,
              opacity: 0.7,
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ C', limits: [SVM_LO[0], SVM_HI[0]] },
          y: { label: 'log₁₀ γ', limits: [SVM_LO[1], SVM_HI[1]] },
        },
      ),
    [surface, pts, t],
  )
  const buildCurves = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            {
              x: curves.random.flatMap(() => [...curves.n, NaN]),
              y: curves.random.flatMap((r) => [...r, NaN]),
              colour: t.tab1,
              width: 1,
              opacity: 0.45,
            },
            { name: 'random search, average', x: curves.n, y: curves.average, colour: t.tab1, width: 2 },
            { name: 'Sobol', x: curves.n, y: curves.sobol, colour: t.tab0, width: 2 },
            { name: 'Halton', x: curves.n, y: curves.halton, colour: t.tab2, width: 2 },
            {
              name: 'lowest error',
              x: [1, MAX_TRIALS],
              y: [SVM_BEST, SVM_BEST],
              colour: t.muted,
              width: 1,
              opacity: 0.7,
              dash: 'dashed',
            },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'trials N', scale: 'log', limits: [1, MAX_TRIALS] },
          y: { label: 'best error found', limits: [0.035, 0.13] },
        },
      ),
    [curves, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Space-filling designs on an SVM's cross-validated error"
      caption="Left: N trials of the chosen design over the tabulated cross-validated error of an RBF support vector machine (colour clipped at 0.15), with each trial's log C repeated along the bottom edge to show the projection onto one axis. Independent draws clump and leave gaps; a Latin hypercube puts one trial in each of N slices of each axis; Sobol and Halton points fill the largest remaining gaps as N grows, and a random shift or scramble keeps that evenness while making repeats independent. The readouts give the design's exact star discrepancy D* in the unit square, the area 4D* above which every axis-aligned box must hold a trial, and the largest gap left on the log C axis as a share of its range. Right: the best error within the first N trials. Thin orange lines are eight independent random-search runs and the thick orange line their average; blue is the Sobol sequence and green the Halton sequence, which are fixed. The dashed line is the lowest error in the table."
      controls={
        <>
          <Select label="design" value={design} options={DESIGNS} onChange={(v) => set({ design: v })} />
          <NumberField
            label="trials N"
            value={trials}
            onChange={(v) => set({ trials: v })}
            min={2}
            max={MAX_TRIALS}
            integer
            slider={false}
            ladder={[8, 16, 32, 64, 128]}
          />
          <NumberField
            label="seed"
            value={seed}
            onChange={(v) => set({ seed: v })}
            min={1}
            max={999}
            integer
            slider={false}
          />
        </>
      }
      readouts={[
        { label: `best error, this design (N = ${trials})`, value: formatNumber(best) },
        { label: 'star discrepancy D*', value: formatNumber(chosen.discrepancy) },
        { label: 'empty-box bound 4D*', value: formatNumber(Math.min(1, 4 * chosen.discrepancy)) },
        { label: 'largest gap in log C (share of range)', value: formatNumber(chosen.gap) },
        { label: 'random search, average best', value: formatNumber(curves.average[trials - 1]) },
        { label: 'Sobol, best', value: formatNumber(curves.sobol[trials - 1]) },
        { label: 'Halton, best', value: formatNumber(curves.halton[trials - 1]) },
        { label: 'lowest error in the table', value: formatNumber(SVM_BEST) },
      ]}
    >
      <div className="grid gap-4 md:grid-cols-2">
        <ResponsiveChart className="min-w-0" aspect={360 / 340} narrowAspect={1} build={buildDesign} />
        <ResponsiveChart className="min-w-0" aspect={360 / 340} narrowAspect={1} build={buildCurves} />
      </div>
    </FigureFrame>
  )
}
