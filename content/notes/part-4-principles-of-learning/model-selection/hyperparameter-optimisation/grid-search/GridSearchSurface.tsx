import { useCallback, useMemo } from 'react'
import { cartesian, heatmap, points } from 'omai-render/charts'
import type { Figure } from 'omai-render/figure'
import { FigureFrame, NumberField, ResponsiveChart, Toggle, useParams, useTokens } from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { keyFromPath } from 'omai-engine/random'
import { dict, grid, real } from 'omai-engine/space'
import palette from '@design/palette.json'
import { SVM_BEST, SVM_HI, SVM_LO, SVM_SPACE, svmError, svmNoisyError, svmRaster } from '../_shared/svmSurface'

type Point = { logC: number; logGamma: number }

/**
 * Grid search on the tabulated cross-validated error of an RBF SVM: a coarse grid, an optional fine grid around its
 * winner, and optional Gaussian noise on every score. The winner is chosen by the noisy score; its true error is the
 * noise-free surface.
 */
export function GridSearchSurface() {
  const t = useTokens()
  const { values, set } = useParams({ points: 5, refine: false as boolean, noise: 0, seed: 1 })
  const { points: perAxis, refine, noise, seed } = values
  const raster = useMemo(() => svmRaster(81), [])
  const surface = useMemo(
    () =>
      heatmap(raster.z, {
        x: raster.cAxis,
        y: raster.gammaAxis,
        ramp: palette.sequential,
        range: [SVM_BEST, 0.15],
        label: 'cross-validated error',
      }),
    [raster],
  )

  const search = useMemo(() => {
    const noisy = svmNoisyError(noise)
    const score = (p: Point, k: number) =>
      noisy(p.logC, p.logGamma, keyFromPath(0, `grid-search-surface/${seed}`, 'eval', k))
    const pick = (cands: Point[], offset: number) => {
      const scores = cands.map((p, k) => score(p, offset + k))
      let best = 0
      scores.forEach((v, k) => {
        if (v < scores[best]) best = k
      })
      return { cands, scores, best }
    }
    const coarse = pick(grid(SVM_SPACE, perAxis) as Point[], 0)
    if (!refine) return { coarse, fine: null, winner: coarse.cands[coarse.best], reported: coarse.scores[coarse.best] }
    // One coarse spacing on each side of the coarse winner, clipped to the box.
    const w = coarse.cands[coarse.best]
    const hc = (SVM_HI[0] - SVM_LO[0]) / (perAxis - 1)
    const hg = (SVM_HI[1] - SVM_LO[1]) / (perAxis - 1)
    const box = dict({
      logC: real(Math.max(SVM_LO[0], w.logC - hc), Math.min(SVM_HI[0], w.logC + hc)),
      logGamma: real(Math.max(SVM_LO[1], w.logGamma - hg), Math.min(SVM_HI[1], w.logGamma + hg)),
    })
    const fine = pick(grid(box, perAxis) as Point[], coarse.cands.length)
    const fineWins = fine.scores[fine.best] < coarse.scores[coarse.best]
    return {
      coarse,
      fine,
      winner: fineWins ? fine.cands[fine.best] : w,
      reported: fineWins ? fine.scores[fine.best] : coarse.scores[coarse.best],
    }
  }, [perAxis, refine, noise, seed])

  const trials = search.coarse.cands.length + (search.fine ? search.fine.cands.length : 0)
  const truth = svmError(search.winner.logC, search.winner.logGamma)

  const build = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          surface,
          points([
            {
              name: 'coarse grid',
              x: search.coarse.cands.map((p) => p.logC),
              y: search.coarse.cands.map((p) => p.logGamma),
              colour: t.tab1,
            },
            ...(search.fine
              ? [
                  {
                    name: 'fine grid',
                    x: search.fine.cands.map((p) => p.logC),
                    y: search.fine.cands.map((p) => p.logGamma),
                    colour: t.tab2,
                  },
                ]
              : []),
            { name: 'winner', x: [search.winner.logC], y: [search.winner.logGamma], colour: t.fg, size: 10 },
          ]),
        ],
        {
          figure: fig,
          x: { label: 'log₁₀ C', limits: [SVM_LO[0], SVM_HI[0]] },
          y: { label: 'log₁₀ γ', limits: [SVM_LO[1], SVM_HI[1]] },
        },
      ),
    [surface, search, t],
  )

  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Grid search on an SVM's cross-validated error"
      caption="The colour is the cross-validated error of an RBF support vector machine on two iris species, over log C and log γ; it is clipped at 0.15 so that the diagonal valley of good settings shows. Orange points: a grid with r values per axis. Turn on the refinement to add a second grid, in green, spanning one coarse spacing on each side of the coarse winner. The winner is marked in the text colour. Change r to see that a finer grid is not always better: r = 6 lands on whole decades and hits the optimum, r = 8 misses the valley. Add evaluation noise to see the reported best score fall below the true error of the configuration it picked."
      controls={
        <>
          <NumberField
            label="values per axis r"
            value={perAxis}
            onChange={(v) => set({ points: v })}
            min={2}
            max={21}
            integer
            slider={false}
            ladder={[3, 5, 6, 8, 11]}
          />
          <Toggle label="refine around the winner" value={refine} onChange={(v) => set({ refine: v })} />
          <NumberField
            label="evaluation noise (sd)"
            value={noise}
            onChange={(v) => set({ noise: v })}
            min={0}
            max={0.02}
            step={0.001}
          />
          <NumberField
            label="noise seed"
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
        { label: 'trials', value: String(trials) },
        { label: 'reported best score', value: formatNumber(search.reported) },
        { label: 'true error of the winner', value: formatNumber(truth) },
        { label: 'lowest error in the table', value: formatNumber(SVM_BEST) },
        {
          label: 'winner (log C, log γ)',
          value: `(${formatNumber(search.winner.logC)}, ${formatNumber(search.winner.logGamma)})`,
        },
      ]}
    >
      <ResponsiveChart aspect={720 / 360} narrowAspect={1.2} build={build} />
    </FigureFrame>
  )
}
