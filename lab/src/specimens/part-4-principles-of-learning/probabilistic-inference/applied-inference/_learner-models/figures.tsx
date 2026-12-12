/**
 * Zero-inflated learner models (Twomey et al., 2022) on simulated students: IRT, a linear knowledge-tracing machine and
 * IRT-ZILM fitted to the same responses in a worker, with ability estimates against the truth by number of
 * neurodivergent conditions, the bias by group, and the posterior that each zero is structural; and an equity sweep
 * over the zero-inflation rate. The data and fits are composed in ./learner-models (on omai-engine's L-BFGS and
 * autodiff) and run by ./learner.worker.
 */
import { useCallback, useMemo, useState, type ReactNode } from 'react'
import { bars, cartesian, lines, points, type Curve, type PointSet } from 'omai-render/charts'
import { extentOf, niceRange, padRange, type Figure, type Range } from 'omai-render/figure'
import { workerStage } from 'omai-render/producer'
import {
  Choice,
  DraggableLine,
  FigureFrame,
  NumberField,
  ResponsiveChart,
  useJob,
  useParams,
  useTokens,
  type ReadoutItem,
} from 'omai-render/react'
import { formatNumber } from 'omai-render/theme'
import { slot, useHeldRange } from '@lab/kit/plot/data'
import type { LearnerModelKind, LearnerModelResult } from './learner-models'
import type { LearnerJob, LearnerRunResult, LearnerSweepResult, Learners, SweepPoint } from './learner-study'

type SweepModel = SweepPoint['models'][number]

const fmt = (v: number | undefined, digits = 3) =>
  v !== undefined && Number.isFinite(v) ? formatNumber(Number(v.toPrecision(digits))) : '—'

/** Model names and fixed colour slots (groups use 0–2, zero kinds 6–7). */
const MODELS: Record<LearnerModelKind, { name: string; slot: number }> = {
  irt: { name: 'IRT (2PL)', slot: 3 },
  ktm: { name: 'linear KTM', slot: 4 },
  zilm: { name: 'IRT-ZILM', slot: 5 },
}
const ORDER: readonly LearnerModelKind[] = ['irt', 'ktm', 'zilm']
const GROUPS = ['no condition', 'dyslexia', 'dyscalculia', 'SPD', 'two or more']
const COUNTS = ['no condition', 'one condition', 'two or more']
const ZEROS = ['structural (context)', 'incorrect (ability)']
type Baseline = 'irt' | 'ktm'
const BASELINES: { value: Baseline; label: string }[] = [
  { value: 'irt', label: 'IRT (2PL)' },
  { value: 'ktm', label: 'linear KTM' },
]

const createWorker = () => new Worker(new URL('./learner.worker.ts', import.meta.url), { type: 'module' })
const padded = (values: number[]): Range => niceRange(padRange(extentOf(values) ?? [-1, 1], 0.05))
const button = 'rounded border border-current px-2 py-0.5 text-xs font-semibold disabled:opacity-50'

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-end gap-3">
      <span className="text-muted-foreground text-xs font-medium">{label}</span>
      {children}
    </div>
  )
}

const LEARNERS: Learners & { maxSteps: number } = { students: 300, items: 60, attempts: 20, spread: 2, seed: 1, maxSteps: 1000 }

function LearnerRows({
  v,
  set,
}: {
  v: Learners & { maxSteps: number }
  set: (patch: Partial<Learners & { maxSteps: number }>) => void
}) {
  return (
    <Row label="1 · students and items">
      <NumberField
        label="students"
        value={v.students}
        onChange={(x) => set({ students: x })}
        min={20}
        max={2000}
        integer
        ladder={[100, 300, 600]}
      />
      <NumberField
        label="items in the bank"
        value={v.items}
        onChange={(x) => set({ items: x })}
        min={5}
        max={300}
        integer
        ladder={[30, 60, 120]}
      />
      <NumberField
        label="items each student attempts"
        value={v.attempts}
        onChange={(x) => set({ attempts: x })}
        min={2}
        max={300}
        integer
        ladder={[10, 20, 40]}
      />
      <NumberField
        label="difficulty spread (b ~ U(−s, s))"
        value={v.spread}
        onChange={(x) => set({ spread: x })}
        min={0.5}
        max={3}
        step={0.1}
        slider
      />
      <NumberField label="seed" value={v.seed} onChange={(x) => set({ seed: x })} min={0} max={9999} integer />
    </Row>
  )
}

function FitRow({ maxSteps, set }: { maxSteps: number; set: (patch: { maxSteps: number }) => void }) {
  return (
    <Row label="3 · fit">
      <NumberField
        label="L-BFGS steps per fit"
        value={maxSteps}
        onChange={(x) => set({ maxSteps: x })}
        min={1}
        max={5000}
        integer
        ladder={[100, 300, 1000, 3000]}
      />
    </Row>
  )
}

/** The Train button, a progress bar and a status line (aifn TrainControls). */
function TrainBar({
  running,
  progress,
  text,
  onTrain,
  colour,
}: {
  running: boolean
  progress: number
  text: string
  onTrain: () => void
  colour: string
}) {
  return (
    <div className="flex items-center gap-3 text-xs">
      <button type="button" className={button} disabled={running} onClick={onTrain}>
        {running ? 'training…' : 'Train'}
      </button>
      <div className="h-1.5 w-48 rounded bg-current/10">
        <div className="h-1.5 rounded" style={{ width: `${Math.round(100 * progress)}%`, background: colour }} />
      </div>
      <span className="opacity-70">{text}</span>
    </div>
  )
}

/** A worker job started by the Train button; the last finished result stays while a new one runs. */
function useTrained<R>(name: string) {
  const [requested, setRequested] = useState<LearnerJob | null>(null)
  const stages = useMemo(
    () => [workerStage<undefined, R>({ name, createWorker, input: () => requested })],
    [requested, name],
  )
  const job = useJob<R>({ stages, inputs: [requested], active: requested !== null })
  const [held, setHeld] = useState<{ job: LearnerJob; result: R } | null>(null)
  if (job.phase === 'done' && job.result !== undefined && requested && held?.result !== job.result)
    setHeld({ job: requested, result: job.result })
  const running = requested !== null && job.phase !== 'done' && job.phase !== 'error'
  return { request: setRequested, running, progress: job.progress, held, error: job.phase === 'error' }
}

/** Students' estimated against true abilities, one point set per number of conditions. */
function abilityScatter(
  t: ReturnType<typeof useTokens>,
  truth: number[],
  estimate: ArrayLike<number> | undefined,
  counts: number[],
): PointSet[] {
  if (!estimate) return []
  return COUNTS.flatMap((name, c) => {
    const pick = counts.flatMap((k, p) => (k === c ? [p] : []))
    return pick.length
      ? [{ name, x: pick.map((p) => truth[p] ?? 0), y: pick.map((p) => estimate[p] ?? 0), colour: slot(t, c), size: 5 }]
      : []
  })
}

/** Estimated against true ability with the line θ̂ = θ, on equal axes. */
function abilityChart(
  fig: Figure,
  t: ReturnType<typeof useTokens>,
  title: string,
  truth: number[],
  estimate: ArrayLike<number> | undefined,
  counts: number[],
  range: Range,
) {
  return cartesian(
    [
      lines(estimate ? [{ name: 'θ̂ = θ', x: range, y: range, colour: t.fg, dash: 'dashed', width: 1 }] : []),
      points(abilityScatter(t, truth, estimate, counts)),
    ],
    {
      figure: fig,
      title,
      x: { label: 'true ability θ', limits: range },
      y: { label: 'estimated ability θ̂', limits: range },
      aspect: 'equal',
    },
  )
}

/** Grouped bars of the ability bias in each group, one bar per model. */
const biasBars = (t: ReturnType<typeof useTokens>, models: { model: LearnerModelKind; equity: LearnerModelResult['equity'] }[]) =>
  bars(
    GROUPS,
    ORDER.flatMap((m) => {
      const r = models.find((x) => x.model === m)
      return r
        ? [
            {
              name: MODELS[m].name,
              values: GROUPS.map((_, g) => {
                const b = r.equity.groups.find((x) => x.group === g)?.bias ?? 0
                return Number.isFinite(b) ? b : 0
              }),
              colour: slot(t, MODELS[m].slot),
            },
          ]
        : []
    }),
  )

// ── 1 · Ability without the zeros' bias ──────────────────────────────────────────────────────────────────────────────

export function ZeroInflatedAbilitySpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({
    ...LEARNERS,
    dyslexia: 0.6,
    dyscalculia: 0.6,
    spd: 0.6,
    baseRate: 0.02,
    baseline: 'irt' as Baseline,
  })
  const trained = useTrained<LearnerRunResult>('fitting the learner models')
  const run = trained.held?.result
  const key = trained.held ? JSON.stringify(trained.held.job) : ''
  const of = (m: LearnerModelKind): LearnerModelResult | undefined => run?.results.find((r) => r.model === m)
  const baseline = of(v.baseline)
  const zilm = of('zilm')
  const counts = useMemo(() => (run ? Array.from(run.truth.conditionCount, (c) => Math.min(2, c)) : []), [run])
  const truthAbility = useMemo(() => (run ? Array.from(run.truth.ability) : []), [run])
  const abilityRange = useHeldRange(
    padded([
      ...truthAbility,
      ...(baseline ? Array.from(baseline.fit.ability) : []),
      ...(zilm ? Array.from(zilm.fit.ability) : []),
    ]),
    key,
  )
  const biasRange = useHeldRange(
    padded([0, ...(run?.results ?? []).flatMap((r) => r.equity.groups.map((g) => g.bias).filter(Number.isFinite))]),
    key,
  )
  const zeros = zilm?.zeros
  const zeroX = useMemo(
    () =>
      zeros && run
        ? Array.from(zeros.student, (p, j) => (run.truth.ability[p] ?? 0) - (run.truth.difficulty[zeros.item[j] ?? 0] ?? 0))
        : [],
    [zeros, run],
  )
  const marginRange = useHeldRange(padded(zeroX.length ? zeroX : [-1, 1]), key)
  const empty = !trained.held ? 'press Train to start' : undefined
  const baselineTitle = empty ?? MODELS[v.baseline].name
  const buildBaseline = useCallback(
    (fig: Figure) => abilityChart(fig, t, baselineTitle, truthAbility, baseline?.fit.ability, counts, abilityRange),
    [t, baselineTitle, truthAbility, baseline, counts, abilityRange],
  )
  const zilmTitle = empty ?? 'IRT-ZILM'
  const buildZilm = useCallback(
    (fig: Figure) => abilityChart(fig, t, zilmTitle, truthAbility, zilm?.fit.ability, counts, abilityRange),
    [t, zilmTitle, truthAbility, zilm, counts, abilityRange],
  )
  const buildBias = useCallback(
    (fig: Figure) =>
      cartesian(run ? [biasBars(t, run.results)] : [], {
        figure: fig,
        title: 'ability bias by group',
        x: { label: 'group' },
        y: { label: 'mean θ̂ − θ (bias)', limits: biasRange },
      }),
    [run, t, biasRange],
  )
  const buildZeros = useCallback(
    (fig: Figure) =>
      cartesian(
        zeros
          ? [
              points(
                ZEROS.flatMap((name, kind) => {
                  const pick = Array.from(zeros.structural).flatMap((s, j) => ((s ? 0 : 1) === kind ? [j] : []))
                  return pick.length
                    ? [
                        {
                          name,
                          x: pick.map((j) => zeroX[j] ?? 0),
                          y: pick.map((j) => zeros.posterior[j] ?? 0),
                          colour: slot(t, 6 + kind),
                          size: 4,
                          opacity: 0.7,
                          symbol: kind === 0 ? 'circle' : 'triangle',
                        },
                      ]
                    : []
                }),
              ),
            ]
          : [],
        {
          figure: fig,
          title: 'which zeros came from the context',
          x: { label: 'true θ − b of the student and item', limits: marginRange },
          y: { label: 'posterior that the zero is structural', limits: [0, 1] },
        },
      ),
    [zeros, zeroX, t, marginRange],
  )
  const onTrain = () =>
    trained.request({
      kind: 'run',
      data: { students: v.students, items: v.items, attempts: v.attempts, spread: v.spread, seed: v.seed },
      inflation: { dyslexia: v.dyslexia, dyscalculia: v.dyscalculia, spd: v.spd },
      baseRate: v.baseRate,
      maxSteps: v.maxSteps,
    })
  const readouts: ReadoutItem[] = [
    ...ORDER.map((m) => {
      const r = of(m)
      return {
        label: `${MODELS[m].name}: equity gap · ability RMSE · held-out NLL`,
        value: r ? `${fmt(r.equity.gap)} · ${fmt(r.equity.rmse)} · ${fmt(r.test.nll)}` : '—',
      }
    }),
    { label: 'IRT-ZILM π₀ (fitted)', value: zilm ? fmt(1 / (1 + Math.exp(-zilm.fit.intercept))) : '—' },
    { label: 'structural-zero AUROC', value: fmt(zeros?.auroc) },
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Ability estimates with and without zero inflation"
      purpose="A learner model reads every zero as low ability. When an item's delivery or response type is unsuitable for a student's condition, some zeros come from the context instead, and IRT underestimates those students. IRT-ZILM gives each zero a second cause, a structural zero with probability π that depends on the student's conditions and the item's format, and its ability estimates lose most of the bias."
      controls={
        <div className="flex w-full flex-col gap-3">
          <LearnerRows v={v} set={set} />
          <Row label="2 · zero-inflation rate on a fully unsuitable item">
            <NumberField label="dyslexia r₁" value={v.dyslexia} onChange={(x) => set({ dyslexia: x })} min={0} max={0.95} step={0.05} slider />
            <NumberField
              label="dyscalculia r₂"
              value={v.dyscalculia}
              onChange={(x) => set({ dyscalculia: x })}
              min={0}
              max={0.95}
              step={0.05}
              slider
            />
            <NumberField label="SPD r₃" value={v.spd} onChange={(x) => set({ spd: x })} min={0} max={0.95} step={0.05} slider />
            <NumberField
              label="every student, suitable item π₀"
              value={v.baseRate}
              onChange={(x) => set({ baseRate: x })}
              min={0.001}
              max={0.2}
              step={0.001}
              slider
            />
          </Row>
          <FitRow maxSteps={v.maxSteps} set={set} />
          <Row label="4 · compare">
            <Choice label="baseline in the first scatter" value={v.baseline} onChange={(b) => set({ baseline: b })} options={BASELINES} />
          </Row>
          <TrainBar
            running={trained.running}
            progress={trained.running ? trained.progress : run ? 1 : 0}
            text={trained.error ? 'the fit failed' : trained.running ? 'fitting in a worker…' : run ? '3 models fitted' : 'not trained'}
            onTrain={onTrain}
            colour={slot(t, MODELS.zilm.slot)}
          />
        </div>
      }
      readouts={readouts}
      caption="learnerResponses (composed in ./learner-models on omai-engine draws) simulates the paper's setting (Table 1): θ ~ N(0, 1) independent of the conditions (dyslexia 10%, dyscalculia 6%, SPD 11%), items with b ~ U(−s, s), a ~ U(0.5, 4), guessing c ~ U(0, 0.15) and a random delivery, response and content type; a response is a structural zero with probability π, where logit π = logit π₀ + Σₖ zₖ uₖ(item)(logit rₖ − logit π₀) and uₖ ∈ [0, 1] is how unsuitable the item's format is for condition k. learnerModelRun holds out 20% of the answers, then fits IRT, a linear KTM (the same condition × format features added to the logit) and IRT-ZILM by penalised joint maximum likelihood (omai autodiff gradients, L-BFGS), in a worker. Top: estimated against true ability for the chosen baseline and for IRT-ZILM, coloured by the student's number of conditions. Bottom left: the mean signed error of θ̂ in each group; the equity gap is the mean error of students with a condition minus that of students without. Bottom right: every observed zero by how far the student's true ability is above the item's difficulty, against IRT-ZILM's posterior π/(π + (1 − π)(1 − p)) that it is structural, coloured by what it truly was. Press Train; hover a point for its values."
    >
      <div
        className="grid w-full grid-cols-1 gap-3 md:grid-cols-2"
        style={{ opacity: trained.running && run ? 0.5 : 1 }}
      >
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildBaseline} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildZilm} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildBias} />
        <ResponsiveChart className="min-w-0" aspect={360 / 280} build={buildZeros} />
      </div>
    </FigureFrame>
  )
}

// ── 2 · Equity as the zero-inflation gap grows ───────────────────────────────────────────────────────────────────────

export function LearnerEquitySweepSpecimen() {
  const t = useTokens()
  const { values: v, set } = useParams({ ...LEARNERS, top: 0.8, points: 6, baseRate: 0.02 })
  const rates = useMemo(
    () => Array.from({ length: v.points }, (_, j) => v.baseRate + ((v.top - v.baseRate) * j) / (v.points - 1)),
    [v.points, v.baseRate, v.top],
  )
  const trained = useTrained<LearnerSweepResult>('sweeping the zero-inflation rate')
  const run = trained.held?.result
  const key = trained.held ? JSON.stringify(trained.held.job) : ''
  const pts = useMemo(() => run?.points ?? [], [run])
  const [picked, setPicked] = useState<{ run: unknown; index: number } | null>(null)
  const index = Math.min(picked && picked.run === run ? picked.index : pts.length - 1, Math.max(0, pts.length - 1))
  const at = pts[index]
  const trainedRates = trained.held?.job.kind === 'sweep' ? trained.held.job.rates : rates
  const rMax = Math.max(...trainedRates)
  const pickRate = (r: number) => {
    let best = 0
    pts.forEach((p, i) => {
      if (Math.abs(p.rate - r) < Math.abs((pts[best]?.rate ?? 0) - r)) best = i
    })
    setPicked({ run, index: best })
  }
  // One curve per model over the swept rates, of the equity gap and of the ability RMSE.
  const [gapCurves, rmseCurves] = useMemo(() => {
    const x = pts.map((p) => p.rate)
    const of = (f: (r: SweepModel) => number): Curve[] =>
      ORDER.map((m) => ({
        name: MODELS[m].name,
        x,
        y: pts.map((p) => {
          const r = p.models.find((y) => y.model === m)
          return r ? f(r) : Number.NaN
        }),
        colour: slot(t, MODELS[m].slot),
        markers: true,
      }))
    return [of((r) => r.equity.gap), of((r) => r.equity.rmse)]
  }, [pts, t])
  const finite = (cs: Curve[]) => cs.flatMap((c) => Array.from(c.y as readonly number[])).filter(Number.isFinite)
  const gapRange = useHeldRange(padded([0, ...finite(gapCurves)]), key)
  const rmseRange = useHeldRange(padded([0, ...finite(rmseCurves)]), key)
  const biasRange = useHeldRange(
    padded([0, ...pts.flatMap((p) => p.models.flatMap((r) => r.equity.groups.map((g) => g.bias))).filter(Number.isFinite)]),
    key,
  )
  const empty = !trained.held ? 'press Train to start' : undefined
  const buildGap = useCallback(
    (fig: Figure) =>
      cartesian(
        [
          lines([
            ...(run ? [{ name: 'equitable', x: [0, rMax], y: [0, 0], colour: t.muted, dash: 'dashed' as const, width: 1 }] : []),
            ...(pts.length ? gapCurves : []),
          ]),
        ],
        {
          figure: fig,
          title: empty ?? 'equity gap',
          x: { label: 'zero-inflation rate r on an unsuitable item', limits: [0, rMax] },
          y: { label: 'equity gap (mean θ̂ − θ: with − without)', limits: gapRange },
        },
      ),
    [run, pts, gapCurves, t, rMax, gapRange, empty],
  )
  const buildRmse = useCallback(
    (fig: Figure) =>
      cartesian([lines(pts.length ? rmseCurves : [])], {
        figure: fig,
        title: 'ability error',
        x: { label: 'zero-inflation rate r on an unsuitable item', limits: [0, rMax] },
        y: { label: 'ability RMSE', limits: rmseRange },
      }),
    [pts, rmseCurves, rMax, rmseRange],
  )
  const buildBias = useCallback(
    (fig: Figure) =>
      cartesian(at ? [biasBars(t, at.models)] : [], {
        figure: fig,
        title: at ? `bias by group at r = ${fmt(at.rate, 2)}` : 'bias by group',
        x: { label: 'group' },
        y: { label: 'mean θ̂ − θ (bias)', limits: biasRange },
      }),
    [at, t, biasRange],
  )
  const marker = at ? (
    <DraggableLine axis="x" value={at.rate} onChange={pickRate} label={`r = ${fmt(at.rate, 2)}`} colour={t.fg} />
  ) : undefined
  const onTrain = () =>
    trained.request({
      kind: 'sweep',
      data: { students: v.students, items: v.items, attempts: v.attempts, spread: v.spread, seed: v.seed },
      rates,
      baseRate: v.baseRate,
      maxSteps: v.maxSteps,
    })
  const readouts: ReadoutItem[] = [
    { label: 'rate r', value: at ? fmt(at.rate) : '—' },
    {
      label: 'structural zeros: with · without a condition',
      value: at ? `${fmt(at.structuralShare.with)} · ${fmt(at.structuralShare.without)}` : '—',
    },
    ...ORDER.map((m) => {
      const r = at?.models.find((y) => y.model === m)
      return {
        label: `${MODELS[m].name}: gap · ability r · held-out NLL`,
        value: r ? `${fmt(r.equity.gap)} · ${fmt(r.abilityR)} · ${fmt(r.testNll)}` : '—',
      }
    }),
  ]
  return (
    <FigureFrame
      width="fill"
      height="auto"
      title="Equity of learner models as the zero-inflation gap grows"
      purpose="The more often an unsuitable format turns a neurodivergent student's answers into zeros, the further IRT and a context-aware logistic model underestimate those students' abilities; IRT-ZILM attributes most of the extra zeros to the format and keeps the gap between groups much smaller."
      controls={
        <div className="flex w-full flex-col gap-3">
          <LearnerRows v={v} set={set} />
          <Row label="2 · zero-inflation rates swept">
            <NumberField
              label="largest rate r (every condition)"
              value={v.top}
              onChange={(y) => set({ top: y })}
              min={0.1}
              max={0.95}
              step={0.05}
              slider
            />
            <NumberField
              label="rates from π₀ to r"
              value={v.points}
              onChange={(y) => set({ points: y })}
              min={2}
              max={20}
              integer
              ladder={[4, 6, 10]}
            />
            <NumberField label="π₀" value={v.baseRate} onChange={(y) => set({ baseRate: y })} min={0.001} max={0.2} step={0.001} slider />
          </Row>
          <FitRow maxSteps={v.maxSteps} set={set} />
          <TrainBar
            running={trained.running}
            progress={trained.running ? trained.progress : run ? 1 : 0}
            text={
              trained.error
                ? 'the sweep failed'
                : trained.running
                  ? `${Math.round(trained.progress * rates.length)} / ${rates.length} rates`
                  : run
                    ? `${pts.length} rates`
                    : 'not trained'
            }
            onTrain={onTrain}
            colour={slot(t, MODELS.zilm.slot)}
          />
        </div>
      }
      readouts={readouts}
      caption="Each rate r gets its own dataset from learnerResponses (same seed, so the same students and items; every condition's rate on a fully unsuitable item set to r) and learnerModelRun fits IRT, the linear KTM and IRT-ZILM to 80% of its answers, in a worker. Left: the equity gap, the mean ability error of students with a condition minus that of students without (0 is equitable; negative means they are underestimated). Middle: the ability RMSE over all students. Right: the bias in each group at the rate marked on the left. Press Train; drag the marker on the first two charts to choose the rate shown on the right."
    >
      <div
        className="grid w-full grid-cols-1 gap-3 md:grid-cols-3"
        style={{ opacity: trained.running && run ? 0.5 : 1 }}
      >
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildGap} overlay={marker} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildRmse} overlay={marker} />
        <ResponsiveChart className="min-w-0" aspect={240 / 280} build={buildBias} />
      </div>
    </FigureFrame>
  )
}
