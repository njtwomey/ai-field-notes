/**
 * The figure-state pages of the UI kit (`/ui-kit/<page>`): state from one `useParams` record, probes, a sliced `useJob`
 * and equations. `make lab-shots ARGS="--only ui-kit"` shoots them with the rest of the kit.
 */
import type { ReactNode } from 'react'
import type { LabPage } from '@lab/layout'
import {
  EquationFigure,
  EquationStepsFigure,
  FigureStateFigure,
  RasterProbeFigure,
  SchedulerFigure,
  SharedProbeFigure,
} from './StateFigures'

const page = (slug: string, title: string, description: string, body: () => ReactNode): LabPage => ({
  key: `ui-kit/${slug}`,
  title,
  description,
  render: () => <div className="flex flex-col gap-6">{body()}</div>,
})

export const stateKitPages: LabPage[] = [
  page(
    'state',
    'State: useParams',
    'One useParams record gives the grouped control rows, a reveal row, typed values, a handle on the chart and reset.',
    () => <FigureStateFigure />,
  ),
  page(
    'probes',
    'State: probes',
    'A probe shared by two plots, and a point probe on a raster set by pressing anywhere, with its slice and readout.',
    () => (
      <>
        <SharedProbeFigure />
        <RasterProbeFigure />
      </>
    ),
  ),
  page(
    'scheduler',
    'State: useJob',
    'An expensive derived path under a draggable start: a useJob generator run in slices against a plain memo, with run times.',
    () => <SchedulerFigure />,
  ),
  page(
    'equations',
    'State: equations',
    'The equation band with live values, and the chain rule as a sequence of equations played with a Player.',
    () => (
      <>
        <EquationFigure />
        <EquationStepsFigure />
      </>
    ),
  ),
]
