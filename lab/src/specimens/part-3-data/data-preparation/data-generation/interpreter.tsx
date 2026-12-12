import type { Specimen } from '@lab/specimen'
import { DatasetFromCode } from './_interpreter/figures'

export const specimens: Specimen[] = [
  {
    module: 'part-3-data/data-preparation/data-generation',
    title: 'Interpreter: a dataset from code',
    description:
      'A JavaScript program, run in a worker with a prelude of seeded omai-engine draws, maths and statistics, makes a dataset; linear or logistic regression (linearModel) is fitted to it.',
    tags: ['interpreter', 'code editor', 'linear regression', 'logistic regression', 'seeds'],
    render: () => <DatasetFromCode />,
  },
]
