import './shared.css';

export interface PeriodicCell {
  symbol: string;
  name: string;
  col: number;
  row: number;
}

const RAW: [string, string, number, number][] = [
  ['H', 'Hydrogen', 1, 1],
  ['He', 'Helium', 18, 1],
  ['Li', 'Lithium', 1, 2],
  ['Be', 'Beryllium', 2, 2],
  ['B', 'Boron', 13, 2],
  ['C', 'Carbon', 14, 2],
  ['N', 'Nitrogen', 15, 2],
  ['O', 'Oxygen', 16, 2],
  ['F', 'Fluorine', 17, 2],
  ['Ne', 'Neon', 18, 2],
  ['Na', 'Sodium', 1, 3],
  ['Mg', 'Magnesium', 2, 3],
  ['Al', 'Aluminium', 13, 3],
  ['Si', 'Silicon', 14, 3],
  ['P', 'Phosphorus', 15, 3],
  ['S', 'Sulfur', 16, 3],
  ['Cl', 'Chlorine', 17, 3],
  ['Ar', 'Argon', 18, 3],
  ['K', 'Potassium', 1, 4],
  ['Ca', 'Calcium', 2, 4],
  ['Sc', 'Scandium', 3, 4],
  ['Ti', 'Titanium', 4, 4],
  ['V', 'Vanadium', 5, 4],
  ['Cr', 'Chromium', 6, 4],
  ['Mn', 'Manganese', 7, 4],
  ['Fe', 'Iron', 8, 4],
  ['Co', 'Cobalt', 9, 4],
  ['Ni', 'Nickel', 10, 4],
  ['Cu', 'Copper', 11, 4],
  ['Zn', 'Zinc', 12, 4],
  ['Ga', 'Gallium', 13, 4],
  ['Ge', 'Germanium', 14, 4],
  ['As', 'Arsenic', 15, 4],
  ['Se', 'Selenium', 16, 4],
  ['Br', 'Bromine', 17, 4],
  ['Kr', 'Krypton', 18, 4],
  ['Rb', 'Rubidium', 1, 5],
  ['Sr', 'Strontium', 2, 5],
  ['Y', 'Yttrium', 3, 5],
  ['Zr', 'Zirconium', 4, 5],
  ['Nb', 'Niobium', 5, 5],
  ['Mo', 'Molybdenum', 6, 5],
  ['Tc', 'Technetium', 7, 5],
  ['Ru', 'Ruthenium', 8, 5],
  ['Rh', 'Rhodium', 9, 5],
  ['Pd', 'Palladium', 10, 5],
  ['Ag', 'Silver', 11, 5],
  ['Cd', 'Cadmium', 12, 5],
  ['In', 'Indium', 13, 5],
  ['Sn', 'Tin', 14, 5],
  ['Sb', 'Antimony', 15, 5],
  ['Te', 'Tellurium', 16, 5],
  ['I', 'Iodine', 17, 5],
  ['Xe', 'Xenon', 18, 5],
  ['Cs', 'Caesium', 1, 6],
  ['Ba', 'Barium', 2, 6],
  ['La', 'Lanthanum', 3, 6],
  ['Hf', 'Hafnium', 4, 6],
  ['Ta', 'Tantalum', 5, 6],
  ['W', 'Tungsten', 6, 6],
  ['Re', 'Rhenium', 7, 6],
  ['Os', 'Osmium', 8, 6],
  ['Ir', 'Iridium', 9, 6],
  ['Pt', 'Platinum', 10, 6],
  ['Au', 'Gold', 11, 6],
  ['Hg', 'Mercury', 12, 6],
  ['Tl', 'Thallium', 13, 6],
  ['Pb', 'Lead', 14, 6],
  ['Bi', 'Bismuth', 15, 6],
];

export const PERIODIC: PeriodicCell[] = RAW.map(([symbol, name, col, row]) => ({
  symbol,
  name,
  col,
  row,
}));

export const UNDETECTABLE = ['H', 'He', 'Li'];

const UNDETECTABLE_REASON =
  'no EDS detector on this column sees it — its characteristic line sits below the detector window';

export interface PeriodicTableProps {
  selected: string[];
  onToggle: (symbol: string) => void;
  whyId?: string;
}

export function PeriodicTable({ selected, onToggle, whyId = 'wf-ptable-undetectable' }: PeriodicTableProps) {
  return (
    <div className="wf-ptable-wrap">
      <div className="wf-ptable" role="group" aria-label="Expected elements">
        {PERIODIC.map((cell) => {
          const off = UNDETECTABLE.includes(cell.symbol);
          const on = selected.includes(cell.symbol);
          return (
            <button
              key={cell.symbol}
              type="button"
              className="wf-ptable__cell"
              style={{ gridColumn: cell.col, gridRow: cell.row }}
              data-on={on}
              aria-pressed={on}
              aria-disabled={off}
              aria-label={`${cell.symbol}, ${cell.name}`}
              aria-describedby={off ? whyId : undefined}
              title={off ? UNDETECTABLE_REASON : cell.name}
              onClick={() => {
                if (off) return;
                onToggle(cell.symbol);
              }}
            >
              {cell.symbol}
            </button>
          );
        })}
      </div>
      <p className="wf-ptable__why" id={whyId}>
        {`${UNDETECTABLE.join(', ')} cannot be picked — ${UNDETECTABLE_REASON}.`}
      </p>
    </div>
  );
}
