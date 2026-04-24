# Texas Counties Population Analysis Dashboard

## Required Libraries

### Primary Dependencies

```txt
trame
trame-client
trame-server
trame-vuetify
trame-vtk
trame-vega
trame-html
pandas
numpy
scipy
scikit-learn
statsmodels
vtk
altair
vega
requests
beautifulsoup4
wikipedia-api
```

### Additional Dependencies

```txt
plotly
```

### Python Standard Library (no install needed)

The project also uses standard-library modules such as:

```txt
json
datetime
traceback
```

## Data Files Required

1. **VTK File** (`texas_counties_converted.vtk`)
   - Contains county boundary data for Texas
   - Must include "CountyNames" cell data array
   - Used for geographic visualization

2. **Population Data** (`texas_population.csv`)
   - Contains population data for Texas counties
   - Required columns:
     - First column: County names
     - Years 2010-2019 as subsequent columns
     - Population values as numbers

## Run

### Option A (recommended): use the provided batch file (Windows)

From the project folder, run:

```bat
run.bat
```

### Option B: run directly with the project virtual environment

From PowerShell in the project folder:

```powershell
.\venv\Scripts\python.exe .\Project_Final_Source_Code.py --server
```

Then open the printed **Local** URL (for example `http://localhost:7654/`).
