# Texas Counties Population Analysis Dashboard

## Required Libraries

### Primary Dependencies
```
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
```
plotly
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
