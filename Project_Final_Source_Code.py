from trame.app import get_server
from trame.ui.vuetify3 import SinglePageWithDrawerLayout
from trame.widgets import vtk, vuetify3
from trame_vega.widgets import vega
import vtk as vtk_lib
import pandas as pd
import altair as alt
import traceback
import base64
from scipy import stats
import numpy as np
import requests
from bs4 import BeautifulSoup
import wikipedia
from trame.widgets import html
from datetime import datetime
import json
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from scipy.spatial.distance import cdist
import os

server = get_server()
state, ctrl = server.state, server.controller

# Initialize data paths (relative to script location)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VTK_FILE = os.path.join(_SCRIPT_DIR, "texas_counties_converted.vtk")
CSV_FILE = os.path.join(_SCRIPT_DIR, "texas_population.csv")


# Load data first
population_data = pd.read_csv(CSV_FILE)
population_data.rename(columns={population_data.columns[0]: "County"}, inplace=True)
population_data['County'] = population_data['County'].str.strip()

# Get counties list
counties = sorted(population_data['County'].unique())
county_list = list(counties)
CHART_TYPE_ITEMS = [
    "POPULATION TREND",
    "GROWTH RATE",
    "STATE POPULATION %",
    "POPULATION RANK",
    "STATE MEAN",
]

# Initialize state
state.counties = county_list
state.selected_county = counties[0] if len(counties) > 0 else None
state.chart_type = "POPULATION TREND"
state.visualization_mode = "standard"
state.county_details = None
state.show_comparison = False
state.county1 = None
state.county2 = None
state.selected_year = 2019
state.drawer = False
state.current_view = "dashboard"
state.dark_mode = False
state.cluster_analysis = False
state.show_predictions = False
state.selected_metrics = []
state.correlation_matrix = None
state.forecast_data = {'years': [], 'values': []}  # Will store forecast as a list
state.similar_counties = []  # Initialize as empty list
state.confidence_score = 0  # Initialize as number
state.advanced_metrics = {}  # Initialize as dictionary
state.cluster_centers = None
state.cluster_labels = None
state.cluster_stats = None
state.cluster_description = "No cluster analysis available"

def get_county_details(county_name):
    """Fetch county details from various sources"""
    try:
        # Get data for the selected year
        county_data = processed_data[
            (processed_data['County'] == county_name) & 
            (processed_data['Year'] == state.selected_year)
        ].iloc[0]
        
        current_population = county_data['Population']
        growth_rate = county_data['Growth_Rate']
        
        # Get region
        region = next((r for r, counties in REGIONS.items() 
                      if county_name in counties), 'Other')
        
        # Try to get Wikipedia summary
        try:
            wiki_query = f"{county_name} County, Texas"
            wiki_summary = wikipedia.summary(wiki_query, sentences=2)
        except:
            wiki_summary = "Wikipedia summary not available."

        details = {
            "name": county_name,
            "region": region,
            "current_population": f"{int(current_population):,}",
            "growth_rate": f"{growth_rate:.1f}%",
            "wiki_summary": wiki_summary,
            "year": state.selected_year
        }
        
        return details
    except Exception as e:
        print(f"Error getting county details: {e}")
        return None

# Define the functions first
def calculate_population_metrics(df):
    """Calculate various population metrics"""
    year_cols = [col for col in df.columns if col != 'County']
    melted = df.melt(id_vars=['County'], var_name='Year', value_name='Population')
    melted['Year'] = pd.to_numeric(melted['Year'])

    state_metrics = melted.groupby('Year').agg({
        'Population': ['sum', 'mean', 'median']
    }).reset_index()
    state_metrics.columns = ['Year', 'State_Total', 'State_Mean', 'State_Median']

    melted = melted.merge(state_metrics, on='Year')
    melted['Pct_of_State'] = (melted['Population'] / melted['State_Total'] * 100)
    melted['Relative_to_Mean'] = (melted['Population'] / melted['State_Mean'])
    melted['Growth_Rate'] = melted.groupby('County')['Population'].pct_change() * 100
    melted['Rank'] = melted.groupby('Year')['Population'].rank(ascending=False)

    return melted

def calculate_population_density_metrics(df):
    """Calculate population density metrics for visualization"""
    year_cols = [col for col in df.columns if col != 'County']
    melted = df.melt(id_vars=['County'], var_name='Year', value_name='Population')
    melted['Year'] = pd.to_numeric(melted['Year'])
    
    # Add region classification using the REGIONS dictionary that will be defined
    def classify_region(county):
        for region, counties in REGIONS.items():
            if county in counties:
                return region
        return 'Other'
    
    melted['Region'] = melted['County'].apply(classify_region)
    
    # Calculate density estimates for each year and region
    density_data = []
    for year in melted['Year'].unique():
        year_data = melted[melted['Year'] == year]
        for region in year_data['Region'].unique():
            region_data = year_data[year_data['Region'] == region]
            
            # Calculate kernel density estimation
            if len(region_data) > 1:  # Need at least 2 points for KDE
                kde = stats.gaussian_kde(region_data['Population'])
                population_range = np.linspace(
                    region_data['Population'].min(),
                    region_data['Population'].max(),
                    100
                )
                density = kde(population_range)
                
                # Store results in format similar to penguin example
                for pop, dens in zip(population_range, density):
                    density_data.append({
                        'Year': year,
                        'Region': region,
                        'Population': pop,
                        'Density': dens
                    })
    
    return pd.DataFrame(density_data)

# Now define REGIONS
REGIONS = {
    'East': [
        'Anderson', 'Angelina', 'Bowie', 'Camp', 'Cass', 'Cherokee', 'Delta', 
        'Franklin', 'Gregg', 'Hardin', 'Harrison', 'Henderson', 'Hopkins', 
        'Houston', 'Jasper', 'Jefferson', 'Lamar', 'Marion', 'Morris', 
        'Nacogdoches', 'Newton', 'Orange', 'Panola', 'Polk', 'Red River', 
        'Rusk', 'Sabine', 'San Augustine', 'San Jacinto', 'Shelby', 'Smith', 
        'Titus', 'Trinity', 'Tyler', 'Upshur', 'Van Zandt', 'Wood'
    ],
    'Central': [
        'Austin', 'Bastrop', 'Bell', 'Blanco', 'Bosque', 'Brazos', 'Burleson',
        'Burnet', 'Caldwell', 'Coryell', 'Falls', 'Fayette', 'Freestone', 
        'Grimes', 'Hamilton', 'Hayes', 'Hill', 'Lampasas', 'Lee', 'Leon', 
        'Limestone', 'Llano', 'Madison', 'McLennan', 'Milam', 'Mills', 
        'Robertson', 'San Saba', 'Travis', 'Walker', 'Washington', 'Williamson'
    ],
    'North': [
        'Archer', 'Clay', 'Collin', 'Cooke', 'Dallas', 'Denton', 'Ellis',
        'Erath', 'Fannin', 'Grayson', 'Hood', 'Hunt', 'Johnson', 'Kaufman',
        'Montague', 'Navarro', 'Palo Pinto', 'Parker', 'Rockwall', 'Somervell',
        'Tarrant', 'Wise'
    ],
    'South': [
        'Aransas', 'Bee', 'Bexar', 'Brooks', 'Cameron', 'Comal', 'DeWitt',
        'Duval', 'Goliad', 'Guadalupe', 'Hidalgo', 'Jim Hogg', 'Jim Wells',
        'Karnes', 'Kenedy', 'Kleberg', 'La Salle', 'Live Oak', 'McMullen',
        'Nueces', 'Refugio', 'San Patricio', 'Starr', 'Webb', 'Willacy',
        'Wilson', 'Zapata'
    ],
    'West': [
        'Andrews', 'Brewster', 'Crane', 'Culberson', 'Ector', 'El Paso',
        'Hudspeth', 'Jeff Davis', 'Loving', 'Martin', 'Midland', 'Pecos',
        'Presidio', 'Reeves', 'Terrell', 'Upton', 'Ward', 'Winkler'
    ],
    'Panhandle': [
        'Armstrong', 'Briscoe', 'Carson', 'Castro', 'Childress', 'Collingsworth',
        'Dallam', 'Deaf Smith', 'Donley', 'Gray', 'Hall', 'Hansford', 'Hartley',
        'Hemphill', 'Hutchinson', 'Lipscomb', 'Moore', 'Ochiltree', 'Oldham',
        'Parmer', 'Potter', 'Randall', 'Roberts', 'Sherman', 'Swisher', 'Wheeler'
    ]
}

# Add catch-all 'Other' category for any counties not explicitly listed
all_defined_counties = set(sum(REGIONS.values(), []))
all_counties = set(population_data['County'].unique())
other_counties = all_counties - all_defined_counties
REGIONS['Other'] = list(other_counties)

# Now process the data after all functions and REGIONS are defined
processed_data = calculate_population_metrics(population_data)
density_data = calculate_population_density_metrics(population_data)

# VTK setup
renderer = vtk_lib.vtkRenderer()
render_window = vtk_lib.vtkRenderWindow()
render_window.AddRenderer(renderer)
renderer.SetBackground(1.0, 1.0, 1.0)

# Global variables
reader = vtk_lib.vtkPolyDataReader()
lut = vtk_lib.vtkLookupTable()
actor = vtk_lib.vtkActor()
county_cell_map = {}

def create_chart(county_name, chart_type):
    """Create a chart based on the selected type"""
    if not county_name:
        return None

    county_data = processed_data[processed_data['County'] == county_name]

    try:
        # Let Vega-Lite size to the card width, with taller canvas for readability
        base = alt.Chart(county_data).properties(
            width="container",
            height=560,
        ).interactive()

        if chart_type == "POPULATION TREND":
            chart = base.mark_line(
                point=True,
                color='#4CAF50',
                strokeWidth=3
            ).encode(
                x=alt.X('Year:Q', title='Year'),
                y=alt.Y('Population:Q',
                        title='Population',
                        axis=alt.Axis(format=',.0f'),
                        scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Population:Q', title='Population', format=',.0f')
                ]
            ).properties(title=f"Population Trend for {county_name} (2010-2019)")

        elif chart_type == "GROWTH RATE":
            chart = base.mark_bar().encode(
                x=alt.X('Year:Q', title='Year'),
                y=alt.Y('Growth_Rate:Q',
                        title='Growth Rate (%)',
                        axis=alt.Axis(format='.2f')),
                color=alt.condition(
                    alt.datum.Growth_Rate > 0,
                    alt.value('#4CAF50'),
                    alt.value('#FF5252')),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Growth_Rate:Q', title='Growth Rate', format='.2%')
                ]
            ).properties(title=f"Annual Population Growth Rate for {county_name}")

        elif chart_type == "STATE POPULATION %":
            chart = base.mark_area(
                color='#FF9800',
                opacity=0.6,
                line=True
            ).encode(
                x=alt.X('Year:Q', title='Year'),
                y=alt.Y('Pct_of_State:Q',
                        title='Percentage of State Population',
                        axis=alt.Axis(format='.2f')),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Pct_of_State:Q', title='% of State Population', format='.2f')
                ]
            ).properties(title=f"Percentage of Texas Population - {county_name}")

        elif chart_type == "POPULATION RANK":
            chart = base.mark_line(
                color='#9C27B0',
                point=True,
                strokeWidth=3
            ).encode(
                x=alt.X('Year:Q', title='Year'),
                y=alt.Y('Rank:Q',
                        title='Population Rank',
                        scale=alt.Scale(reverse=True),
                        axis=alt.Axis(tickMinStep=1)),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Rank:Q', title='Rank', format='.0f'),
                    alt.Tooltip('Population:Q', title='Population', format=',.0f')
                ]
            ).properties(title=f"Population Ranking Among Texas Counties - {county_name}")

        elif chart_type == "STATE MEAN":
            mean_line = base.mark_rule(
                color='#FF9800',
                strokeDash=[4, 4]
            ).encode(
                y=alt.Y('mean(Relative_to_Mean):Q')
            )

            chart = base.mark_line(
                color='#673AB7',
                point=True
            ).encode(
                x=alt.X('Year:Q', title='Year'),
                y=alt.Y('Relative_to_Mean:Q',
                        title='Ratio to State Mean',
                        axis=alt.Axis(format='.2f')),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Relative_to_Mean:Q', title='Ratio to State Mean', format='.2f'),
                    alt.Tooltip('Population:Q', title='Population', format=',.0f'),
                    alt.Tooltip('State_Mean:Q', title='State Mean', format=',.0f')
                ]
            ).properties(title=f"Population Relative to State Mean - {county_name}") + mean_line

        return chart

    except Exception as e:
        print(f"Error creating chart: {str(e)}")
        traceback.print_exc()
        return None

def create_density_chart(density_data, selected_region=None):
    """Create density-based visualization similar to penguin example"""
    # Filter for selected region if specified
    plot_data = density_data
    if selected_region:
        plot_data = density_data[density_data['Region'] == selected_region]

    base = alt.Chart(plot_data).properties(
        width="container",
        height=400,
        title="Population Distribution by Region"
    )

    # Create area chart similar to penguin example
    chart = base.mark_area(opacity=0.5).encode(
        x=alt.X('Population:Q', 
                title='Population',
                scale=alt.Scale(domain=[plot_data['Population'].min(),
                                      plot_data['Population'].max()])),
        y=alt.Y('Density:Q',
                stack='zero',
                title='Density'),
        color=alt.Color('Region:N',
                       scale=alt.Scale(scheme='category10')),
        tooltip=[
            alt.Tooltip('Region:N'),
            alt.Tooltip('Year:Q'),
            alt.Tooltip('Population:Q', format=',.0f'),
            alt.Tooltip('Density:Q', format='.5f')
        ]
    ).interactive()

    return chart

def create_scatter_matrix(processed_data):
    """Create a scatter plot matrix visualization"""
    
    # Define fields for the matrix
    fields = ['Population', 'Growth_Rate', 'Pct_of_State', 'Relative_to_Mean']
    
    # Create the base chart
    base = alt.Chart(processed_data).properties(
        width=220,
        height=220
    )

    # Create scatter plot matrix
    chart = alt.vconcat(spacing=10)
    
    for y_field in fields:
        row = alt.hconcat(spacing=10)
        for x_field in fields:
            # Create scatter plot
            scatter = base.mark_circle(size=60).encode(
                x=alt.X(f'{x_field}:Q', title=x_field.replace('_', ' ')),
                y=alt.Y(f'{y_field}:Q', title=y_field.replace('_', ' ')),
                color=alt.Color('Region:N', 
                              scale=alt.Scale(scheme='category10')),
                tooltip=[
                    alt.Tooltip('County:N', title='County'),
                    alt.Tooltip('Region:N', title='Region'),
                    alt.Tooltip(x_field + ':Q', 
                              title=x_field.replace('_', ' '), 
                              format='.2f'),
                    alt.Tooltip(y_field + ':Q', 
                              title=y_field.replace('_', ' '), 
                              format='.2f')
                ]
            ).interactive()
            
            # Add selection capabilities
            selection = alt.selection_interval(bind='scales')
            scatter = scatter.add_params(selection)
            
            row |= scatter
        chart &= row
    
    chart = chart.properties(
        title={
            'text': 'Population Metrics Relationships',
            'anchor': 'middle',
            'fontSize': 16
        }
    )
    
    return chart

def create_pie_chart(data, selected_year=None):
    """Create a pie chart showing population distribution by region"""
    if selected_year is None:
        selected_year = data['Year'].max()
    
    # Filter data for selected year
    year_data = data[data['Year'] == selected_year].copy()
    
    # Add region information
    year_data['Region'] = year_data['County'].apply(
        lambda x: next((r for r, counties in REGIONS.items() 
                       if x in counties), 'Other')
    )
    
    # Aggregate data by region
    region_data = year_data.groupby('Region')['Population'].sum().reset_index()
    region_data['Percentage'] = (region_data['Population'] / region_data['Population'].sum() * 100)
    
    # Create Altair chart
    base = alt.Chart(region_data).encode(
        theta=alt.Theta('Population:Q', stack=True),
        color=alt.Color(
            'Region:N',
            scale=alt.Scale(scheme='category10'),
            legend=alt.Legend(title="Region", orient="right")
        ),
        tooltip=[
            alt.Tooltip('Region:N', title='Region'),
            alt.Tooltip('Population:Q', title='Population', format=',.0f'),
            alt.Tooltip('Percentage:Q', title='Percentage', format='.1f')
        ]
    ).properties(
        width="container",
        height=500,
        title=alt.TitleParams(
            text=f"Population Distribution by Region ({selected_year})",
            fontSize=16
        )
    )
    
    # Create the pie chart with both outer arc and labels
    pie = base.mark_arc(outerRadius=180)
    text = base.mark_text(radius=210, size=11).encode(text='Region:N')
    
    # Combine the visualizations
    chart = (pie + text).configure_view(
        strokeWidth=0
    )
    
    return chart



def create_heatmap(data, selected_year=None):
    """Create a heatmap visualization of population metrics"""
    if selected_year is None:
        selected_year = data['Year'].max()
    
    # Filter data for selected year
    year_data = data[data['Year'] == selected_year].copy()
    
    # Add region information
    year_data['Region'] = year_data['County'].apply(
        lambda x: next((r for r, counties in REGIONS.items() 
                       if x in counties), 'Other')
    )
    
    # Create the heatmap using rect marks
    chart = alt.Chart(year_data).mark_rect().encode(
        x=alt.X('Population:Q',
                bin=alt.Bin(maxbins=50),
                title='Population'),
        y=alt.Y('Growth_Rate:Q',
                bin=alt.Bin(maxbins=40),
                title='Growth Rate (%)'),
        color=alt.Color('count()',
                       scale=alt.Scale(scheme='viridis'),
                       title='Number of Counties'),
        tooltip=[
            alt.Tooltip('count()', title='Counties'),
            alt.Tooltip('Population:Q', 
                       aggregate='mean', 
                       format=',.0f', 
                       title='Avg Population'),
            alt.Tooltip('Growth_Rate:Q', 
                       aggregate='mean', 
                       format='.2f', 
                       title='Avg Growth Rate')
        ]
    ).properties(
        width="container",
        height=400,
        title=f"Population vs Growth Rate Distribution ({selected_year})"
    )

    # Add configuration for better visualization
    chart = chart.configure_view(
        stroke='transparent'
    ).configure_axis(
        gridColor='white'
    )

    return chart


def create_regional_bar_chart(data, selected_year=None):
    """Create a regional population bar chart"""
    if selected_year is None:
        selected_year = data['Year'].max()
    
    # Filter data for selected year
    year_data = data[data['Year'] == selected_year].copy()
    
    # Add region information and aggregate by region
    year_data['Region'] = year_data['County'].apply(
        lambda x: next((r for r, counties in REGIONS.items() 
                       if x in counties), 'Other')
    )
    region_data = year_data.groupby('Region')['Population'].sum().reset_index()
    
    # Create Altair chart
    chart = alt.Chart(region_data).mark_bar().encode(
        x=alt.X('Region:N', title='Region'),
        y=alt.Y(
            'Population:Q',
            title='Total Population',
            axis=alt.Axis(format=',.0f')
        ),
        color=alt.Color(
            'Region:N',
            scale=alt.Scale(scheme='category10')
        ),
        tooltip=[
            alt.Tooltip('Region:N'),
            alt.Tooltip('Population:Q', format=',.0f')
        ]
    ).properties(
        width="container",
        height=400,
        title=f"Regional Population Comparison ({selected_year})"
    ).interactive()
    
    return chart

def create_comparison_chart(county1, county2):
    """Create a chart comparing two counties"""
    if not county1 or not county2:
        return None
    
    # Get data for both counties
    county1_data = processed_data[processed_data['County'] == county1]
    county2_data = processed_data[processed_data['County'] == county2]
    
    try:
        # Create base chart for county1
        chart1 = alt.Chart(county1_data).mark_line(
            strokeWidth=3,
            color='#4CAF50'
        ).encode(
            x=alt.X('Year:Q', title='Year'),
            y=alt.Y('Population:Q',
                    title='Population',
                    axis=alt.Axis(format=',.0f')),
            color=alt.value('#4CAF50')
        ).properties(
            width="container",
            height=400
        )
        
        # Create chart for county2
        chart2 = alt.Chart(county2_data).mark_line(
            strokeWidth=3,
            color='#FF5252'
        ).encode(
            x=alt.X('Year:Q'),
            y=alt.Y('Population:Q'),
            color=alt.value('#FF5252')
        )
        
        # Combine charts
        chart = (chart1 + chart2).properties(
            title=f"Population Comparison: {county1} vs {county2}"
        ).configure_axis(
            grid=True
        )
        
        return chart
    except Exception as e:
        print(f"Error creating comparison chart: {str(e)}")
        traceback.print_exc()
        return None
    



def create_population_forecast(county_data, periods=5):
    """Create a simple time series forecast for population with proper time index"""
    try:
        # Convert Year to proper datetime index
        county_data = county_data.copy()
        county_data['Year'] = pd.to_datetime(county_data['Year'].astype(str) + '-01-01')
        
        # Prepare time series data
        ts_data = county_data.set_index('Year')['Population']
        
        # Make sure the index is sorted
        ts_data = ts_data.sort_index()
        
        # Create the model with proper frequency
        model = ExponentialSmoothing(
            ts_data,
            seasonal_periods=1,  # Annual data
            trend='add',
            seasonal=None,  # No seasonality for annual data
            freq='YS'  
        ).fit()
        
        # Generate future dates for forecast
        last_year = ts_data.index[-1].year
        future_years = pd.date_range(
            start=f"{last_year + 1}-01-01",
            periods=periods,
            freq='YS'  
        )
        
        # Make forecast
        forecast = model.forecast(periods)
        
        # Create forecast dictionary with years and values
        forecast_dict = {
            'years': [year.year for year in future_years],
            'values': forecast.tolist()
        }
        
        return forecast_dict
    except Exception as e:
        print(f"Error in population forecast: {str(e)}")
        return {'years': [], 'values': []}
    

# New function for cluster analysis
def perform_cluster_analysis(data, year):
    """Perform cluster analysis on counties based on multiple metrics"""
    try:
        # Filter data for selected year
        year_data = data[data['Year'] == year].copy()
        
        # Select features for clustering
        features = ['Population', 'Growth_Rate', 'Pct_of_State']
        X = year_data[features]
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform k-means clustering
        kmeans = KMeans(n_clusters=5, random_state=42)
        year_data['Cluster'] = kmeans.fit_predict(X_scaled)
        
        # Convert Cluster column to string for better visualization
        year_data['Cluster'] = year_data['Cluster'].astype(str)
        
        return year_data, kmeans
    except Exception as e:
        print(f"Error performing cluster analysis: {str(e)}")
        traceback.print_exc()
        return None, None

# New function for correlation analysis
def create_correlation_heatmap(data, year):
    """Create a correlation heatmap for different metrics"""
    # Filter data for selected year
    year_data = data[data['Year'] == year]
    
    # Select metrics for correlation
    metrics = ['Population', 'Growth_Rate', 'Pct_of_State', 'Relative_to_Mean']
    correlation_matrix = year_data[metrics].corr()
    
    # Create heatmap using Altair
    corr_data = correlation_matrix.reset_index().melt(
        id_vars=['index'],
        var_name='variable',
        value_name='correlation'
    )
    
    heatmap = alt.Chart(corr_data).mark_rect().encode(
        x='index:O',
        y='variable:O',
        color=alt.Color(
            'correlation:Q',
            scale=alt.Scale(scheme='blueorange', domain=[-1, 1])
        ),
        tooltip=[
            alt.Tooltip('index:O', title='Metric 1'),
            alt.Tooltip('variable:O', title='Metric 2'),
            alt.Tooltip('correlation:Q', title='Correlation', format='.2f')
        ]
    ).properties(
        width="container",
        height=400,
        title='Correlation Matrix'
    )
    
    return heatmap


def create_advanced_analysis_tab():
    with vuetify3.VContainer(fluid=True):
        with vuetify3.VRow():
            # Cluster Analysis
            with vuetify3.VCol(cols=6):
                with vuetify3.VCard(elevation=2):
                    with vuetify3.VCardTitle():
                        "County Clusters"
                    with vuetify3.VCardText():
                        vuetify3.VSwitch(
                            v_model=("cluster_analysis", False),
                            label="Show Cluster Analysis"
                        )
                        vega_view = vega.Figure(
                            style={"width": "100%", "height": "400px"}
                        )
                        ctrl.cluster_chart_update = vega_view.update
            
            # Correlation Analysis
            with vuetify3.VCol(cols=6):
                with vuetify3.VCard(elevation=2):
                    with vuetify3.VCardTitle():
                        "Correlation Analysis"
                    with vuetify3.VCardText():
                        vega_view = vega.Figure(
                            style={"width": "100%", "height": "400px"}
                        )
                        ctrl.correlation_chart_update = vega_view.update

        with vuetify3.VRow():
            # Population Forecast
            with vuetify3.VCol(cols=12):
                with vuetify3.VCard(elevation=2):
                    with vuetify3.VCardTitle():
                        "Population Forecast"
                    with vuetify3.VCardText():
                        vuetify3.VSwitch(
                            v_model=("show_predictions", False),
                            label="Show Population Predictions"
                        )
                        vega_view = vega.Figure(
                            style={"width": "100%", "height": "400px"}
                        )
                        ctrl.forecast_chart_update = vega_view.update

@state.change("cluster_analysis")
def handle_cluster_analysis(cluster_analysis, **kwargs):
    """Handle cluster analysis toggle"""
    if cluster_analysis and state.selected_county:
        try:
            # Perform clustering
            clustered_data, kmeans_model = perform_cluster_analysis(processed_data, state.selected_year)
            
            if clustered_data is not None and kmeans_model is not None:
                # Create visualization
                chart = alt.Chart(clustered_data).mark_circle(size=60).encode(
                    x=alt.X('Population:Q', 
                           scale=alt.Scale(type='log'),
                           title='Population (log scale)'),
                    y=alt.Y('Growth_Rate:Q', 
                           title='Growth Rate (%)'),
                    color=alt.Color('Cluster:N', 
                                  scale=alt.Scale(scheme='category10'),
                                  legend=alt.Legend(title='Cluster')),
                    tooltip=[
                        alt.Tooltip('County:N'),
                        alt.Tooltip('Population:Q', format=',.0f'),
                        alt.Tooltip('Growth_Rate:Q', format='.2f'),
                        alt.Tooltip('Cluster:N')
                    ]
                ).properties(
                    width="container",
                    height=400,
                    title='County Clusters based on Population and Growth'
                ).interactive()

                # Update visualization
                if hasattr(ctrl, 'cluster_chart_update'):
                    ctrl.cluster_chart_update(chart)

                # Get cluster description
                cluster_info = clustered_data[clustered_data['County'] == state.selected_county]
                if not cluster_info.empty:
                    cluster_id = cluster_info['Cluster'].iloc[0]
                    state.cluster_description = get_cluster_description(
                        cluster_id,
                        kmeans_model.cluster_centers_,
                        clustered_data
                    )
                
                # Store cluster results
                state.cluster_centers = kmeans_model.cluster_centers_.tolist()
                state.cluster_labels = clustered_data['Cluster'].tolist()
                
        except Exception as e:
            print(f"Error in cluster analysis: {str(e)}")
            traceback.print_exc()

@state.change("show_predictions")
def handle_predictions(show_predictions, **kwargs):
    """Handle toggling of population predictions"""
    if state.selected_county:
        try:
            if show_predictions:
                # Calculate forecast data when predictions are enabled
                county_data = processed_data[processed_data['County'] == state.selected_county]
                forecast = create_population_forecast(county_data)
                state.forecast_data = forecast
            
            # Update visualization with current state
            update_visualization(state.selected_county, state.chart_type)
            
        except Exception as e:
            print(f"Error handling predictions toggle: {str(e)}")
            traceback.print_exc()


def create_forecast_chart(county_name):
    """Create a chart with population forecast"""
    if not county_name:
        return None

    try:
        # Get historical data
        county_data = processed_data[processed_data['County'] == county_name].copy()
        
        if state.show_predictions:
            # Prepare historical data
            historical_df = pd.DataFrame({
                'Year': county_data['Year'],
                'Population': county_data['Population'],
                'Type': 'Historical'
            })
            
            # Prepare forecast data if predictions are enabled
            forecast_df = pd.DataFrame({
                'Year': state.forecast_data['years'],
                'Population': state.forecast_data['values'],
                'Type': 'Forecast'
            })
            
            # Combine data
            combined_df = pd.concat([historical_df, forecast_df])
            
            # Create chart using Altair
            base = alt.Chart(combined_df).encode(
                x=alt.X('Year:Q', title='Year')
            )
            
            # Historical line
            historical_line = base.mark_line(
                color='#4CAF50',
                strokeWidth=3
            ).transform_filter(
                alt.datum.Type == 'Historical'
            ).encode(
                y=alt.Y('Population:Q',
                        title='Population',
                        axis=alt.Axis(format=',.0f'))
            )
            
            # Forecast line
            forecast_line = base.mark_line(
                stroke='#FF9800',
                strokeWidth=3,
                strokeDash=[4, 4]
            ).transform_filter(
                alt.datum.Type == 'Forecast'
            ).encode(
                y='Population:Q'
            )
            
            # Add points
            points = base.mark_circle(size=60).encode(
                y='Population:Q',
                color=alt.Color('Type:N', 
                              scale=alt.Scale(domain=['Historical', 'Forecast'],
                                            range=['#4CAF50', '#FF9800'])),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Population:Q', title='Population', format=',.0f'),
                    alt.Tooltip('Type:N')
                ]
            )
            
            # Combine charts
            chart = (historical_line + forecast_line + points)
        else:
            # Create basic historical chart without predictions
            chart = alt.Chart(county_data).mark_line(
                point=True,
                color='#4CAF50',
                strokeWidth=3
            ).encode(
                x=alt.X('Year:Q', title='Year'),
                y=alt.Y('Population:Q',
                        title='Population',
                        axis=alt.Axis(format=',.0f'),
                        scale=alt.Scale(zero=False)),
                tooltip=[
                    alt.Tooltip('Year:Q', title='Year'),
                    alt.Tooltip('Population:Q', title='Population', format=',.0f')
                ]
            )

        # Add title and make interactive
        chart = chart.properties(
            width="container",
            height=560,
            title=f"Population {'Trend and Forecast' if state.show_predictions else 'Trend'} for {county_name}",
        ).interactive()
        
        return chart
    except Exception as e:
        print(f"Error creating forecast chart: {str(e)}")
        return None
    
def add_cluster_stats(clustered_data):
    """Calculate statistics for each cluster"""
    try:
        stats = clustered_data.groupby('Cluster').agg({
            'Population': ['mean', 'min', 'max'],
            'Growth_Rate': ['mean', 'min', 'max'],
            'Pct_of_State': ['mean']
        }).round(2)
        
        # Add number of counties in each cluster
        cluster_sizes = clustered_data['Cluster'].value_counts().to_dict()
        stats['size'] = stats.index.map(lambda x: cluster_sizes.get(x, 0))
        
        return stats
    except Exception as e:
        print(f"Error calculating cluster stats: {str(e)}")
        return None

def get_cluster_characteristics(cluster_centers):
    """Get characteristics of each cluster based on their centers"""
    try:
        characteristics = []
        for i in range(len(cluster_centers)):
            center = cluster_centers[i]
            # Population characteristic (index 0)
            if center[0] > 0.5:
                pop_char = "High Population"
            elif center[0] < -0.5:
                pop_char = "Low Population"
            else:
                pop_char = "Medium Population"
            
            # Growth characteristic (index 1)
            if center[1] > 0.5:
                growth_char = "High Growth"
            elif center[1] < -0.5:
                growth_char = "Low Growth"
            else:
                growth_char = "Stable Growth"
            
            characteristics.append(f"{pop_char}, {growth_char}")
        return characteristics
    except Exception as e:
        print(f"Error getting cluster characteristics: {str(e)}")
        return ["Unknown"] * 5  # Return 5 unknown characteristics

def get_cluster_description(cluster_id, cluster_centers, clustered_data):
    """Get detailed description of a cluster"""
    try:
        # Get cluster statistics
        stats = clustered_data[clustered_data['Cluster'] == str(cluster_id)].agg({
            'Population': ['mean', 'count'],
            'Growth_Rate': 'mean'
        })
        
        # Format description
        description = (
            f"Cluster {cluster_id}:\n"
            f"Average Population: {stats['Population']['mean']:,.0f}\n"
            f"Average Growth Rate: {stats['Growth_Rate']['mean']:.1f}%\n"
            f"Number of Counties: {int(stats['Population']['count'])}"
        )
        
        return description
    except Exception as e:
        print(f"Error getting cluster description: {str(e)}")
        return f"Cluster {cluster_id}: Information not available"

def create_cluster_visualization(clustered_data):
    """Create visualization of cluster analysis results"""
    try:
        chart = alt.Chart(clustered_data).mark_circle(size=60).encode(
            x=alt.X('Population:Q', 
                    scale=alt.Scale(type='log'),
                    title='Population (log scale)'),
            y=alt.Y('Growth_Rate:Q', title='Growth Rate (%)'),
            color=alt.Color('Cluster:N', 
                          scale=alt.Scale(scheme='category10'),
                          legend=alt.Legend(title='Cluster')),
            tooltip=[
                alt.Tooltip('County:N'),
                alt.Tooltip('Population:Q', format=',.0f'),
                alt.Tooltip('Growth_Rate:Q', format='.2f'),
                alt.Tooltip('Cluster:N')
            ]
        ).properties(
            width="container",
            height=400,
            title='County Clusters based on Population and Growth'
        ).interactive()
        
        return chart
    except Exception as e:
        print(f"Error creating cluster visualization: {str(e)}")
        return None

def create_3d_scatter(data, year):
    """Create 3D scatter plot data"""
    try:
        year_data = data[data['Year'] == year].copy()
        
        # Add region information
        year_data['Region'] = year_data['County'].apply(
            lambda x: next((r for r, counties in REGIONS.items() 
                          if x in counties), 'Other')
        )
        
        # Process data by region
        regions = year_data['Region'].unique()
        scatter_data = []
        
        for region in regions:
            region_data = year_data[year_data['Region'] == region]
            scatter_data.append({
                "type": "scatter3d",
                "mode": "markers",
                "name": region,
                "x": region_data['Population'].tolist(),
                "y": region_data['Growth_Rate'].tolist(),
                "z": region_data['Pct_of_State'].tolist(),
                "text": region_data['County'].tolist(),
                "marker": {
                    "size": 5,
                    "opacity": 0.7
                },
                "hovertemplate": (
                    "County: %{text}<br>" +
                    "Population: %{x:,.0f}<br>" +
                    "Growth Rate: %{y:.2f}%<br>" +
                    "State Population: %{z:.2f}%<br>" +
                    "<extra></extra>"
                )
            })
            
        layout = {
            "title": f"3D Population Analysis ({year})",
            "scene": {
                "xaxis": {"title": "Population", "type": "log"},
                "yaxis": {"title": "Growth Rate (%)"},
                "zaxis": {"title": "% of State Population"}
            },
            "margin": {"l": 0, "r": 0, "t": 30, "b": 0},
            "showlegend": True,
            "template": "plotly_dark" if state.dark_mode else "plotly_white"
        }
        
        return {
            "data": scatter_data,
            "layout": layout
        }
        
    except Exception as e:
        print(f"Error in create_3d_scatter: {str(e)}")
        traceback.print_exc()
        return None

def find_similar_counties(county_name, n=5):
    """Find similar counties based on multiple metrics"""
    try:
        # Get reference county data
        ref_county = processed_data[processed_data['County'] == county_name].iloc[-1]
        
        # Get latest year data for comparison
        latest_year = processed_data['Year'].max()
        year_data = processed_data[processed_data['Year'] == latest_year]
        
        # Define metrics for comparison
        metrics = ['Population', 'Growth_Rate', 'Pct_of_State']
        
        # Normalize metrics using StandardScaler
        scaler = StandardScaler()
        normalized_data = scaler.fit_transform(year_data[metrics])
        
        # Calculate distances between counties
        ref_point = normalized_data[year_data['County'] == county_name]
        distances = cdist(ref_point, normalized_data)[0]
        
        # Get similar counties (excluding the reference county)
        similar_indices = distances.argsort()[1:n+1]
        similar_counties = year_data.iloc[similar_indices]['County'].tolist()
        
        return similar_counties
    except Exception as e:
        print(f"Error finding similar counties: {str(e)}")
        return []

def enrich_county_data(county_name):
    """Enrich county data with additional metrics and insights"""
    try:
        # Get county data
        county_data = processed_data[processed_data['County'] == county_name]
        
        if county_data.empty:
            return None
            
        # Calculate basic metrics
        latest_data = county_data.iloc[-1]
        growth_rate = latest_data['Growth_Rate']
        population = latest_data['Population']
        
        # Calculate growth trends
        growth_trends = {
            'short_term': county_data['Growth_Rate'].tail(3).mean(),
            'long_term': county_data['Growth_Rate'].mean(),
            'volatility': county_data['Growth_Rate'].std()
        }
        
        # Calculate population momentum
        recent_years = county_data.tail(5)
        momentum = (recent_years['Growth_Rate'].mean() - 
                   county_data['Growth_Rate'].mean())
        
        # Calculate ranks
        latest_year = processed_data['Year'].max()
        year_data = processed_data[processed_data['Year'] == latest_year]
        
        population_rank = int(year_data['Population'].rank(ascending=False)[
            year_data['County'] == county_name].iloc[0])
        
        growth_rank = int(year_data['Growth_Rate'].rank(ascending=False)[
            year_data['County'] == county_name].iloc[0])
        
        # Calculate forecast confidence
        confidence_score = calculate_forecast_confidence(county_data)
        
        # Compile enriched data
        enriched_data = {
            'basic_metrics': {
                'population': population,
                'growth_rate': growth_rate,
                'population_rank': population_rank,
                'growth_rank': growth_rank
            },
            'growth_trends': growth_trends,
            'momentum': momentum,
            'forecast_confidence': confidence_score
        }
        
        return enriched_data
    except Exception as e:
        print(f"Error enriching county data: {str(e)}")
        return None

def calculate_forecast_confidence(county_data):
    """Calculate confidence score for population forecasts"""
    try:
        confidence_score = 0.0
        
        # Check data completeness
        if len(county_data) >= 5:
            confidence_score += 0.3
        
        # Check growth stability
        growth_std = county_data['Growth_Rate'].std()
        if growth_std < 1.0:
            confidence_score += 0.4
        elif growth_std < 2.0:
            confidence_score += 0.2
        
        # Check for outliers
        z_scores = stats.zscore(county_data['Growth_Rate'])
        if abs(z_scores).max() < 3:
            confidence_score += 0.3
        
        # Ensure score is between 0 and 1
        return min(max(confidence_score, 0.0), 1.0)
    except Exception as e:
        print(f"Error calculating forecast confidence: {str(e)}")
        return 0.0

def update_visualization(selected_county, selected_type=None):
    """Update both map and chart with enhanced visualizations"""
    if not selected_county:
        return

    try:
        
        num_cells = reader.GetOutput().GetNumberOfCells()
        base_color = (0.3, 0.3, 0.3, 1.0) if state.dark_mode else (0.9, 0.9, 0.9, 1.0)
        highlight_color = (1.0, 0.0, 0.0, 1.0)
        
        for i in range(num_cells):
            lut.SetTableValue(i, *base_color)

        if selected_county in county_cell_map:
            for idx in county_cell_map[selected_county]:
                lut.SetTableValue(idx, *highlight_color)

        lut.Modified()
        render_window.Render()
        ctrl.view_update()

        # Create chart based on visualization mode and type
        chart = None
        
        # Handle advanced analysis features
        if state.cluster_analysis:
            clustered_data, kmeans_model = perform_cluster_analysis(processed_data, state.selected_year)
            if clustered_data is not None:
                cluster_info = clustered_data[clustered_data['County'] == selected_county]
                if not cluster_info.empty:
                    state.advanced_metrics = {'cluster': int(cluster_info['Cluster'].iloc[0])}
                    if kmeans_model is not None:
                        description = get_cluster_description(
                            int(cluster_info['Cluster'].iloc[0]),
                            kmeans_model.cluster_centers_,
                            clustered_data
                        )
                        state.cluster_description = description
        
        # Create visualization based on mode
        if state.visualization_mode == "standard":
            if selected_type == "POPULATION TREND":
                # Always use create_forecast_chart, it will handle both prediction and non-prediction states
                chart = create_forecast_chart(selected_county)
            else:
                chart = create_chart(selected_county, selected_type)
        
        elif state.visualization_mode == "density":
            county_region = next((r for r, counties in REGIONS.items() 
                                if selected_county in counties), 'Other')
            filtered_density_data = density_data[density_data['Year'] == state.selected_year]
            chart = create_density_chart(filtered_density_data, county_region)
        
        elif state.visualization_mode == "scatter_matrix":
            latest_data = processed_data[processed_data['Year'] == state.selected_year].copy()
            latest_data['Region'] = latest_data['County'].apply(
                lambda x: next((r for r, counties in REGIONS.items() 
                              if x in counties), 'Other')
            )
            chart = create_scatter_matrix(latest_data)
        
        elif state.visualization_mode == "regional_pie":
            chart = create_pie_chart(processed_data, state.selected_year)
        
        elif state.visualization_mode == "regional_bar":
            chart = create_regional_bar_chart(processed_data, state.selected_year)
        
        elif state.visualization_mode == "heatmap":
            chart = create_heatmap(processed_data, state.selected_year)
        
        elif state.visualization_mode == "correlation":
            chart = create_correlation_heatmap(processed_data, state.selected_year)

        
        if chart:
            if state.dark_mode:
                try:
                    chart = chart.configure_view(
                        background='#1E1E1E'
                    ).configure_axis(
                        labelColor='white',
                        titleColor='white',
                        gridColor='#404040'
                    ).configure_legend(
                        labelColor='white',
                        titleColor='white'
                    ).configure_title(
                        color='white'
                    )
                except:
                    pass  # Some chart types might not support all configurations

            if hasattr(ctrl, 'chart_update'):
                ctrl.chart_update(chart)

        # Update similar counties and enriched data
        if selected_county:
            similar_counties = find_similar_counties(selected_county)
            state.similar_counties = similar_counties if similar_counties else []
            
            enriched_data = enrich_county_data(selected_county)
            if enriched_data:
                state.confidence_score = float(enriched_data.get('forecast_confidence', 0))

    except Exception as e:
        print(f"Error updating visualization: {str(e)}")
        traceback.print_exc()

def setup_visualization():
    """Initialize VTK visualization"""
    try:
        counties = sorted(population_data['County'].unique())
        state.counties = list(counties)

        reader.SetFileName(VTK_FILE)
        reader.Update()
        polydata = reader.GetOutput()

        county_array = polydata.GetCellData().GetAbstractArray("CountyNames")
        for i in range(county_array.GetNumberOfValues()):
            county_name = county_array.GetVariantValue(i).ToString().strip().rstrip('\r')
            if county_name not in county_cell_map:
                county_cell_map[county_name] = []
            county_cell_map[county_name].append(i)

        num_cells = polydata.GetNumberOfCells()
        scalars = vtk_lib.vtkIntArray()
        scalars.SetNumberOfComponents(1)
        scalars.SetNumberOfTuples(num_cells)
        for i in range(num_cells):
            scalars.SetValue(i, i)
        polydata.GetCellData().SetScalars(scalars)

        lut.SetNumberOfTableValues(num_cells)
        lut.Build()
        for i in range(num_cells):
            lut.SetTableValue(i, 0.9, 0.9, 0.9, 1.0)

        mapper = vtk_lib.vtkPolyDataMapper()
        mapper.SetInputConnection(reader.GetOutputPort())
        mapper.SetLookupTable(lut)
        mapper.SetScalarRange(0, num_cells - 1)
        mapper.ScalarVisibilityOn()

        actor.SetMapper(mapper)
        actor.GetProperty().SetLineWidth(1.0)
        actor.GetProperty().EdgeVisibilityOn()
        actor.GetProperty().SetEdgeColor(0.0, 0.0, 0.0)

        renderer.AddActor(actor)
        renderer.ResetCamera()

        return True

    except Exception as e:
        print(f"Error in setup: {str(e)}")
        traceback.print_exc()
        return False

@state.change("selected_county")
def handle_county_change(selected_county, **kwargs):
    if selected_county:
        details = get_county_details(selected_county)
        state.county_details = details
    update_visualization(selected_county, state.chart_type)
    if state.current_view == "trends":
        update_trends_view()
    elif state.current_view == "reports":
        generate_county_report()

@state.change("chart_type")
def handle_chart_change(chart_type, **kwargs):
    update_visualization(state.selected_county, chart_type)

@state.change("visualization_mode")
def handle_visualization_mode_change(visualization_mode, **kwargs):
    """Handle visualization mode changes"""
    if visualization_mode == "3d_scatter":
        ctrl.setup_3d_plot()
    elif state.selected_county:
        update_visualization(state.selected_county, state.chart_type)

@state.change("county1")
def handle_county1_change(county1, **kwargs):
    if county1 and state.county2:
        chart = create_comparison_chart(county1, state.county2)
        if chart and hasattr(ctrl, 'comparison_chart_update'):
            ctrl.comparison_chart_update(chart)

@state.change("county2")
def handle_county2_change(county2, **kwargs):
    if county2 and state.county1:
        chart = create_comparison_chart(state.county1, county2)
        if chart and hasattr(ctrl, 'comparison_chart_update'):
            ctrl.comparison_chart_update(chart)

@state.change("selected_year")
def handle_year_change(selected_year, **kwargs):
    if state.selected_county:
        update_visualization(state.selected_county, state.chart_type)
    if state.current_view == "regional":
        update_regional_view()
    elif state.current_view == "demographics":
        update_demographics_view()
    elif state.current_view == "trends":
        update_trends_view()
    elif state.current_view == "reports":
        generate_county_report()


@state.change("dark_mode")
def handle_theme_change(dark_mode, **kwargs):
    """Handle theme changes"""
    try:
        
        if dark_mode:
            renderer.SetBackground(0.1, 0.1, 0.1)
            for i in range(reader.GetOutput().GetNumberOfCells()):
                if i not in sum(county_cell_map.values(), []):
                    lut.SetTableValue(i, 0.3, 0.3, 0.3, 1.0)
        else:
            renderer.SetBackground(1.0, 1.0, 1.0)
            for i in range(reader.GetOutput().GetNumberOfCells()):
                if i not in sum(county_cell_map.values(), []):
                    lut.SetTableValue(i, 0.9, 0.9, 0.9, 1.0)
        
        lut.Modified()
        render_window.Render()
        ctrl.view_update()

        # Update visualization
        if state.visualization_mode == "3d_scatter":
            plot_data = create_3d_scatter(processed_data, state.selected_year)
            if plot_data:
                ctrl.execute(f"update3DPlot({json.dumps(plot_data)})")
        else:
            update_visualization(state.selected_county, state.chart_type)
            
    except Exception as e:
        print(f"Error updating theme: {str(e)}")
        traceback.print_exc()

state.regional_stats_text = ""
state.report_text = "Select a county and explore different views to generate reports."
state.report_generated = False
state.report_summary_text = "Click Generate Report to populate this section."
state.report_stats_text = "Computed county statistics will appear here."
state.report_insights_text = "Narrative insights will appear here."
state.report_chart_refs_text = "Chart references will appear here."
state.report_txt_payload = ""
state.report_filename = "county_report.txt"


def _format_int(value):
    try:
        return f"{int(round(float(value))):,}"
    except Exception:
        return "N/A"


def _format_pct(value, digits=2):
    try:
        return f"{float(value):.{digits}f}%"
    except Exception:
        return "N/A"


def _build_county_report_sections(county_name, year):
    """Build report sections from existing county/year metrics."""
    year_data = processed_data[processed_data["Year"] == year].copy()
    county_series = processed_data[processed_data["County"] == county_name].copy().sort_values("Year")
    county_year = year_data[year_data["County"] == county_name]
    if county_year.empty:
        return None

    current = county_year.iloc[0]
    region = next((r for r, counties in REGIONS.items() if county_name in counties), "Other")
    region_df = year_data.copy()
    region_df["Region"] = region_df["County"].apply(
        lambda x: next((r for r, counties in REGIONS.items() if x in counties), "Other")
    )
    region_stats = region_df[region_df["Region"] == region]

    regional_avg_pop = region_stats["Population"].mean() if not region_stats.empty else np.nan
    regional_avg_growth = region_stats["Growth_Rate"].mean() if not region_stats.empty else np.nan
    state_total = year_data["Population"].sum()
    state_rank = int(current["Rank"]) if pd.notna(current["Rank"]) else None
    rank_start = county_series.iloc[0]["Rank"] if not county_series.empty else np.nan
    rank_end = county_series.iloc[-1]["Rank"] if not county_series.empty else np.nan
    rank_delta = int(rank_start - rank_end) if pd.notna(rank_start) and pd.notna(rank_end) else None

    quick_summary = (
        f"County: {county_name}\n"
        f"Year: {year}\n"
        f"Region: {region}\n"
        f"Population: {_format_int(current['Population'])}\n"
        f"Growth Rate: {_format_pct(current['Growth_Rate'], 1)}"
    )

    computed_stats = (
        f"State Rank ({year}): {state_rank if state_rank is not None else 'N/A'}\n"
        f"Share of State Population: {_format_pct((current['Population'] / state_total) * 100, 2) if state_total else 'N/A'}\n"
        f"Average Growth (2010-2019): {_format_pct(county_series['Growth_Rate'].mean(), 2)}\n"
        f"Regional Avg Population: {_format_int(regional_avg_pop)}\n"
        f"Regional Avg Growth: {_format_pct(regional_avg_growth, 2)}\n"
        f"Population Range (2010-2019): {_format_int(county_series['Population'].min())} to {_format_int(county_series['Population'].max())}\n"
        f"Rank Change (2010 -> {year}): {rank_delta if rank_delta is not None else 'N/A'}"
    )

    insights = []
    if pd.notna(current["Growth_Rate"]):
        if current["Growth_Rate"] >= 2.0:
            insights.append("Growth momentum is strong based on current-year trend.")
        elif current["Growth_Rate"] <= 0:
            insights.append("Growth is flat/negative and should be monitored.")
        else:
            insights.append("Growth is moderate and stable.")
    if pd.notna(regional_avg_growth) and pd.notna(current["Growth_Rate"]):
        if current["Growth_Rate"] > regional_avg_growth:
            insights.append("County growth is above regional average this year.")
        else:
            insights.append("County growth is below regional average this year.")
    if rank_delta is not None:
        insights.append(
            "Population rank improved over time." if rank_delta > 0
            else "Population rank declined over time." if rank_delta < 0
            else "Population rank remained stable over time."
        )
    narrative = "\n".join([f"- {line}" for line in insights]) if insights else "- No insights available."

    chart_refs = (
        f"- Population Trend - {county_name}\n"
        f"- Growth Rate - {county_name}\n"
        f"- State Population Share - {county_name}\n"
        f"- Population Rank - {county_name}\n"
        f"- Population Forecast - {county_name}\n"
        f"- Regional Population Distribution ({year})\n"
        f"- Regional Population Comparison ({year})\n"
        f"- Population vs Growth Rate Distribution ({year})"
    )

    return {
        "summary": quick_summary,
        "stats": computed_stats,
        "insights": narrative,
        "chart_refs": chart_refs,
    }


def generate_county_report():
    try:
        county = state.selected_county
        year = state.selected_year
        if not county:
            state.report_generated = False
            state.report_text = "Select a county to generate a report."
            return

        sections = _build_county_report_sections(county, year)
        if not sections:
            state.report_generated = False
            state.report_text = "Unable to build report for this county/year."
            return

        state.report_summary_text = sections["summary"]
        state.report_stats_text = sections["stats"]
        state.report_insights_text = sections["insights"]
        state.report_chart_refs_text = sections["chart_refs"]
        state.report_generated = True
        state.report_filename = f"{county.replace(' ', '_')}_{year}_report.txt"

        txt_report = (
            "County Analytics Report\n"
            "========================\n\n"
            "Quick Summary\n"
            "-------------\n"
            f"{state.report_summary_text}\n\n"
            "Computed Stats\n"
            "--------------\n"
            f"{state.report_stats_text}\n\n"
            "Narrative Insights\n"
            "------------------\n"
            f"{state.report_insights_text}\n\n"
            "Chart References\n"
            "----------------\n"
            f"{state.report_chart_refs_text}\n"
        )
        state.report_text = txt_report
        state.report_txt_payload = base64.b64encode(txt_report.encode("utf-8")).decode("ascii")
    except Exception as e:
        state.report_generated = False
        state.report_text = f"Report generation failed: {e}"
        traceback.print_exc()


ctrl.generate_report = generate_county_report
# Prime report data so cards can render immediately for current county/year.
generate_county_report()

def update_regional_view():
    """Populate the Regional Analysis view charts"""
    try:
        year = state.selected_year
        # Pie chart
        pie = create_pie_chart(processed_data, year)
        if pie and hasattr(ctrl, 'regional_pie_update'):
            ctrl.regional_pie_update(pie)

        # Bar chart
        bar = create_regional_bar_chart(processed_data, year)
        if bar and hasattr(ctrl, 'regional_bar_update'):
            ctrl.regional_bar_update(bar)

        # Density chart
        filtered = density_data[density_data['Year'] == year] if not density_data.empty else density_data
        if not filtered.empty:
            density_chart = create_density_chart(filtered)
            if density_chart and hasattr(ctrl, 'regional_density_update'):
                ctrl.regional_density_update(density_chart)

        # Regional stats table
        year_data = processed_data[processed_data['Year'] == year].copy()
        year_data['Region'] = year_data['County'].apply(
            lambda x: next((r for r, cs in REGIONS.items() if x in cs), 'Other')
        )
        stats_df = year_data.groupby('Region').agg(
            Total_Population=('Population', 'sum'),
            Avg_Population=('Population', 'mean'),
            Counties=('County', 'count'),
            Avg_Growth=('Growth_Rate', 'mean'),
        ).round(1).sort_values('Total_Population', ascending=False)

        lines = [f"{'Region':<14} {'Total Pop':>14} {'Avg Pop':>14} {'Counties':>10} {'Avg Growth':>12}"]
        lines.append("-" * 68)
        for region, r in stats_df.iterrows():
            lines.append(
                f"{region:<14} {int(r['Total_Population']):>14,} {int(r['Avg_Population']):>14,}"
                f" {int(r['Counties']):>10} {r['Avg_Growth']:>11.1f}%"
            )
        state.regional_stats_text = "\n".join(lines)
    except Exception as e:
        print(f"Error updating regional view: {e}")
        traceback.print_exc()


def update_trends_view():
    """Populate the Population Trends view charts"""
    try:
        county = state.selected_county
        if not county:
            return

        county_data = processed_data[processed_data['County'] == county]

        # Population trend line
        pop_chart = alt.Chart(county_data).mark_line(
            point=True, color='#4CAF50', strokeWidth=3
        ).encode(
            x=alt.X('Year:Q', title='Year'),
            y=alt.Y('Population:Q', title='Population',
                     axis=alt.Axis(format=',.0f'), scale=alt.Scale(zero=False)),
            tooltip=[alt.Tooltip('Year:Q'), alt.Tooltip('Population:Q', format=',.0f')]
        ).properties(width="container", height=520,
                     title=f"Population Trend - {county}").interactive()
        if hasattr(ctrl, 'trends_pop_update'):
            ctrl.trends_pop_update(pop_chart)

        # Growth rate bar
        growth_chart = alt.Chart(county_data).mark_bar().encode(
            x=alt.X('Year:Q', title='Year'),
            y=alt.Y('Growth_Rate:Q', title='Growth Rate (%)'),
            color=alt.condition(alt.datum.Growth_Rate > 0,
                                alt.value('#4CAF50'), alt.value('#FF5252')),
            tooltip=[alt.Tooltip('Year:Q'), alt.Tooltip('Growth_Rate:Q', format='.2f')]
        ).properties(width="container", height=520,
                     title=f"Growth Rate - {county}").interactive()
        if hasattr(ctrl, 'trends_growth_update'):
            ctrl.trends_growth_update(growth_chart)

        # State % area
        pct_chart = alt.Chart(county_data).mark_area(
            color='#FF9800', opacity=0.6, line=True
        ).encode(
            x=alt.X('Year:Q', title='Year'),
            y=alt.Y('Pct_of_State:Q', title='% of State Population',
                     axis=alt.Axis(format='.3f')),
            tooltip=[alt.Tooltip('Year:Q'), alt.Tooltip('Pct_of_State:Q', format='.3f')]
        ).properties(width="container", height=520,
                     title=f"State Population Share - {county}").interactive()
        if hasattr(ctrl, 'trends_pct_update'):
            ctrl.trends_pct_update(pct_chart)

        # Rank line
        rank_chart = alt.Chart(county_data).mark_line(
            point=True, color='#9C27B0', strokeWidth=3
        ).encode(
            x=alt.X('Year:Q', title='Year'),
            y=alt.Y('Rank:Q', title='Rank', scale=alt.Scale(reverse=True)),
            tooltip=[alt.Tooltip('Year:Q'), alt.Tooltip('Rank:Q', format='.0f'),
                     alt.Tooltip('Population:Q', format=',.0f')]
        ).properties(width="container", height=520,
                     title=f"Population Rank - {county}").interactive()
        if hasattr(ctrl, 'trends_rank_update'):
            ctrl.trends_rank_update(rank_chart)

        # Forecast
        forecast_chart = create_forecast_chart(county)
        if forecast_chart and hasattr(ctrl, 'trends_forecast_update'):
            ctrl.trends_forecast_update(forecast_chart)

    except Exception as e:
        print(f"Error updating trends view: {e}")
        traceback.print_exc()


def update_demographics_view():
    """Populate the Demographics view charts"""
    try:
        year = state.selected_year

        # Heatmap
        heatmap = create_heatmap(processed_data, year)
        if heatmap and hasattr(ctrl, 'demo_heatmap_update'):
            ctrl.demo_heatmap_update(heatmap)

        # Correlation
        corr = create_correlation_heatmap(processed_data, year)
        if corr and hasattr(ctrl, 'demo_corr_update'):
            ctrl.demo_corr_update(corr)

        # Scatter matrix
        latest = processed_data[processed_data['Year'] == year].copy()
        latest['Region'] = latest['County'].apply(
            lambda x: next((r for r, cs in REGIONS.items() if x in cs), 'Other')
        )
        scatter = create_scatter_matrix(latest)
        if scatter and hasattr(ctrl, 'demo_scatter_update'):
            ctrl.demo_scatter_update(scatter)

        # Cluster analysis
        clustered, kmeans = perform_cluster_analysis(processed_data, year)
        if clustered is not None:
            cluster_chart = create_cluster_visualization(clustered)
            if cluster_chart and hasattr(ctrl, 'demo_cluster_update'):
                ctrl.demo_cluster_update(cluster_chart)

        # Top / bottom counties
        year_data = processed_data[processed_data['Year'] == year].copy()
        top10 = year_data.nlargest(10, 'Population').copy()
        top10['Category'] = 'Top 10'
        bot10 = year_data.nsmallest(10, 'Population').copy()
        bot10['Category'] = 'Bottom 10'
        combined = pd.concat([top10, bot10])
        topbot_chart = alt.Chart(combined).mark_bar().encode(
            x=alt.X('Population:Q', title='Population', axis=alt.Axis(format=',.0f')),
            y=alt.Y('County:N', sort='-x', title='County'),
            color=alt.Color('Category:N',
                            scale=alt.Scale(domain=['Top 10', 'Bottom 10'],
                                            range=['#4CAF50', '#FF5252'])),
            tooltip=[alt.Tooltip('County:N'), alt.Tooltip('Population:Q', format=',.0f'),
                     alt.Tooltip('Category:N')]
        ).properties(width="container", height=520,
                     title=f"Top & Bottom 10 Counties by Population ({year})").interactive()
        if hasattr(ctrl, 'demo_topbot_update'):
            ctrl.demo_topbot_update(topbot_chart)

    except Exception as e:
        print(f"Error updating demographics view: {e}")
        traceback.print_exc()


@state.change("current_view")
def handle_view_change(current_view, **kwargs):
    """Handle view changes"""
    if current_view == "regional":
        update_regional_view()
    elif current_view == "trends":
        update_trends_view()
    elif current_view == "demographics":
        update_demographics_view()
    elif current_view == "reports":
        generate_county_report()

# UI Layout - Single merged header (layout provides one app bar)
with SinglePageWithDrawerLayout(
    server, show_drawer=True, width=260,
    vuetify_config={"theme": {"defaultTheme": "light"}}
) as layout:
    layout.title.set_text("Texas Counties Population Analysis")
    
    # Add controls to layout's toolbar (replaces duplicate app bar)
    with layout.toolbar:
        vuetify3.VSpacer()
        vuetify3.VDivider(vertical=True, classes="mx-2")
        # Visualization mode select (matches County selector style)
        vuetify3.VSelect(
            v_model=("visualization_mode", "standard"),
            items=(
                "viz_modes",
                ["standard", "density", "scatter_matrix", "regional_pie", "regional_bar", "heatmap", "correlation"],
            ),
            label="View",
            hide_details=True,
            density="compact",
            variant="outlined",
            style="max-width: 180px;",
            classes="mx-2"
        )
        vuetify3.VSelect(
            v_model=("selected_county", state.selected_county),
            items=("counties", county_list),
            label="County",
            hide_details=True,
            density="compact",
            variant="outlined",
            style="max-width: 220px;",
            classes="mx-2"
        )
        with vuetify3.VBtn(icon=True, variant="text", size="small", click="dark_mode = !dark_mode"):
            vuetify3.VIcon("{{ dark_mode ? 'mdi-weather-sunny' : 'mdi-weather-night' }}", size="small")
        with vuetify3.VBtn(icon=True, variant="text", size="small", click="show_comparison = !show_comparison"):
            vuetify3.VIcon("mdi-compare", size="small")

    # Navigation Drawer (layout provides drawer; add content)
    with layout.drawer:
        # User Profile Section
        with vuetify3.VListItem(prepend_avatar="/api/placeholder/64/64"):
            with vuetify3.VListItemTitle():
                "Texas Analytics"
            with vuetify3.VListItemSubtitle():
                "Population Dashboard"
        
        vuetify3.VDivider()
        
        # Navigation Menu
        with vuetify3.VList(nav=True, density="comfortable"):
            # Dashboard
            with vuetify3.VListItem(
                value="dashboard",
                v_model=("current_view", "dashboard"),
                prepend_icon="mdi-view-dashboard",
                title="Dashboard",
                click="current_view = 'dashboard'"
            ):
                pass

            # Regional Analysis
            with vuetify3.VListItem(
                value="regional",
                prepend_icon="mdi-map-marker-radius",
                title="Regional Analysis",
                click="current_view = 'regional'"
            ):
                pass

            # Population Trends
            with vuetify3.VListItem(
                value="trends",
                prepend_icon="mdi-trending-up",
                title="Population Trends",
                click="current_view = 'trends'"
            ):
                pass

            # Demographics
            with vuetify3.VListItem(
                value="demographics",
                prepend_icon="mdi-account-group",
                title="Demographics",
                click="current_view = 'demographics'"
            ):
                pass

            # Reports
            with vuetify3.VListItem(
                value="reports",
                prepend_icon="mdi-file-chart",
                title="Reports",
                click="current_view = 'reports'"
            ):
                pass

            vuetify3.VDivider(classes="my-2")

            # Settings
            with vuetify3.VListItem(
                value="settings",
                prepend_icon="mdi-cog",
                title="Settings",
                click="current_view = 'settings'"
            ):
                pass

            # Help
            with vuetify3.VListItem(
                value="help",
                prepend_icon="mdi-help-circle",
                title="Help & Documentation",
                click="current_view = 'help'"
            ):
                pass

    # Main Content
    with layout.content:
        # Global CSS: card hover effects and transitions
        html.Style("""
            .v-card {
                transition: transform 0.2s ease, box-shadow 0.2s ease;
            }
            .v-card:hover {
                transform: translateY(-2px);
                box-shadow: 0 4px 12px rgba(0,0,0,0.15) !important;
            }
            .tc-view-shell {
                max-width: 1240px;
                margin: 0 auto;
            }
            .tc-chart-card {
                border: 1px solid #e2e8f0 !important;
                box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08) !important;
                background: #ffffff !important;
            }
            .tc-chart-title {
                font-size: 1rem !important;
                font-weight: 600 !important;
                color: #1e293b !important;
                border-bottom: 1px solid #e2e8f0;
                min-height: 52px;
            }
            .tc-chart-frame {
                min-height: 420px;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 12px;
            }
            .tc-chart-frame > div,
            .tc-chart-frame .vega-embed,
            .tc-chart-frame canvas,
            .tc-chart-frame svg {
                width: 100% !important;
                max-width: 100% !important;
                margin: 0 auto !important;
            }
            .tc-report-pre {
                white-space: pre-wrap;
                font-size: 14px;
                line-height: 1.55;
            }
            .tc-report-card {
                height: 100%;
                display: flex;
                flex-direction: column;
            }
            .tc-report-card .v-card-text {
                flex: 1 1 auto;
                padding: 16px !important;
                background: #ffffff;
            }
            .tc-report-head {
                font-size: 0.95rem !important;
                font-weight: 600 !important;
                color: #1e293b !important;
                border-bottom: 1px solid #e2e8f0;
                min-height: 48px;
            }
            .tc-report-status {
                border: 1px solid #e2e8f0;
                border-radius: 12px;
            }
            .tc-settings-card {
                height: 100%;
            }
            .tc-settings-card .v-card-text {
                flex: 1 1 auto;
            }
            .tc-settings-actions {
                align-items: flex-start;
            }
            .tc-settings-actions .v-btn {
                align-self: flex-start;
                width: auto;
                min-width: 200px;
                max-width: 100%;
            }
            .tc-settings-about-row {
                border-bottom: 1px solid #e2e8f0;
                padding: 12px 0;
            }
            .tc-settings-about-row:last-child {
                border-bottom: none;
            }
            .tc-settings-hint {
                font-size: 0.8125rem;
                line-height: 1.45;
                color: #64748b;
            }
        """)
        # Dashboard View
        with vuetify3.VContainer(
            fluid=True,
            classes="fill-height pa-0",
            v_show="current_view === 'dashboard'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 pa-md-6"):
                # Year Slider
                with vuetify3.VRow(classes="mb-4 mt-4", align="center", justify="space-between"):
                    with vuetify3.VCol(cols=12):
                        vuetify3.VSlider(
                            v_model=("selected_year", 2019),
                            min=2010,
                            max=2019,
                            step=1,
                            thumb_label=True,
                            label="Select Year",
                            hide_details=True
                        )
                
                with vuetify3.VRow(classes="mb-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", classes="overflow-hidden mt-4"):
                            with vuetify3.VCardTitle():
                                "Advanced Analysis"
                            with vuetify3.VCardText():
                                with vuetify3.VRow(align="center", classes="gy-4"):
                                    # Analysis Options
                                    with vuetify3.VCol(cols=4):
                                        vuetify3.VSwitch(
                                            v_model=("cluster_analysis", False),
                                            label="Enable Cluster Analysis",
                                            hide_details=True
                                        )
                                    with vuetify3.VCol(cols=4):
                                        vuetify3.VSwitch(
                                            v_model=("show_predictions", False),
                                            label="Show Population Predictions",
                                            hide_details=True
                                        )
                                
                                # Cluster Analysis Visualization (single consolidated block)
                                with vuetify3.VExpandTransition():
                                    with vuetify3.VRow(v_show="cluster_analysis", classes="mt-4"):
                                        with vuetify3.VCol(cols=12):
                                            with vuetify3.VCard(outlined=True, elevation=1):
                                                with vuetify3.VCardTitle():
                                                    "Cluster Analysis Results"
                                                with vuetify3.VCardText():
                                                    with vuetify3.VRow(classes="gy-4"):
                                                        with vuetify3.VCol(cols=12):
                                                            html.Pre("{{ cluster_description }}")
                                                        with vuetify3.VCol(cols=12):
                                                            vega_view = vega.Figure(
                                                                style={
                                                                    "width": "100%",
                                                                    "height": "400px",
                                                                }
                                                            )
                                                            ctrl.cluster_chart_update = vega_view.update
                                
                                # Similar Counties Section
                                with vuetify3.VRow(classes="mt-4"):
                                    with vuetify3.VCol(cols=12):
                                        with vuetify3.VCard(outlined=True, elevation=1):
                                            with vuetify3.VCardTitle():
                                                "Similar Counties"
                                            with vuetify3.VCardText():
                                                "{{ similar_counties ? similar_counties.join(', ') : 'Select a county to see similar regions' }}"
                                
                                # Forecast Confidence
                                with vuetify3.VRow(classes="mt-4"):
                                    with vuetify3.VCol(cols=12):
                                        with vuetify3.VCard(outlined=True, elevation=1):
                                            with vuetify3.VCardTitle():
                                                "Forecast Confidence"
                                            with vuetify3.VCardText():
                                                vuetify3.VProgressLinear(
                                                    v_model=("confidence_score", 0),
                                                    color="primary",
                                                    height="25"
                                                )
                                                "{{ confidence_score ? (confidence_score * 100).toFixed(1) + '%' : 'N/A' }}"
                
                # County Details Section
                vuetify3.VDivider(classes="mb-4")
                with vuetify3.VRow(classes="mb-6"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", classes="overflow-hidden mb-4"):
                            with vuetify3.VCardTitle(classes="text-h5"):
                                "County Details ({{ selected_year }})"
                            with vuetify3.VCardText():
                                with vuetify3.VRow(align="center", classes="mb-2"):
                                    # County Name
                                    with vuetify3.VCol(cols=12, md=3):
                                        with vuetify3.VRow(align="center"):
                                            with vuetify3.VCol(cols="auto"):
                                                vuetify3.VIcon(
                                                    children=["mdi-map-marker"],
                                                    color="primary",
                                                    size="large"
                                                )
                                            with vuetify3.VCol():
                                                vuetify3.VLabel(
                                                    "County: {{ county_details?.name || 'Select a county' }}"
                                                )
                                    # Population
                                    with vuetify3.VCol(cols=12, md=3):
                                        with vuetify3.VRow(align="center"):
                                            with vuetify3.VCol(cols="auto"):
                                                vuetify3.VIcon(
                                                    children=["mdi-account-group"],
                                                    color="primary",
                                                    size="large"
                                                )
                                            with vuetify3.VCol():
                                                vuetify3.VLabel(
                                                    "Population: {{ county_details?.current_population || 'N/A' }}"
                                                )
                                    # Region
                                    with vuetify3.VCol(cols=12, md=3):
                                        with vuetify3.VRow(align="center"):
                                            with vuetify3.VCol(cols="auto"):
                                                vuetify3.VIcon(
                                                    children=["mdi-compass"],
                                                    color="primary",
                                                    size="large"
                                                )
                                            with vuetify3.VCol():
                                                vuetify3.VLabel(
                                                    "Region: {{ county_details?.region || 'N/A' }}"
                                                )
                                    # Growth Rate
                                    with vuetify3.VCol(cols=12, md=3):
                                        with vuetify3.VRow(align="center"):
                                            with vuetify3.VCol(cols="auto"):
                                                vuetify3.VIcon(
                                                    children=["mdi-trending-up"],
                                                    color="primary",
                                                    size="large"
                                                )
                                            with vuetify3.VCol():
                                                vuetify3.VLabel(
                                                    "Growth Rate: {{ county_details?.growth_rate || 'N/A' }}"
                                                )
                                # Divider
                                with vuetify3.VRow(classes="mt-4"):
                                    with vuetify3.VCol(cols=12):
                                        vuetify3.VDivider()
                                # Wiki Summary
                                with vuetify3.VRow(classes="mt-4"):
                                    with vuetify3.VCol(cols=12):
                                        vuetify3.VLabel(
                                            "{{ county_details?.wiki_summary || 'Select a county to see details' }}",
                                            class_="text-body-2 pa-2"
                                        )
                
                # Map and Charts Section
                vuetify3.VDivider(classes="mb-4")
                with vuetify3.VRow(classes="ga-4"):
                    # Map
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", classes="overflow-hidden"):
                            with vuetify3.VCardTitle():
                                "Texas Counties Map"
                            with vuetify3.VCardText(classes="pa-0"):
                                view = vtk.VtkLocalView(
                                    render_window,
                                    style="width: 100%; height: 600px; display: block;",
                                    click="click_event = JSON.stringify($event)"
                                )
                                ctrl.view_update = view.update
                                ctrl.view_reset_camera = view.reset_camera
                    
                    # Charts
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", classes="overflow-hidden d-flex flex-column", style={"min-height": "600px"}):
                            with vuetify3.VCardTitle():
                                "Population Analysis"
                                
                            # Regular charts view
                            with vuetify3.VRow(v_show="visualization_mode !== '3d_scatter'"):
                                with vuetify3.VCol(cols=12):
                                    with vuetify3.VTabs(
                                        v_model=("chart_type", "POPULATION TREND"),
                                        background_color="primary",
                                        dark=True,
                                        show_arrows=True,
                                    ):
                                        vuetify3.VTab(value="POPULATION TREND", children=["Population"])
                                        vuetify3.VTab(value="GROWTH RATE", children=["Growth"])
                                        vuetify3.VTab(value="STATE POPULATION %", children=["State %"])
                                        vuetify3.VTab(value="POPULATION RANK", children=["Rank"])
                                        vuetify3.VTab(value="STATE MEAN", children=["State Mean"])
                                    
                                    with vuetify3.VCardText(classes="pa-4"):
                                        vega_view = vega.Figure(
                                            style={
                                                "width": "100%",
                                                "height": "600px",
                                            }
                                        )
                                        ctrl.chart_update = vega_view.update

                            

        # ── Regional Analysis View ──
        with vuetify3.VContainer(
            fluid=True,
            classes="fill-height pa-4 pa-md-6",
            v_show="current_view === 'regional'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 tc-view-shell"):
                with vuetify3.VRow(classes="mb-4"):
                    with vuetify3.VCol(cols=12):
                        vuetify3.VSlider(
                            v_model=("selected_year", 2019),
                            min=2010, max=2019, step=1,
                            thumb_label=True,
                            label="Select Year",
                            hide_details=True
                        )
                with vuetify3.VRow():
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Regional Population Distribution"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                regional_pie_view = vega.Figure(
                                    style={"width": "100%", "height": "500px"}
                                )
                                ctrl.regional_pie_update = regional_pie_view.update
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Regional Population Comparison"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                regional_bar_view = vega.Figure(
                                    style={"width": "100%", "height": "500px"}
                                )
                                ctrl.regional_bar_update = regional_bar_view.update
                with vuetify3.VRow(classes="mt-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Population Density by Region"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                regional_density_view = vega.Figure(
                                    style={"width": "100%", "height": "450px"}
                                )
                                ctrl.regional_density_update = regional_density_view.update
                with vuetify3.VRow(classes="mt-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg"):
                            with vuetify3.VCardTitle():
                                "Regional Statistics"
                            with vuetify3.VCardText():
                                html.Pre(
                                    "{{ regional_stats_text }}",
                                    style="font-size: 14px; white-space: pre-wrap;"
                                )

        # ── Population Trends View ──
        with vuetify3.VContainer(
            fluid=True,
            classes="fill-height pa-4 pa-md-6",
            v_show="current_view === 'trends'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 tc-view-shell"):
                with vuetify3.VRow(classes="mb-4"):
                    with vuetify3.VCol(cols=12, md=4):
                        vuetify3.VSelect(
                            v_model=("selected_county", state.selected_county),
                            items=("counties", county_list),
                            label="County",
                            hide_details=True,
                            density="compact",
                            variant="outlined",
                        )
                with vuetify3.VRow():
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Population Trend (2010-2019)"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                trends_pop_view = vega.Figure(
                                    style={"width": "100%", "height": "400px"}
                                )
                                ctrl.trends_pop_update = trends_pop_view.update
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Growth Rate Over Time"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                trends_growth_view = vega.Figure(
                                    style={"width": "100%", "height": "400px"}
                                )
                                ctrl.trends_growth_update = trends_growth_view.update
                with vuetify3.VRow(classes="mt-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "State Population Share"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                trends_pct_view = vega.Figure(
                                    style={"width": "100%", "height": "400px"}
                                )
                                ctrl.trends_pct_update = trends_pct_view.update
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Population Rank History"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                trends_rank_view = vega.Figure(
                                    style={"width": "100%", "height": "400px"}
                                )
                                ctrl.trends_rank_update = trends_rank_view.update
                with vuetify3.VRow(classes="mt-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Population Forecast"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                trends_forecast_view = vega.Figure(
                                    style={"width": "100%", "height": "400px"}
                                )
                                ctrl.trends_forecast_update = trends_forecast_view.update

        # ── Demographics View ──
        with vuetify3.VContainer(
            fluid=True,
            classes="fill-height pa-4 pa-md-6",
            v_show="current_view === 'demographics'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 tc-view-shell"):
                with vuetify3.VRow(classes="mb-4"):
                    with vuetify3.VCol(cols=12):
                        vuetify3.VSlider(
                            v_model=("selected_year", 2019),
                            min=2010, max=2019, step=1,
                            thumb_label=True,
                            label="Select Year",
                            hide_details=True
                        )
                with vuetify3.VRow():
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Population vs Growth Rate"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                demo_heatmap_view = vega.Figure(
                                    style={"width": "100%", "height": "450px"}
                                )
                                ctrl.demo_heatmap_update = demo_heatmap_view.update
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Correlation Heatmap"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                demo_corr_view = vega.Figure(
                                    style={"width": "100%", "height": "450px"}
                                )
                                ctrl.demo_corr_update = demo_corr_view.update
                with vuetify3.VRow(classes="mt-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Scatter Matrix"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                demo_scatter_view = vega.Figure(
                                    style={"width": "100%", "height": "500px"}
                                )
                                ctrl.demo_scatter_update = demo_scatter_view.update
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "County Clusters"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                demo_cluster_view = vega.Figure(
                                    style={"width": "100%", "height": "500px"}
                                )
                                ctrl.demo_cluster_update = demo_cluster_view.update
                with vuetify3.VRow(classes="mt-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Top / Bottom Counties"
                            with vuetify3.VCardText(class_="tc-chart-frame"):
                                demo_topbot_view = vega.Figure(
                                    style={"width": "100%", "height": "400px"}
                                )
                                ctrl.demo_topbot_update = demo_topbot_view.update

        # ── Reports View ──
        with vuetify3.VContainer(
            fluid=True,
            classes="pa-4 pa-md-6",
            v_show="current_view === 'reports'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 tc-view-shell"):
                with vuetify3.VCard(classes="overflow-hidden tc-chart-card", elevation=2, rounded="lg"):
                    with vuetify3.VCardTitle(class_="tc-chart-title d-flex align-center flex-wrap ga-2"):
                        "County Reports"
                        vuetify3.VSpacer()
                        vuetify3.VChip(
                            size="small",
                            color="primary",
                            variant="flat",
                            children=["{{ selected_county || 'No county' }} · {{ selected_year }}"],
                        )
                    with vuetify3.VCardText(class_="pa-4 pa-md-6"):
                        with vuetify3.VRow(classes="mb-3", align="center", justify="space-between", no_gutters=False):
                            with vuetify3.VCol(cols=12, md=6):
                                vuetify3.VBtn(
                                    text="Generate Report",
                                    prepend_icon="mdi-file-document-edit-outline",
                                    color="primary",
                                    variant="flat",
                                    click=ctrl.generate_report,
                                )
                            with vuetify3.VCol(cols=12, md=6):
                                with vuetify3.VRow(classes="justify-end", no_gutters=True):
                                    vuetify3.VBtn(
                                        text="Download .txt",
                                        prepend_icon="mdi-download",
                                        color="secondary",
                                        variant="outlined",
                                        v_show="report_generated",
                                        click=(
                                            "report_txt_payload && window && window.document && (function(){"
                                            "const d=window.document;"
                                            "const a=d.createElement('a');"
                                            "a.href='data:text/plain;charset=utf-8;base64,'+report_txt_payload;"
                                            "a.download=report_filename||'county_report.txt';"
                                            "d.body.appendChild(a);a.click();a.remove();"
                                            "})()"
                                        ),
                                    )
                                    vuetify3.VBtn(
                                        text="Download .txt",
                                        prepend_icon="mdi-download",
                                        color="secondary",
                                        variant="outlined",
                                        disabled=True,
                                        v_show="!report_generated",
                                    )

                        # Status hint
                        with vuetify3.VSheet(
                            class_="pa-4 mt-2 mb-4 tc-report-status",
                            elevation=0,
                            rounded="lg",
                            color="#f8fafc",
                        ):
                            vuetify3.VLabel(
                                "{{ report_generated ? 'Report generated successfully.' : report_text }}",
                                class_="text-body-2",
                            )

                        # Always render cards; show fallback text until generated
                        with vuetify3.VRow(classes="gy-4"):
                            with vuetify3.VCol(cols=12, md=6):
                                with vuetify3.VCard(class_="tc-chart-card tc-report-card", elevation=0, rounded="lg"):
                                    with vuetify3.VCardTitle(class_="tc-report-head"):
                                        "Quick Summary"
                                    with vuetify3.VCardText(class_="tc-report-pre"):
                                        html.Pre("{{ report_summary_text }}")
                            with vuetify3.VCol(cols=12, md=6):
                                with vuetify3.VCard(class_="tc-chart-card tc-report-card", elevation=0, rounded="lg"):
                                    with vuetify3.VCardTitle(class_="tc-report-head"):
                                        "Computed Stats"
                                    with vuetify3.VCardText(class_="tc-report-pre"):
                                        html.Pre("{{ report_stats_text }}")
                            with vuetify3.VCol(cols=12, md=6):
                                with vuetify3.VCard(class_="tc-chart-card tc-report-card", elevation=0, rounded="lg"):
                                    with vuetify3.VCardTitle(class_="tc-report-head"):
                                        "Narrative Insights"
                                    with vuetify3.VCardText(class_="tc-report-pre"):
                                        html.Pre("{{ report_insights_text }}")
                            with vuetify3.VCol(cols=12, md=6):
                                with vuetify3.VCard(class_="tc-chart-card tc-report-card", elevation=0, rounded="lg"):
                                    with vuetify3.VCardTitle(class_="tc-report-head"):
                                        "Chart References"
                                    with vuetify3.VCardText(class_="tc-report-pre"):
                                        html.Pre("{{ report_chart_refs_text }}")

        # ── Settings View ──
        _settings_trame_port = os.environ.get("TRAME_PORT", "7654").strip()
        with vuetify3.VContainer(
            fluid=True,
            classes="pa-4 pa-md-6",
            v_show="current_view === 'settings'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 tc-view-shell"):
                with vuetify3.VRow(classes="ga-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCardTitle(class_="text-h6 mb-2 px-0"):
                            "Settings"
                        html.P(
                            "Tune defaults, analysis options, and quick actions for the Texas population dashboard.",
                            class_="text-body-2 text-medium-emphasis mb-4",
                        )

                # Row 1: compact trio — appearance, analysis, actions (less vertical scroll on md+)
                with vuetify3.VRow(classes="ga-4", align="stretch"):
                    with vuetify3.VCol(cols=12, md=4):
                        with vuetify3.VCard(
                            elevation=2,
                            rounded="lg",
                            class_="tc-chart-card tc-settings-card d-flex flex-column",
                        ):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Appearance"
                            with vuetify3.VCardText():
                                vuetify3.VSwitch(
                                    v_model=("dark_mode", False),
                                    label="Dark Mode",
                                    color="primary",
                                    inset=True,
                                    hide_details=True,
                                )
                                html.P(
                                    "Darker theme for the whole app. You can also toggle from the toolbar.",
                                    class_="tc-settings-hint mt-3 mb-0",
                                )

                    with vuetify3.VCol(cols=12, md=4):
                        with vuetify3.VCard(
                            elevation=2,
                            rounded="lg",
                            class_="tc-chart-card tc-settings-card d-flex flex-column",
                        ):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Analysis"
                            with vuetify3.VCardText():
                                vuetify3.VSwitch(
                                    v_model=("cluster_analysis", False),
                                    label="County clusters",
                                    color="primary",
                                    hide_details=True,
                                    density="comfortable",
                                    class_="mb-1",
                                )
                                html.P(
                                    "Updates cluster view on the Dashboard (Advanced Analysis) for the current year.",
                                    class_="tc-settings-hint mb-4",
                                )
                                vuetify3.VSwitch(
                                    v_model=("show_predictions", False),
                                    label="Population predictions",
                                    color="primary",
                                    hide_details=True,
                                    density="comfortable",
                                    class_="mb-1",
                                )
                                html.P(
                                    "Adds forecast overlays on the main chart when supported.",
                                    class_="tc-settings-hint mb-0",
                                )

                    with vuetify3.VCol(cols=12, md=4):
                        with vuetify3.VCard(
                            elevation=2,
                            rounded="lg",
                            class_="tc-chart-card tc-settings-card d-flex flex-column",
                        ):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Quick actions"
                            with vuetify3.VCardText():
                                with html.Div(classes="d-flex flex-column ga-2 tc-settings-actions"):
                                    vuetify3.VBtn(
                                        text="Reset map camera",
                                        variant="outlined",
                                        prepend_icon="mdi-axis-arrow",
                                        click=ctrl.view_reset_camera,
                                    )
                                    vuetify3.VBtn(
                                        text="Regenerate report",
                                        variant="outlined",
                                        prepend_icon="mdi-file-document-outline",
                                        click=ctrl.generate_report,
                                    )
                                    vuetify3.VBtn(
                                        text="County comparison",
                                        variant="outlined",
                                        prepend_icon="mdi-compare",
                                        click="show_comparison = true",
                                    )
                                html.P(
                                    "Open Reports to read or export the generated .txt file.",
                                    class_="tc-settings-hint mt-4 mb-0",
                                )

                # Row 2: defaults — year full width; selects in a 3-col grid (clearer labels than stacked full width)
                with vuetify3.VRow(classes="ga-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(
                            elevation=2,
                            rounded="lg",
                            class_="tc-chart-card",
                        ):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Default selections"
                            with vuetify3.VCardText():
                                vuetify3.VSlider(
                                    v_model=("selected_year", 2019),
                                    min=2010,
                                    max=2019,
                                    step=1,
                                    thumb_label=True,
                                    label="Year (2010–2019)",
                                    hide_details=True,
                                    class_="mb-6",
                                )
                                with vuetify3.VRow(classes="ga-4"):
                                    with vuetify3.VCol(cols=12, md=4):
                                        vuetify3.VSelect(
                                            v_model=("selected_county", state.selected_county),
                                            items=("counties", county_list),
                                            label="County",
                                            hide_details=True,
                                            density="comfortable",
                                            variant="outlined",
                                        )
                                    with vuetify3.VCol(cols=12, md=4):
                                        vuetify3.VSelect(
                                            v_model=("visualization_mode", "standard"),
                                            items=(
                                                "viz_modes",
                                                [
                                                    "standard",
                                                    "density",
                                                    "scatter_matrix",
                                                    "regional_pie",
                                                    "regional_bar",
                                                    "heatmap",
                                                    "correlation",
                                                ],
                                            ),
                                            label="Map / view mode",
                                            hide_details=True,
                                            density="comfortable",
                                            variant="outlined",
                                        )
                                    with vuetify3.VCol(cols=12, md=4):
                                        vuetify3.VSelect(
                                            v_model=("chart_type", "POPULATION TREND"),
                                            items=("chart_type_items", CHART_TYPE_ITEMS),
                                            label="Dashboard chart type",
                                            hide_details=True,
                                            density="comfortable",
                                            variant="outlined",
                                        )

                # Row 3: system info as labeled rows + copy paths
                with vuetify3.VRow(classes="ga-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(
                            elevation=2,
                            rounded="lg",
                            class_="tc-chart-card",
                        ):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "System & data"
                            with vuetify3.VCardText(class_="pa-4 pt-2"):
                                with vuetify3.VRow(
                                    classes="tc-settings-about-row align-center ma-0",
                                    no_gutters=True,
                                ):
                                    with vuetify3.VCol(cols=12, sm=4, md=3):
                                        html.Div(
                                            "Population CSV",
                                            class_="text-caption font-weight-medium text-medium-emphasis text-uppercase",
                                        )
                                    with vuetify3.VCol(cols=12, sm=7, md=8):
                                        html.Div(
                                            CSV_FILE,
                                            class_="text-body-2 text-monospace text-break",
                                            style="word-break: break-all;",
                                        )
                                    # Copy helper removed to keep client JS simple; copy path manually if needed.

                                with vuetify3.VRow(
                                    classes="tc-settings-about-row align-center ma-0",
                                    no_gutters=True,
                                ):
                                    with vuetify3.VCol(cols=12, sm=4, md=3):
                                        html.Div(
                                            "County geometry (VTK)",
                                            class_="text-caption font-weight-medium text-medium-emphasis text-uppercase",
                                        )
                                    with vuetify3.VCol(cols=12, sm=7, md=8):
                                        html.Div(
                                            VTK_FILE,
                                            class_="text-body-2 text-monospace text-break",
                                            style="word-break: break-all;",
                                        )
                                    # Copy helper removed to keep client JS simple; copy path manually if needed.

                                with vuetify3.VRow(
                                    classes="tc-settings-about-row align-center ma-0",
                                    no_gutters=True,
                                ):
                                    with vuetify3.VCol(cols=12, sm=4, md=3):
                                        html.Div(
                                            "Coverage",
                                            class_="text-caption font-weight-medium text-medium-emphasis text-uppercase",
                                        )
                                    with vuetify3.VCol(cols=12, sm=8, md=9):
                                        html.Div(
                                            f"Years 2010–2019 · {len(county_list)} counties",
                                            class_="text-body-2",
                                        )

                                with vuetify3.VRow(
                                    classes="tc-settings-about-row align-center ma-0",
                                    no_gutters=True,
                                ):
                                    with vuetify3.VCol(cols=12, sm=4, md=3):
                                        html.Div(
                                            "Server port",
                                            class_="text-caption font-weight-medium text-medium-emphasis text-uppercase",
                                        )
                                    with vuetify3.VCol(cols=12, sm=8, md=9):
                                        html.Div(
                                            (
                                                f"TRAME_PORT base: {_settings_trame_port}. "
                                                "If that port is busy, the app may use the next free port."
                                            ),
                                            class_="text-body-2",
                                        )

        # ── Help View ──
        with vuetify3.VContainer(
            fluid=True,
            classes="fill-height pa-4 pa-md-6",
            v_show="current_view === 'help'"
        ):
            with vuetify3.VContainer(fluid=True, classes="pa-4 tc-view-shell"):
                # Intro card
                with vuetify3.VRow(classes="mb-4"):
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Help & Documentation"
                            with vuetify3.VCardText():
                                html.P(
                                    "This dashboard lets you explore Texas county population trends, regions, and detailed reports.",
                                    class_="text-body-2 mb-2",
                                )
                                html.P(
                                    "Use the left sidebar to switch views, and the toolbar at the top to change the map view and county.",
                                    class_="text-body-2 mb-4",
                                )
                                with vuetify3.VRow(classes="ga-2", justify="start"):
                                    with vuetify3.VCol(cols=12, sm=6, md=3):
                                        vuetify3.VBtn(
                                            text="Open Dashboard",
                                            color="primary",
                                            variant="flat",
                                            block=True,
                                            click="current_view = 'dashboard'",
                                        )
                                    with vuetify3.VCol(cols=12, sm=6, md=3):
                                        vuetify3.VBtn(
                                            text="Open Reports",
                                            color="secondary",
                                            variant="outlined",
                                            block=True,
                                            click="current_view = 'reports'",
                                        )

                # Quick tour panels
                with vuetify3.VRow():
                    with vuetify3.VCol(cols=12):
                        with vuetify3.VCard(elevation=2, rounded="lg", class_="tc-chart-card"):
                            with vuetify3.VCardTitle(class_="tc-chart-title"):
                                "Quick tour"
                            with vuetify3.VCardText():
                                with vuetify3.VExpansionPanels(mandatory=False):
                                    # Getting started
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Getting started"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "1. Pick a county from the toolbar in the top-right.",
                                                    "2. Use the View dropdown to switch between map and advanced analysis modes.",
                                                    "3. Move the year slider on Dashboard or Regional Analysis to focus on a specific year.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Dashboard",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'dashboard'",
                                            )

                                    # Dashboard
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Dashboard"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "Shows the 3D map and main charts for the selected county.",
                                                    "Use the tabs above the chart (Population, Growth, State %, Rank, State Mean) to switch metrics.",
                                                    "Toggle advanced analysis on the Dashboard card to see clusters and forecasts when available.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Dashboard",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'dashboard'",
                                            )

                                    # Regional Analysis
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Regional analysis"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "Compares populations across Texas regions for a selected year.",
                                                    "Use the year slider at the top of the view to see how regional totals change over time.",
                                                    "Scroll down for density maps and a text summary of regional statistics.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Regional analysis",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'regional'",
                                            )

                                    # Population Trends
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Population trends"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "Shows how a single county has changed from 2010–2019.",
                                                    "The top chart tracks total population; the bottom chart shows growth rate over time.",
                                                    "Change the county using the selector at the top of the view to compare histories.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Population trends",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'trends'",
                                            )

                                    # Demographics
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Demographics"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "Provides breakdowns and summary statistics for the selected county.",
                                                    "Use this view when you need a quick numeric snapshot instead of charts.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Demographics",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'demographics'",
                                            )

                                    # Reports & exports
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Reports & exports"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "Generates a narrative county report based on the currently selected county and year.",
                                                    "Use the Generate Report button at the top of the Reports view to refresh the sections.",
                                                    "When a report is ready, use the Download .txt button to export it for sharing.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Reports",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'reports'",
                                            )

                                    # Settings
                                    with vuetify3.VExpansionPanel():
                                        with vuetify3.VExpansionPanelTitle():
                                            "Settings"
                                        with vuetify3.VExpansionPanelText():
                                            html.Ul(
                                                [
                                                    "Change appearance (dark mode), default county/year, and analysis toggles.",
                                                    "Use Quick actions to reset the 3D map camera or regenerate a county report.",
                                                    "The System & data section lists where the CSV and VTK inputs are loaded from.",
                                                ],
                                                class_="mb-3",
                                            )
                                            vuetify3.VBtn(
                                                text="Go to Settings",
                                                variant="text",
                                                color="primary",
                                                size="small",
                                                click="current_view = 'settings'",
                                            )

        # Comparison Dialog
        with vuetify3.VDialog(
            v_model=("show_comparison", False),
            max_width=1000
        ):
            with vuetify3.VCard(rounded="lg"):
                with vuetify3.VCardTitle():
                    "County Comparison"
                    vuetify3.VSpacer()
                    with vuetify3.VBtn(icon=True, click="show_comparison = false"):
                        vuetify3.VIcon(children=["mdi-close"])
                
                with vuetify3.VCardText():
                    with vuetify3.VRow():
                        with vuetify3.VCol(cols=6):
                            vuetify3.VSelect(
                                v_model=("county1", None),
                                items=("counties", county_list),
                                label="Select First County"
                            )
                        with vuetify3.VCol(cols=6):
                            vuetify3.VSelect(
                                v_model=("county2", None),
                                items=("counties", county_list),
                                label="Select Second County"
                            )
                    
                    with vuetify3.VRow():
                        with vuetify3.VCol(cols=12):
                            vega_view = vega.Figure(
                                style={
                                    "width": "100%",
                                    "height": "400px",
                                }
                            )
                            ctrl.comparison_chart_update = vega_view.update



# Start the server
if __name__ == "__main__":
    if not setup_visualization():
        print("Failed to initialize visualization")
    else:
        # Honor TRAME_PORT if set, and fall back if occupied (Windows 10048)
        raw = os.environ.get("TRAME_PORT", "7654").strip()
        try:
            base_port = int(raw)
        except ValueError:
            base_port = 7654

        last_err = None
        for port in range(base_port, min(base_port + 10, 65536)):
            try:
                print(f"App running at: http://localhost:{port}/")
                server.start(port=port)
                break
            except OSError as err:
                last_err = err
                # 10048 on Windows: address in use
                if getattr(err, "errno", None) not in (10048,):
                    raise
                print(f"Port {port} already in use, trying next...")
        else:
            if last_err:
                raise last_err