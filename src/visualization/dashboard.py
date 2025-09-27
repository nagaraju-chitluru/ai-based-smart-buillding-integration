"""
Interactive dashboard for smart building AI system.
"""

import dash
from dash import dcc, html, Input, Output, callback
import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any
import logging

logger = logging.getLogger(__name__)


class SmartBuildingDashboard:
    """Interactive dashboard for monitoring smart building systems."""
    
    def __init__(self, data: Optional[pd.DataFrame] = None):
        self.app = dash.Dash(__name__)
        self.data = data
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Set up the dashboard layout."""
        self.app.layout = html.Div([
            html.H1("Smart Building AI System Dashboard", 
                   style={'textAlign': 'center', 'marginBottom': 30}),
            
            # Control panel
            html.Div([
                html.Div([
                    html.Label("Select System:"),
                    dcc.Dropdown(
                        id='system-selector',
                        options=[
                            {'label': 'Occupancy Monitoring', 'value': 'occupancy'},
                            {'label': 'Energy Optimization', 'value': 'energy'},
                            {'label': 'Security Monitoring', 'value': 'security'},
                            {'label': 'Integrated System', 'value': 'integrated'}
                        ],
                        value='integrated'
                    )
                ], style={'width': '30%', 'display': 'inline-block'}),
                
                html.Div([
                    html.Label("Time Range:"),
                    dcc.DatePickerRange(
                        id='date-picker',
                        start_date='2024-01-01',
                        end_date='2024-01-31'
                    )
                ], style={'width': '30%', 'display': 'inline-block', 'marginLeft': '5%'}),
                
                html.Div([
                    html.Label("Update Frequency:"),
                    dcc.Dropdown(
                        id='update-frequency',
                        options=[
                            {'label': 'Real-time', 'value': 1000},
                            {'label': '5 seconds', 'value': 5000},
                            {'label': '30 seconds', 'value': 30000},
                            {'label': '1 minute', 'value': 60000}
                        ],
                        value=5000
                    )
                ], style={'width': '30%', 'display': 'inline-block', 'marginLeft': '5%'})
            ], style={'marginBottom': 30}),
            
            # Main content area
            html.Div(id='main-content'),
            
            # Auto-refresh component
            dcc.Interval(
                id='interval-component',
                interval=5000,  # Update every 5 seconds
                n_intervals=0
            )
        ])
    
    def setup_callbacks(self):
        """Set up dashboard callbacks."""
        
        @self.app.callback(
            Output('main-content', 'children'),
            [Input('system-selector', 'value'),
             Input('date-picker', 'start_date'),
             Input('date-picker', 'end_date'),
             Input('interval-component', 'n_intervals')]
        )
        def update_main_content(system, start_date, end_date, n_intervals):
            """Update main content based on selected system."""
            if system == 'occupancy':
                return self.create_occupancy_dashboard()
            elif system == 'energy':
                return self.create_energy_dashboard()
            elif system == 'security':
                return self.create_security_dashboard()
            else:
                return self.create_integrated_dashboard()
        
        @self.app.callback(
            Output('interval-component', 'interval'),
            [Input('update-frequency', 'value')]
        )
        def update_interval(frequency):
            """Update refresh interval."""
            return frequency
    
    def create_occupancy_dashboard(self) -> html.Div:
        """Create occupancy monitoring dashboard."""
        return html.Div([
            # Key metrics
            html.Div([
                html.Div([
                    html.H3("Current Occupancy", style={'textAlign': 'center'}),
                    html.H2("0", id='current-occupancy', style={'textAlign': 'center', 'color': 'green'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("Prediction Accuracy", style={'textAlign': 'center'}),
                    html.H2("85%", id='occupancy-accuracy', style={'textAlign': 'center', 'color': 'blue'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("False Positive Rate", style={'textAlign': 'center'}),
                    html.H2("12%", id='false-positive-rate', style={'textAlign': 'center', 'color': 'orange'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("System Status", style={'textAlign': 'center'}),
                    html.H2("ACTIVE", id='occupancy-status', style={'textAlign': 'center', 'color': 'green'})
                ], className='metric-card')
            ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': 30}),
            
            # Charts
            html.Div([
                html.Div([
                    dcc.Graph(id='occupancy-timeline')
                ], style={'width': '50%', 'display': 'inline-block'}),
                
                html.Div([
                    dcc.Graph(id='power-consumption-chart')
                ], style={'width': '50%', 'display': 'inline-block'})
            ]),
            
            html.Div([
                html.Div([
                    dcc.Graph(id='occupancy-heatmap')
                ], style={'width': '100%'})
            ])
        ])
    
    def create_energy_dashboard(self) -> html.Div:
        """Create energy optimization dashboard."""
        return html.Div([
            # Key metrics
            html.Div([
                html.Div([
                    html.H3("Current Energy", style={'textAlign': 'center'}),
                    html.H2("125 kWh", id='current-energy', style={'textAlign': 'center', 'color': 'blue'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("Energy Savings", style={'textAlign': 'center'}),
                    html.H2("18%", id='energy-savings', style={'textAlign': 'center', 'color': 'green'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("Comfort Score", style={'textAlign': 'center'}),
                    html.H2("92%", id='comfort-score', style={'textAlign': 'center', 'color': 'green'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("HVAC Status", style={'textAlign': 'center'}),
                    html.H2("AUTO", id='hvac-status', style={'textAlign': 'center', 'color': 'blue'})
                ], className='metric-card')
            ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': 30}),
            
            # Charts
            html.Div([
                html.Div([
                    dcc.Graph(id='energy-consumption-chart')
                ], style={'width': '50%', 'display': 'inline-block'}),
                
                html.Div([
                    dcc.Graph(id='temperature-chart')
                ], style={'width': '50%', 'display': 'inline-block'})
            ]),
            
            html.Div([
                html.Div([
                    dcc.Graph(id='energy-efficiency-chart')
                ], style={'width': '100%'})
            ])
        ])
    
    def create_security_dashboard(self) -> html.Div:
        """Create security monitoring dashboard."""
        return html.Div([
            # Key metrics
            html.Div([
                html.Div([
                    html.H3("Threat Level", style={'textAlign': 'center'}),
                    html.H2("LOW", id='threat-level', style={'textAlign': 'center', 'color': 'green'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("Threats Detected", style={'textAlign': 'center'}),
                    html.H2("3", id='threats-detected', style={'textAlign': 'center', 'color': 'orange'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("False Alarms", style={'textAlign': 'center'}),
                    html.H2("1", id='false-alarms', style={'textAlign': 'center', 'color': 'blue'})
                ], className='metric-card'),
                
                html.Div([
                    html.H3("System Status", style={'textAlign': 'center'}),
                    html.H2("SECURE", id='security-status', style={'textAlign': 'center', 'color': 'green'})
                ], className='metric-card')
            ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': 30}),
            
            # Charts
            html.Div([
                html.Div([
                    dcc.Graph(id='security-events-chart')
                ], style={'width': '50%', 'display': 'inline-block'}),
                
                html.Div([
                    dcc.Graph(id='access-control-chart')
                ], style={'width': '50%', 'display': 'inline-block'})
            ]),
            
            html.Div([
                html.Div([
                    dcc.Graph(id='security-timeline')
                ], style={'width': '100%'})
            ])
        ])
    
    def create_integrated_dashboard(self) -> html.Div:
        """Create integrated system dashboard."""
        return html.Div([
            # System overview
            html.Div([
                html.H2("System Overview", style={'textAlign': 'center', 'marginBottom': 20}),
                html.Div([
                    html.Div([
                        html.H3("Overall Status", style={'textAlign': 'center'}),
                        html.H2("OPTIMIZED", id='overall-status', style={'textAlign': 'center', 'color': 'green'})
                    ], className='metric-card'),
                    
                    html.Div([
                        html.H3("Integration Score", style={'textAlign': 'center'}),
                        html.H2("87%", id='integration-score', style={'textAlign': 'center', 'color': 'blue'})
                    ], className='metric-card'),
                    
                    html.Div([
                        html.H3("Total Savings", style={'textAlign': 'center'}),
                        html.H2("22%", id='total-savings', style={'textAlign': 'center', 'color': 'green'})
                    ], className='metric-card'),
                    
                    html.Div([
                        html.H3("System Efficiency", style={'textAlign': 'center'}),
                        html.H2("94%", id='system-efficiency', style={'textAlign': 'center', 'color': 'green'})
                    ], className='metric-card')
                ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': 30})
            ]),
            
            # Sub-system status
            html.Div([
                html.H2("Sub-System Status", style={'textAlign': 'center', 'marginBottom': 20}),
                html.Div([
                    html.Div([
                        html.H4("Occupancy Monitoring", style={'textAlign': 'center'}),
                        html.P("Status: ACTIVE", style={'textAlign': 'center', 'color': 'green'}),
                        html.P("Accuracy: 85%", style={'textAlign': 'center'}),
                        html.P("Last Update: 2 min ago", style={'textAlign': 'center'})
                    ], className='subsystem-card'),
                    
                    html.Div([
                        html.H4("Energy Optimization", style={'textAlign': 'center'}),
                        html.P("Status: ACTIVE", style={'textAlign': 'center', 'color': 'green'}),
                        html.P("Savings: 18%", style={'textAlign': 'center'}),
                        html.P("Last Update: 1 min ago", style={'textAlign': 'center'})
                    ], className='subsystem-card'),
                    
                    html.Div([
                        html.H4("Security Monitoring", style={'textAlign': 'center'}),
                        html.P("Status: ACTIVE", style={'textAlign': 'center', 'color': 'green'}),
                        html.P("Threat Level: LOW", style={'textAlign': 'center'}),
                        html.P("Last Update: 30 sec ago", style={'textAlign': 'center'})
                    ], className='subsystem-card')
                ], style={'display': 'flex', 'justifyContent': 'space-around', 'marginBottom': 30})
            ]),
            
            # Integrated charts
            html.Div([
                html.Div([
                    dcc.Graph(id='integrated-timeline')
                ], style={'width': '100%', 'marginBottom': 20}),
                
                html.Div([
                    html.Div([
                        dcc.Graph(id='system-correlation-chart')
                    ], style={'width': '50%', 'display': 'inline-block'}),
                    
                    html.Div([
                        dcc.Graph(id='performance-metrics-chart')
                    ], style={'width': '50%', 'display': 'inline-block'})
                ])
            ])
        ])
    
    def run(self, host='127.0.0.1', port=8050, debug=True):
        """Run the dashboard."""
        logger.info(f"Starting dashboard on {host}:{port}")
        self.app.run(host=host, port=port, debug=debug)


# CSS styles for the dashboard
external_stylesheets = [
    {
        'href': 'https://codepen.io/chriddyp/pen/bWLwgP.css',
        'rel': 'stylesheet'
    }
]

# Add custom CSS
custom_css = """
.metric-card {
    background-color: #f8f9fa;
    border: 1px solid #dee2e6;
    border-radius: 8px;
    padding: 20px;
    margin: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.subsystem-card {
    background-color: #ffffff;
    border: 1px solid #dee2e6;
    border-radius: 8px;
    padding: 20px;
    margin: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    min-height: 150px;
}

.dashboard-container {
    max-width: 1200px;
    margin: 0 auto;
    padding: 20px;
}
"""

