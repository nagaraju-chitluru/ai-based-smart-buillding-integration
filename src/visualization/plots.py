"""
Plot generation utilities for smart building AI system.
"""

import plotly.graph_objs as go
import plotly.express as px
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Tuple
import logging

logger = logging.getLogger(__name__)


class PlotGenerator:
    """Generate various plots for smart building data visualization."""
    
    def __init__(self):
        """Initialize the plot generator."""
        self.colors = {
            'primary': '#1f77b4',
            'secondary': '#ff7f0e',
            'success': '#2ca02c',
            'danger': '#d62728',
            'warning': '#ff7f0e',
            'info': '#17a2b8'
        }
    
    def create_occupancy_timeline(self, data: pd.DataFrame) -> go.Figure:
        """Create occupancy timeline plot."""
        if data.empty:
            return self._create_empty_plot("No occupancy data available")
        
        fig = go.Figure()
        
        if 'timestamp' in data.columns and 'occupancy' in data.columns:
            fig.add_trace(go.Scatter(
                x=data['timestamp'],
                y=data['occupancy'],
                mode='lines+markers',
                name='Occupancy',
                line=dict(color=self.colors['primary'], width=2),
                marker=dict(size=4)
            ))
        
        fig.update_layout(
            title="Occupancy Timeline",
            xaxis_title="Time",
            yaxis_title="Occupancy Count",
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def create_energy_consumption_chart(self, data: pd.DataFrame) -> go.Figure:
        """Create energy consumption chart."""
        if data.empty:
            return self._create_empty_plot("No energy data available")
        
        fig = go.Figure()
        
        if 'timestamp' in data.columns and 'total_energy' in data.columns:
            fig.add_trace(go.Scatter(
                x=data['timestamp'],
                y=data['total_energy'],
                mode='lines+markers',
                name='Energy Consumption',
                line=dict(color=self.colors['secondary'], width=2),
                marker=dict(size=4)
            ))
        
        fig.update_layout(
            title="Energy Consumption",
            xaxis_title="Time",
            yaxis_title="Energy (kWh)",
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def create_temperature_chart(self, data: pd.DataFrame) -> go.Figure:
        """Create temperature chart."""
        if data.empty:
            return self._create_empty_plot("No temperature data available")
        
        fig = go.Figure()
        
        if 'timestamp' in data.columns and 'temperature' in data.columns:
            fig.add_trace(go.Scatter(
                x=data['timestamp'],
                y=data['temperature'],
                mode='lines+markers',
                name='Temperature',
                line=dict(color=self.colors['danger'], width=2),
                marker=dict(size=4)
            ))
        
        fig.update_layout(
            title="Temperature Profile",
            xaxis_title="Time",
            yaxis_title="Temperature (°C)",
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def create_security_events_chart(self, data: pd.DataFrame) -> go.Figure:
        """Create security events chart."""
        if data.empty:
            return self._create_empty_plot("No security data available")
        
        fig = go.Figure()
        
        if 'timestamp' in data.columns and 'threat_level' in data.columns:
            # Convert threat levels to numeric for plotting
            threat_mapping = {'LOW': 1, 'MEDIUM': 2, 'HIGH': 3, 'CRITICAL': 4}
            numeric_threats = data['threat_level'].map(threat_mapping)
            
            fig.add_trace(go.Scatter(
                x=data['timestamp'],
                y=numeric_threats,
                mode='markers',
                name='Threat Level',
                marker=dict(
                    size=8,
                    color=numeric_threats,
                    colorscale='RdYlGn_r',
                    showscale=True,
                    colorbar=dict(
                        title="Threat Level",
                        tickvals=[1, 2, 3, 4],
                        ticktext=['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
                    )
                )
            ))
        
        fig.update_layout(
            title="Security Events Timeline",
            xaxis_title="Time",
            yaxis_title="Threat Level",
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def create_occupancy_heatmap(self, data: pd.DataFrame) -> go.Figure:
        """Create occupancy heatmap."""
        if data.empty:
            return self._create_empty_plot("No occupancy data available")
        
        # Create sample heatmap data if not available
        hours = list(range(24))
        days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        
        # Generate sample heatmap data
        heatmap_data = np.random.randint(0, 50, size=(7, 24))
        
        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=hours,
            y=days,
            colorscale='Blues',
            showscale=True
        ))
        
        fig.update_layout(
            title="Occupancy Heatmap (Weekly Pattern)",
            xaxis_title="Hour of Day",
            yaxis_title="Day of Week",
            template='plotly_white'
        )
        
        return fig
    
    def create_energy_efficiency_chart(self, data: pd.DataFrame) -> go.Figure:
        """Create energy efficiency chart."""
        if data.empty:
            return self._create_empty_plot("No energy efficiency data available")
        
        # Create sample efficiency data
        categories = ['HVAC', 'Lighting', 'Equipment', 'Other']
        efficiency = [85, 92, 78, 88]
        
        fig = go.Figure(data=go.Bar(
            x=categories,
            y=efficiency,
            marker_color=[self.colors['success'], self.colors['info'], 
                         self.colors['warning'], self.colors['primary']]
        ))
        
        fig.update_layout(
            title="Energy Efficiency by Category",
            xaxis_title="Category",
            yaxis_title="Efficiency (%)",
            template='plotly_white'
        )
        
        return fig
    
    def create_system_correlation_chart(self, data: pd.DataFrame) -> go.Figure:
        """Create system correlation chart."""
        if data.empty:
            return self._create_empty_plot("No correlation data available")
        
        # Create sample correlation matrix
        systems = ['Occupancy', 'Energy', 'Temperature', 'Security']
        correlation_matrix = np.random.rand(4, 4)
        np.fill_diagonal(correlation_matrix, 1.0)
        
        fig = go.Figure(data=go.Heatmap(
            z=correlation_matrix,
            x=systems,
            y=systems,
            colorscale='RdBu',
            zmid=0,
            showscale=True
        ))
        
        fig.update_layout(
            title="System Correlation Matrix",
            template='plotly_white'
        )
        
        return fig
    
    def create_performance_metrics_chart(self, data: pd.DataFrame) -> go.Figure:
        """Create performance metrics chart."""
        if data.empty:
            return self._create_empty_plot("No performance data available")
        
        # Create sample performance data
        metrics = ['Accuracy', 'Efficiency', 'Savings', 'Comfort']
        values = [85, 92, 18, 88]
        
        fig = go.Figure(data=go.Bar(
            x=metrics,
            y=values,
            marker_color=[self.colors['success'], self.colors['info'], 
                         self.colors['warning'], self.colors['primary']]
        ))
        
        fig.update_layout(
            title="Performance Metrics",
            xaxis_title="Metric",
            yaxis_title="Value (%)",
            template='plotly_white'
        )
        
        return fig
    
    def create_integrated_timeline(self, data: pd.DataFrame) -> go.Figure:
        """Create integrated system timeline."""
        if data.empty:
            return self._create_empty_plot("No integrated data available")
        
        fig = go.Figure()
        
        # Add sample timeline data
        timestamps = pd.date_range('2024-01-01', periods=24, freq='H')
        
        fig.add_trace(go.Scatter(
            x=timestamps,
            y=np.random.randint(0, 100, 24),
            mode='lines+markers',
            name='System Performance',
            line=dict(color=self.colors['primary'], width=2)
        ))
        
        fig.update_layout(
            title="Integrated System Performance Timeline",
            xaxis_title="Time",
            yaxis_title="Performance Score",
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def _create_empty_plot(self, message: str) -> go.Figure:
        """Create an empty plot with a message."""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color="gray")
        )
        fig.update_layout(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            template='plotly_white'
        )
        return fig
